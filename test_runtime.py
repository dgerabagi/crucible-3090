"""CPU-only tests for the setup and vLLM wrapper."""

import hashlib
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

RUNTIME = Path(__file__).resolve().parent / "runtime"
sys.path.insert(0, str(RUNTIME))
import setup_vllm as setup

spec = spec_from_loader("vllm_wrapper", SourceFileLoader("vllm_wrapper", str(RUNTIME / "vllm")))
wrapper = module_from_spec(spec)
spec.loader.exec_module(wrapper)
sys.path.remove(str(RUNTIME))

GPU1 = "GPU-01010101-0101-0101-0101-010101010101"
GPU2 = "GPU-02020202-0202-0202-0202-020202020202"
GPU3 = "GPU-03030303-0303-0303-0303-030303030303"
GPU_INVENTORY = (
    ("0", GPU1, "8", "NVIDIA GeForce RTX 3090"),
    ("1", GPU3, "7", "NVIDIA GeForce GTX 1080"),
    ("2", GPU2, "4", "NVIDIA GeForce RTX 3090"),
)


class WrapperTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.target = self.root / "target with spaces"
        self.target.mkdir()
        for name in ("config.json", "model.safetensors.index.json"):
            (self.target / name).write_bytes(b"{}")
        self.base = ["serve", str(self.target)]

    def test_off_and_mtp_use_loopback_and_keep_arguments(self):
        config = {"method": "mtp", "num_speculative_tokens": 1, "index_share_for_mtp_iteration": True}
        target, draft, argv = wrapper.server_args([
            *self.base, "--host", "127.0.0.1", "--port", "8011", "--served-model-name", r'quotes"$',
            "--speculative-config", json.dumps(config),
        ])
        self.assertEqual(target, self.target)
        self.assertIsNone(draft)
        self.assertIn(r'quotes"$', argv)
        self.assertEqual(argv[2], "/run/local-model")
        self.assertEqual(argv[-4:], ["--host", "127.0.0.1", "--port", "8011"])
        self.assertEqual(json.loads(argv[argv.index("--speculative-config") + 1]), config)

    def test_draft_with_shell_characters_is_remapped_as_json(self):
        draft_path = self.root / "draft with spaces $(literal)"
        draft_path.mkdir()
        (draft_path / "config.json").write_bytes(b"{}")
        (draft_path / "model.safetensors").touch()
        config = {"method": "dflash", "model": str(draft_path), "num_speculative_tokens": 7,
                  "kv_cache_dtype": "bfloat16"}
        with patch.object(wrapper, "DRAFT_WEIGHT_BYTES", 0), patch.object(
            wrapper, "DRAFT_CONFIG_SHA", hashlib.sha256(b"{}").hexdigest(),
        ):
            target, draft, command = wrapper.server_args([*self.base, "--speculative-config", json.dumps(config)])
        self.assertEqual(draft, draft_path)
        config["model"] = "/run/local-dflash"
        self.assertEqual(json.loads(command[command.index("--speculative-config") + 1]), config)
        isolated = wrapper.isolation_args(self.root / "bundle", self.root / "state", target, draft,
                                         self.root / "dflash-overlay", [(GPU1, "/dev/nvidia8")], [], "1")
        self.assertIn(str(draft), isolated)
        self.assertIn("/run/local-dflash", isolated)
        self.assertEqual(isolated[isolated.index("QWEN4_DFLASH_TAP") + 1], "mix")
        for name in wrapper.FILES:
            self.assertIn("/" + (wrapper.PACKAGE / name).as_posix(), isolated)

    def test_public_bind_and_other_frontend_routes_fail(self):
        for argv in [
            ["--host", "0.0.0.0"], ["--host=0.0.0.0"], ["--ho", "0.0.0.0"], ["--uds", "/tmp/serve"],
            ["--port", "65536"], ["--host", "127.0.0.1", "--host", "0.0.0.0"],
            ["--config", "vllm.yaml"], ["--tensor-parallel-size", "1"],
        ]:
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                wrapper.server_args([*self.base, *argv])

    def test_selected_cards_only_and_clear_environment(self):
        devices = wrapper.select_devices(GPU_INVENTORY, f"{GPU2},0")
        self.assertEqual(devices, [(GPU2, "/dev/nvidia4"), (GPU1, "/dev/nvidia8")])
        with patch.dict("os.environ", {"HF_TOKEN": "unrelated-credential", "AWS_SECRET_ACCESS_KEY": "unrelated"}):
            isolated = wrapper.isolation_args(self.root / "bundle", self.root / "state", self.target, None,
                                              self.root / "dflash-overlay", devices, [], "1")
        self.assertIn("--clearenv", isolated)
        self.assertEqual(isolated[isolated.index("CUDA_VISIBLE_DEVICES") + 1], f"{GPU2},{GPU1}")
        self.assertIn("--dev-bind", isolated)
        for forbidden in ("/dev/nvidia7", "HF_TOKEN", "unrelated-credential", "AWS_SECRET_ACCESS_KEY",
                          "/run/local-dflash", str(Path.home())):
            self.assertNotIn(forbidden, isolated)
        self.assertNotIn("--unshare-net", isolated)
        for selection in (f"{GPU1},0", "0,1", "2"):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                wrapper.select_devices(GPU_INVENTORY, selection)


class P2PEnvironmentTests(unittest.TestCase):
    def test_default_stages_through_host(self):
        self.assertEqual(wrapper.p2p_environment("1", {}), {"NCCL_P2P_DISABLE": "1", "NCCL_CUMEM_ENABLE": "0"})

    def test_nvlink_stays_the_peer_default(self):
        self.assertEqual(wrapper.p2p_environment("0", {}), {"NCCL_P2P_DISABLE": "0", "NCCL_P2P_LEVEL": "NVL"})

    def test_pcie_p2p_passes_level_and_allreduce_switches(self):
        host = {"NCCL_P2P_LEVEL": "SYS", "NCCL_CUMEM_ENABLE": "0", "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1",
                "HF_TOKEN": "unrelated"}
        self.assertEqual(wrapper.p2p_environment("0", host), {
            "NCCL_P2P_DISABLE": "0", "NCCL_P2P_LEVEL": "SYS", "NCCL_CUMEM_ENABLE": "0",
            "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1"})

    def test_bad_values_fail(self):
        for p2p, host in [("2", {}), ("0", {"NCCL_P2P_LEVEL": "LOC"}), ("0", {"NCCL_CUMEM_ENABLE": "yes"}),
                          ("1", {"VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1"})]:
            with self.subTest(p2p=p2p, host=host), self.assertRaises(ValueError):
                wrapper.p2p_environment(p2p, host)

    def test_sandbox_gets_the_pcie_p2p_settings(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: subprocess.run(["rm", "-rf", str(root)], check=False))
        with patch.dict("os.environ", {"NCCL_P2P_LEVEL": "SYS"}):
            isolated = wrapper.isolation_args(root / "bundle", root / "state", root, None, root / "o",
                                              [(GPU1, "/dev/nvidia8")], [], "0")
        self.assertEqual(isolated[isolated.index("NCCL_P2P_LEVEL") + 1], "SYS")
        self.assertEqual(isolated[isolated.index("NCCL_P2P_DISABLE") + 1], "0")


class SetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)

    def test_corrupt_download_never_becomes_cache_file(self):
        expected = hashlib.sha256(b"integrity").hexdigest()
        path = self.cache / "blob"

        def fake_curl(args, **kwargs):
            Path(args[args.index("--output") + 1]).write_bytes(b"corrupted")
            return subprocess.CompletedProcess(args, 0)

        with patch.object(setup.subprocess, "run", side_effect=fake_curl):
            with self.assertRaisesRegex(ValueError, "checksum"):
                setup.fetch("https://example.com/blob", path, expected, "1M", size=9, resume=True)
        self.assertFalse(path.exists())
        self.assertFalse(path.with_suffix(".partial").exists())

    def test_resume_uses_header_stdin_and_verifies_before_rename(self):
        contents = b"verified blob"
        path = self.cache / "blob"
        partial = path.with_suffix(".partial")
        partial.write_bytes(contents[:3])
        header = "Authorization: Bearer mock-bearer-token\n"

        def fake_curl(args, **kwargs):
            self.assertEqual(kwargs["input"], header)
            self.assertNotIn(header, args)
            self.assertEqual(args[args.index("--continue-at") + 1], "-")
            self.assertEqual(partial.read_bytes(), contents[:3])
            partial.write_bytes(contents)
            return subprocess.CompletedProcess(args, 0)

        with patch.object(setup.subprocess, "run", side_effect=fake_curl):
            setup.fetch("https://example.com/blob", path, hashlib.sha256(contents).hexdigest(),
                        "1M", headers=header, size=len(contents), resume=True)
        self.assertEqual(path.read_bytes(), contents)
        self.assertFalse(partial.exists())

    def test_checksum_failure_stops_before_patching_or_publishing(self):
        (self.cache / "qwen4_dflash2_taps.diff").write_bytes(b"wrong patch")
        with patch.object(setup.subprocess, "run") as command:
            with self.assertRaisesRegex(ValueError, "checksum"):
                setup.install_overlay(self.cache, "1M")
            command.assert_not_called()
        self.assertFalse((self.cache / "dflash-overlay").exists())


if __name__ == "__main__":
    unittest.main()
