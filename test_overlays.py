"""CPU-only tests for the pinned sm_86 overlay selection and mounts."""

import hashlib
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

RUNTIME = Path(__file__).resolve().parent / "runtime"
sys.path.insert(0, str(RUNTIME))
import setup_overlays as overlays
import setup_vllm as setup

spec = spec_from_loader("vllm_wrapper_overlays", SourceFileLoader("vllm_wrapper_overlays", str(RUNTIME / "vllm")))
wrapper = module_from_spec(spec)
spec.loader.exec_module(wrapper)
sys.path.remove(str(RUNTIME))


class SelectionTests(unittest.TestCase):
    def test_general_expands_to_the_reference_set_in_application_order(self):
        self.assertEqual(overlays.parse("general"), overlays.GENERAL)
        self.assertEqual(overlays.parse("hcfuse w8dense,skinny86"), ("skinny86", "w8dense", "hcfuse"))

    def test_empty_selection_is_stock(self):
        self.assertEqual(overlays.parse(""), ())
        self.assertEqual(overlays.parse(None), ())

    def test_unknown_duplicate_and_missing_requirements_are_refused(self):
        for value, message in (("w8dense", "requires skinny86"), ("hostll", "requires hostar_ce"),
                               ("skinny86,skinny86", "once"), ("skinny86,gpu-unlock", "Unknown overlay"),
                               ("skinny86,hcfuse", "requires w8dense"), ("pov", "requires hostar_ce")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                overlays.parse(value)

    def test_every_replaced_image_file_has_a_stock_pin(self):
        for name, spec in overlays.OVERLAYS.items():
            for _, target, digest in spec["files"]:
                self.assertRegex(digest, "^[0-9a-f]{64}$")
                if target.startswith("vllm/"):
                    self.assertIn(target[len("vllm/"):], overlays.STOCK, name)

    def test_helpers_and_their_environment_stay_under_the_sandbox_run_tmpfs(self):
        for spec in overlays.OVERLAYS.values():
            for _, target, _ in spec["files"]:
                mounted = overlays.mount_target(target)
                self.assertTrue(mounted.startswith((overlays.SITE, overlays.HELPERS + "/")), mounted)
            for value in spec["env"].values():
                if value.startswith("/"):
                    self.assertTrue(value.startswith(("/run/overlay/", "/run/local-state/")), value)


class MountTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        self.rootfs = self.cache / "bundle/rootfs"
        self.digests = {}

    def stage(self, names, *, stock=True):
        """Write fake files and pin the fake digests in place of the real ones."""
        root = overlays.source_dir(self.cache)
        root.mkdir(parents=True)
        (root / "LICENSE").write_bytes(b"license")
        specs = {}
        for name in names:
            files = []
            for source, target, _ in overlays.OVERLAYS[name]["files"]:
                path = root / name / source
                path.parent.mkdir(parents=True, exist_ok=True)
                data = f"{name}/{source}".encode()
                path.write_bytes(data)
                files.append((source, target, hashlib.sha256(data).hexdigest()))
                if target.startswith("vllm/"):
                    image = self.rootfs / setup.PACKAGE / target[len("vllm/"):]
                    image.parent.mkdir(parents=True, exist_ok=True)
                    image.write_bytes(b"stock" if stock else b"changed")
            specs[name] = {**overlays.OVERLAYS[name], "files": tuple(files)}
        stock_pins = {key: hashlib.sha256(b"stock").hexdigest() for key in overlays.STOCK}
        return (patch.object(overlays, "OVERLAYS", {**overlays.OVERLAYS, **specs}),
                patch.object(overlays, "STOCK", stock_pins),
                patch.object(overlays, "LICENSE_SHA", hashlib.sha256(b"license").hexdigest()))

    def test_later_overlay_wins_a_shared_target_and_helpers_bind_under_run(self):
        names = overlays.parse("skinny86,hostar_ce,hostll,w8dense,pov")
        first, second, third = self.stage(names)
        with first, second, third:
            args, env = overlays.serving_args(self.cache, self.rootfs, names)
        binds = {args[index + 2]: args[index + 1] for index in range(0, len(args), 3)}
        self.assertTrue(all(args[index] == "--ro-bind" for index in range(0, len(args), 3)))
        self.assertTrue(binds["/run/overlay/hostar/hostar.py"].endswith("hostll/hostar.py"))
        self.assertTrue(binds["/run/overlay/hostar/cear.py"].endswith("pov/cear.py"))
        self.assertTrue(binds[overlays.SITE + "models/qwen4_exp/nvidia/model.py"].endswith("pov/model.py"))
        self.assertEqual(env["QWEN4_W8"], "gdn,qsa,hc,shared,mtpfc")
        self.assertEqual(env["VLLM_HOST_ALLREDUCE_DIR"], "/run/overlay/hostar")
        self.assertEqual(env["HOSTAR_BUILD_DIR"], "/run/local-state/hostar-build")

    def test_changed_image_file_is_refused(self):
        names = overlays.parse("qsa86")
        first, second, third = self.stage(names, stock=False)
        with first, second, third, self.assertRaisesRegex(ValueError, "checksum mismatch"):
            overlays.serving_args(self.cache, self.rootfs, names)

    def test_changed_overlay_file_is_refused(self):
        names = overlays.parse("gdn86")
        first, second, third = self.stage(names)
        (overlays.source_dir(self.cache) / "gdn86/qwen_gdn_linear_attn.py").write_bytes(b"edited")
        with first, second, third, self.assertRaisesRegex(ValueError, "checksum mismatch"):
            overlays.serving_args(self.cache, self.rootfs, names)


class CollectiveTests(unittest.TestCase):
    def test_raw_and_hostar_ce_are_exclusive(self):
        with self.assertRaisesRegex(ValueError, "choose one"):
            wrapper.allreduce_mode({"HOST_ALLREDUCE": "raw"}, None, ("hostar_ce",))

    def test_raw_composes_with_overlays_that_leave_the_collective_alone(self):
        self.assertEqual(wrapper.allreduce_mode({"HOST_ALLREDUCE": "raw"}, None, ("skinny86", "w8dense")), "raw")

    def test_hostar_ce_requires_p2p_disabled(self):
        with self.assertRaisesRegex(ValueError, "NCCL_P2P_DISABLE=1"):
            wrapper.allreduce_mode({"NCCL_P2P_DISABLE": "0"}, None, ("hostar_ce",))
        self.assertEqual(wrapper.allreduce_mode({}, None, ("hostar_ce",)), "stock")


if __name__ == "__main__":
    unittest.main()
