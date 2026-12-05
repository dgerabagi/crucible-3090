import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
sys.path.insert(0, str(RUNTIME))
try:
    import setup_poly

    loader = importlib.machinery.SourceFileLoader("poly", str(RUNTIME / "poly"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    poly = importlib.util.module_from_spec(spec)
    loader.exec_module(poly)
finally:
    sys.path.pop(0)


class SetupTests(unittest.TestCase):
    def make_archive(self, path, filename):
        with tarfile.open(path, "w:gz") as archive:
            content = b"fixture"
            member = tarfile.TarInfo(filename)
            member.size = len(content)
            member.mode = 0o755
            archive.addfile(member, io.BytesIO(content))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_checks_hash_before_extracting(self):
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            archive = work / "test.tar.gz"
            self.make_archive(archive, "strata-poly")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                setup_poly.extract_archive(archive, work / "engine")
            self.assertFalse((work / "engine").exists())

    def test_extracts_pinned_layout_and_rejects_parent_path(self):
        with tempfile.TemporaryDirectory() as work, \
                patch.object(os, "getuid", return_value=0, create=True), \
                patch.object(os, "getgid", return_value=0, create=True):
            work = Path(work)
            archive = work / "test.tar.gz"
            digest = self.make_archive(archive, "strata-poly")
            with patch.object(setup_poly, "ARCHIVE_SHA256", digest):
                setup_poly.extract_archive(archive, work / "engine")
            self.assertEqual((work / "engine/strata-poly").read_bytes(), b"fixture")
            digest = self.make_archive(archive, "../outside")
            with patch.object(setup_poly, "ARCHIVE_SHA256", digest):
                with self.assertRaisesRegex(ValueError, "Unexpected release archive entry"):
                    setup_poly.extract_archive(archive, work / "engine")
            self.assertFalse((work / "outside").exists())

    def test_checkout_fetches_exact_commit(self):
        with tempfile.TemporaryDirectory() as work, patch.object(setup_poly.subprocess, "run") as run:
            target = Path(work) / "source"
            setup_poly.checkout_source(target)
            commands = [call.args[0] for call in run.call_args_list]
            self.assertEqual(commands[1][-2:], [setup_poly.REPO + ".git", setup_poly.COMMIT])
            self.assertIn("--detach", commands[2])
            self.assertTrue(all(call.kwargs == {"cwd": target, "check": True} for call in run.call_args_list))

    def test_reuses_finished_runtime_and_recovers_from_failed_staging(self):
        with tempfile.TemporaryDirectory() as work:
            cache = Path(work) / "cache"
            local_archive = Path(work) / "local.tar.gz"
            # The Windows workspace restricts directory renames; setup uses Linux's atomic rename.
            with patch.object(setup_poly, "extract_archive") as unpack, \
                    patch.object(setup_poly, "checkout_source") as checkout, \
                    patch.object(setup_poly, "validate_runtime") as verify, \
                    patch.object(Path, "rename", autospec=True, side_effect=lambda _, target: target.mkdir()) as rename:
                checkout.side_effect = RuntimeError("mock checkout failed")
                with self.assertRaisesRegex(RuntimeError, "mock checkout failed"):
                    setup_poly.setup(cache, local_archive)
                self.assertEqual(list(cache.iterdir()), [])
                checkout.side_effect = None
                destination = setup_poly.setup(cache, local_archive)
                self.assertTrue(destination.is_dir())
                self.assertEqual(setup_poly.setup(cache, local_archive), destination)
            self.assertEqual(unpack.call_count, 2)
            self.assertEqual(checkout.call_count, 2)
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(rename.call_args.args[1], destination)


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        work = Path(self.work.name)
        cache = work / "cache with spaces"
        runtime = cache / setup_poly.RELEASE
        self.terminal = runtime / "source/terminal"
        paths = (
            self.terminal / "serve/server.py", runtime / "engine/strata-poly", work / "tokenizer/vocab.json",
            work / "tokenizer/chat_template.jinja", work / "draft/model.safetensors", work / "draft/config.json",
            work / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            work / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        )
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        paths[1].chmod(0o755)
        self.env = {"POLY_RUNTIME_CACHE": str(cache), "POLY_TOKENIZER": str(work / "tokenizer"),
                    "MODEL_PATH": str(paths[-2]), "DRAFT_PATH": str(work / "draft")}
        self.second = paths[-1]

    def test_layout_and_draft_matrix(self):
        for layout, gpu in (("replica", 0), ("layer", [0, 1])):
            for draft in ("off", "q4_0", "q8_0"):
                with self.subTest(layout=layout, draft=draft):
                    if layout == "layer" and draft != "off":
                        with self.assertRaisesRegex(ValueError, "single-slot replica"):
                            poly.config_for(layout, draft, self.env)
                        continue
                    terminal, config, slots, _ = poly.config_for(layout, draft, self.env)
                    self.assertEqual(terminal, self.terminal)
                    self.assertEqual(config["host"], "127.0.0.1")
                    self.assertEqual(config["gpu"], gpu)
                    self.assertEqual(config.get("layer_split"), "20" if layout == "layer" else None)
                    self.assertEqual(slots, 1)
                    if draft == "off":
                        self.assertIn("--no-draft", config["args"])
                        self.assertNotIn("--draft-model", config["args"])
                        self.assertEqual(config["drafting"], "off")
                    else:
                        self.assertIn("--draft-model", config["args"])
                        self.assertEqual(config["drafting"], "dflash2")
                        self.assertEqual(config["env"]["STRATA_POLY_DF2_QUANT"], draft)

    def test_exec_command_uses_loopback_and_per_run_config(self):
        env = {**self.env, "CUDA_VISIBLE_DEVICES": "1", "PORT": "8001", "SLOTS": "1",
               "STRATA_POLY_DF2_QUANT": "q4_0", "HOST": "0.0.0.0"}
        with patch.object(poly.os, "chdir") as chdir, patch.object(poly.os, "execve") as execute:
            poly.launch("replica", "q8_0", env)
        chdir.assert_called_once_with(self.terminal)
        python, command, server_env = execute.call_args.args
        self.assertEqual(python, sys.executable)
        self.assertEqual(command[1:6], ["-B", "-m", "serve.server", "--engine", "strata"])
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("--parallel") + 1], "1")
        self.assertIn("--offline", command)
        self.assertEqual(server_env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertNotIn("STRATA_POLY_DF2_QUANT", server_env)
        filepath = Path(command[command.index("--config") + 1])
        config = json.loads(filepath.read_text(encoding="utf-8"))
        self.assertEqual(filepath.parent.parent, Path(env["POLY_RUNTIME_CACHE"]) / "runs")
        self.assertEqual(config["host"], "127.0.0.1")
        self.assertEqual(config["port"], 8001)
        self.assertEqual(config["gpu"], 1)
        self.assertEqual(config["env"]["STRATA_POLY_DF2_QUANT"], "q8_0")

    def test_batch_decode_does_not_silently_claim_dflash(self):
        env = {**self.env,"SLOTS":"3"}
        for mode in ("q4_0","q8_0"):
            with self.assertRaisesRegex(ValueError,"single-slot replica"):
                poly.config_for("replica",mode,env)
        _,config,slots,_=poly.config_for("replica","off",env)
        self.assertEqual(slots,3)
        self.assertIn("--no-draft",config["args"])

    def test_cache_slots_flag_only_when_set(self):
        model = str(Path(self.env["MODEL_PATH"]).absolute())
        base = ["--model", model, "--max-context", "131072", "--kv", "q8_0", "--threads", "12",
                "--conversation-cache-mib", "4096", "--lookup", "0"]
        for layout, extra in (("replica", {}), ("layer", {"CUDA_VISIBLE_DEVICES": "0,1", "SLOTS": "6"})):
            env = {**self.env, **extra}
            with self.subTest(layout=layout):
                _, legacy, legacy_slots, _ = poly.config_for(layout, "off", env)
                self.assertEqual(legacy["args"], [*base, "--no-draft"])
                for value in ("0", "8", "1024"):
                    _, config, slots, _ = poly.config_for(layout, "off", {**env, "CACHE_SLOTS": value})
                    self.assertEqual(config["args"], [*base, "--conversation-cache-slots", value, "--no-draft"])
                    self.assertEqual({k: v for k, v in config.items() if k != "args"},
                                     {k: v for k, v in legacy.items() if k != "args"})
                    self.assertEqual(slots, legacy_slots)
                for bad in ("", "1025", "-1", "x", "1.0", " 8"):
                    with self.assertRaisesRegex(ValueError, "CACHE_SLOTS"):
                        poly.config_for(layout, "off", {**env, "CACHE_SLOTS": bad})
        _, config, _, _ = poly.config_for("replica", "q4_0", {**self.env, "CACHE_SLOTS": "8"})
        self.assertEqual(config["args"][len(base):len(base) + 2], ["--conversation-cache-slots", "8"])
        self.assertEqual(config["args"][-2], "--draft-model")
        for layout, extra in (("layer", {"CUDA_VISIBLE_DEVICES": "0,1"}), ("replica", {"SLOTS": "3"})):
            with self.subTest(guard=layout), self.assertRaisesRegex(ValueError, "single-slot replica"):
                poly.config_for(layout, "q4_0", {**self.env, **extra, "CACHE_SLOTS": "8"})

    def test_exec_profile_carries_cache_slots_independently_of_parallel(self):
        env = {**self.env, "CUDA_VISIBLE_DEVICES": "0", "SLOTS": "3", "CACHE_SLOTS": "8"}
        with patch.object(poly.os, "chdir"), patch.object(poly.os, "execve") as execute:
            poly.launch("replica", "off", env)
        _, command, _ = execute.call_args.args
        self.assertEqual(command[command.index("--parallel") + 1], "3")
        config = json.loads(Path(command[command.index("--config") + 1]).read_text(encoding="utf-8"))
        self.assertEqual(config["args"][config["args"].index("--conversation-cache-slots") + 1], "8")

    def test_rejects_invalid_layout_and_missing_assets(self):
        for layout, mask in (("replica", "0,1"), ("layer", "1,1"), ("layer", "0,")):
            with self.assertRaisesRegex(ValueError, "distinct NVIDIA GPU indices"):
                poly.config_for(layout, "off", {**self.env, "CUDA_VISIBLE_DEVICES": mask})
        with self.assertRaisesRegex(ValueError, "DRAFT_PATH"):
            poly.config_for("replica", "q4_0", {**self.env, "DRAFT_PATH": ""})
        self.second.unlink()
        with self.assertRaisesRegex(ValueError, "second model shard"):
            poly.config_for("replica", "off", self.env)

    def test_parser_help_without_runtime(self):
        for path in (RUNTIME / "poly", RUNTIME / "setup_poly.py"):
            result = subprocess.run([sys.executable, str(path), "--help"], capture_output=True, text=True, check=True)
            self.assertIn("usage:", result.stdout)
        result = subprocess.run([sys.executable, str(RUNTIME / "poly"), "tensor"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr)


if __name__ == "__main__":
    unittest.main()
