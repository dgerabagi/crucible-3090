import copy
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import coding_benchmark as coding


def packet(**fields):
    return json.dumps(fields).encode("utf-8")


def delta(**fields):
    return packet(choices=[{"index": 0, "delta": fields}])


def fragment(index=0, tool_id=None, name=None, arguments=None, kind=None):
    return {"index": index, "id": tool_id, "type": kind,
            "function": {"name": name, "arguments": arguments}}


def finish(stream, reason="tool_calls", usage=True):
    stream.feed(packet(choices=[{"index": 0, "finish_reason": reason}]), 2)
    if usage:
        stream.feed(packet(choices=[], usage={"prompt_tokens": 90484, "completion_tokens": 14},
                           timings={"cache_n": 90222, "prompt_ms": 12}), 2.1)
    stream.feed(b"[DONE]", 2.2)
    return stream.result(2.3)


class StreamTest(unittest.TestCase):
    def test_fragmented_native_call_usage_and_cache(self):
        stream = coding.Stream(0, "llama")
        stream.feed(delta(reasoning_content="reasoning"), .5)
        stream.feed(delta(tool_calls=[fragment(tool_id="call_", name="read_", arguments='{"pa',
                                              kind="function")]), 1)
        stream.feed(delta(tool_calls=[fragment(tool_id="abc", name="file",
                                              arguments='th":"RealmRule.java"}')]), 1.5)
        message, row = finish(stream)
        self.assertEqual(message["tool_calls"], [{"id": "call_abc", "type": "function", "function": {
            "name": "read_file", "arguments": '{"path":"RealmRule.java"}',
        }}])
        self.assertEqual(row["ttft_s"], .5)
        self.assertEqual(row["usage"]["completion_tokens"], 14)
        self.assertEqual(row["cached_tokens"], 90222)
        self.assertEqual(row["cache_source"], "timings.cache_n")
        self.assertTrue(row["reasoning_emitted"])
        self.assertNotIn("reasoning_content", message)

    def test_interleaved_indices_and_duplicate_ids(self):
        for second in ("call_B", "call_A"):
            with self.subTest(second=second):
                stream = coding.Stream(0, "vllm")
                stream.feed(delta(tool_calls=[
                    fragment(1, second, "pa", "{", "function"),
                    fragment(0, "call_A", "read_", "{", "function")]), 1)
                stream.feed(delta(tool_calls=[
                    fragment(1, name="tch", arguments="}"),
                    fragment(0, name="file", arguments="}")]), 1.5)
                message, row = finish(stream)
                if second == "call_A":
                    self.assertIsNone(message)
                    self.assertIn("invalid_tool_envelope", row["errors"])
                else:
                    calls = message["tool_calls"]
                    self.assertEqual([call["function"]["name"] for call in calls], ["read_file", "patch"])
                    self.assertEqual([call["id"] for call in calls], ["call_A", "call_B"])

    def test_no_success_with_missing_usage_finish_or_done(self):
        for mode in ("usage", "finish", "done"):
            with self.subTest(mode=mode):
                stream = coding.Stream(0, "vllm")
                stream.feed(delta(content="answer"), 1)
                if mode != "finish":
                    stream.feed(packet(choices=[{"finish_reason": "stop"}]), 1.2)
                if mode != "usage":
                    stream.feed(packet(usage={"prompt_tokens": 90484, "completion_tokens": 10}), 1.5)
                if mode != "done":
                    stream.feed(b"[DONE]", 2)
                result, row = stream.result(2)
                self.assertIsNone(result)
                self.assertTrue(row["errors"])


class FixtureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.fixture = coding.Fixture(Path(temp.name), "unused", "test", 1986, 2, 0, "cold")

    def test_unread_hostile_patch_and_external_path_are_rejected(self):
        fixture = self.fixture
        original = fixture.read()
        fix = {"path": coding.FILE, "old_string": " + Math.max", "new_string": " - Math.max"}
        with self.assertRaisesRegex(ValueError, "patch_order_or_path"):
            fixture.dispatch("patch", fix, 1)
        with self.assertRaisesRegex(ValueError, "read_path"):
            fixture.dispatch("read_file", {"path": "../RealmRule.java"}, 1)
        fixture.dispatch("read_file", {"path": coding.FILE}, 1)
        for payload in (
            {**fix, "path": "../RealmRule.java"},
            {**fix, "new_string": " - Math.max(a,b); Runtime.getRuntime().exec(\"java\"); //"},
            {**fix, "new_string": " + Math.min"},
            {**fix, "new_string": " - Math.max\\u003b"},
        ):
            with self.assertRaises(ValueError):
                fixture.dispatch("patch", payload, 1)
            self.assertEqual(fixture.read(), original)
        fixture.dispatch("patch", fix, 1)
        with patch.object(fixture, "execute") as execute:
            for command in ("java RealmRule.java && whoami", "java ./RealmRule.java", " java RealmRule.java"):
                with self.assertRaisesRegex(ValueError, "terminal_order_or_command"):
                    fixture.dispatch("terminal", {"command": command}, 1)
            execute.assert_not_called()

    def test_subprocess_uses_fixed_argv_env_and_no_shell(self):
        fixture = self.fixture
        fixture.java = str((fixture.path.parent / "java").absolute())
        with patch.object(coding.subprocess, "run", return_value=SimpleNamespace(
                returncode=1, stdout="FAIL\n", stderr="")) as run:
            self.assertEqual(fixture.execute(1), (1, "FAIL", ""))
            self.assertEqual(run.call_args.args[0], [fixture.java, coding.FILE])
            self.assertFalse(run.call_args.kwargs["shell"])
            self.assertEqual(run.call_args.kwargs["cwd"], fixture.path.parent)


class WholeJobTest(unittest.TestCase):
    def setUp(self):
        try:
            self.java, _ = coding.java_binary()
        except coding.ERRORS:
            self.skipTest("Local Java 11+ is unavailable")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.initial = [{"role": "user", "content": "synthetic initial task"}]
        self.tools = coding.catalog(None)
        self.metadata = {"target": 90484, "tokenizer_count": 90484, "tokenizer_source": "test"}

    def run_fixture(self, phase, initial, alter=None):
        path = self.directory / phase
        path.mkdir()
        fixture = coding.Fixture(path, self.java, "test", 1986, 2, 0, phase)
        self.assertEqual(fixture.execute(30), (1, "FAIL", ""))
        received = []
        def transport(endpoint, messages, tools, args, deadline):
            received.append(copy.deepcopy(messages))
            turn = len(received)
            name = [*coding.ORDER, None][turn - 1]
            args = {
                "read_file": {"path": coding.FILE},
                "patch": {"path": coding.FILE, "old_string": " + Math.max", "new_string": " - Math.max"},
                "terminal": {"command": coding.COMMAND},
            }.get(name)
            tool_id = f"{phase}_{turn}" if alter != "duplicate" or turn != 2 else f"{phase}_1"
            stream = coding.Stream(0, "vllm")
            if alter == "crossed" and turn == 1:
                name, args = "terminal", {"command": coding.COMMAND}
            if name:
                stream.feed(delta(tool_calls=[fragment(0, tool_id, name, json.dumps(args), "function")]), 1)
            else:
                output = json.loads(messages[-1]["content"])["output"]
                if alter == "wrong_marker":
                    output += "-invalid"
                stream.feed(delta(content=output), 1)
            stream.feed(packet(choices=[{"finish_reason": "tool_calls" if name else "stop"}]), 2)
            if alter != "usage":
                stream.feed(packet(usage={"prompt_tokens": 90484 + (300 if phase == "warm" else 0),
                                          "completion_tokens": 12, "prompt_tokens_details": {
                                              "cached_tokens": 90484 if phase == "warm" else 0}}), 2.5)
            stream.feed(b"[DONE]", 3)
            return stream.result(3.1)
        run = fixture.execute
        if alter == "failed_compile":
            fixture.execute = Mock(return_value=(1, "", "compiler error"))
        start = time.monotonic()
        row, history = coding.run_job(None, initial, self.tools, None, fixture, True, phase,
                                      start, start + 45, transport=transport)
        coding.qualify(row, self.metadata, True if phase == "warm" else None)
        fixture.execute = run
        return row, history, received

    def test_actual_cold_dialogue_is_sent_to_warm_job(self):
        cold, history, received = self.run_fixture("cold", self.initial)
        self.assertTrue(cold["qualified"])
        self.assertTrue(cold["checks"]["compiled_and_passed"])
        self.assertEqual(len(cold["turns"]), 4)
        self.assertEqual([message["role"] for message in history],
                         ["user", "assistant", "tool", "assistant", "tool", "assistant", "tool", "assistant"])
        self.assertIn("PASS RR-", json.loads(received[-1][-1]["content"])["output"])
        extension = coding.continuation(history)
        warm, _, received = self.run_fixture("warm", extension)
        self.assertEqual(received[0][:-1], history)
        self.assertTrue(warm["qualified"])
        self.assertTrue(warm["verified_cold_parent"])
        self.assertGreater(warm["initial_cache_fraction"], .90)
        self.assertNotEqual(json.loads(received[-1][-1]["content"])["output"],
                            json.loads(history[-2]["content"])["output"])
        summary = coding.summarize([cold], [], 12, 1, "cold")
        self.assertEqual(summary["whole_job_output_tokens_per_s"], 4)
        self.assertNotIn("RR-", json.dumps([cold, warm, summary]))

    def test_cli_runs_calibrated_cold_and_warm_waves(self):
        class Response(io.BytesIO):
            status = 200

        class Connection:
            def __init__(self, host, port, timeout):
                self.sock = Mock()

            def connect(self):
                pass

            def close(self):
                pass

            def request(self, method, path, data, headers):
                self.body = json.loads(data)

            def getresponse(self):
                body = self.body
                dialogue = body["messages"]
                prompt_tokens = len(dialogue[1]["content"]) // 4 + 100
                assert body["reasoning_effort"] == "xhigh" and len(body["tools"]) == 30
                users = [index for index, entry in enumerate(dialogue) if entry["role"] == "user"]
                warm = len(users) == 2
                turn = sum(entry["role"] == "assistant" for entry in dialogue[users[-1]:])
                actions = [
                    ("read_file", {"path": coding.FILE}),
                    ("patch", {"path": coding.FILE, "old_string": " + Math.max", "new_string": " - Math.max"}),
                    ("terminal", {"command": coding.COMMAND}),
                ]
                if turn < len(actions):
                    name, args = actions[turn]
                    tool_id = f"{'warm' if warm else 'cold'}_{turn}"
                    packets = [delta(tool_calls=[fragment(0, tool_id[:3], name[:2], kind="function")]),
                               delta(tool_calls=[fragment(0, tool_id[3:], name[2:], json.dumps(args))])]
                    finish_reason = "tool_calls"
                else:
                    packets = [delta(content=json.loads(dialogue[-1]["content"])["output"])]
                    finish_reason = "stop"
                packets.extend([packet(choices=[{"finish_reason": finish_reason}]),
                                packet(usage={"prompt_tokens": prompt_tokens + (350 if warm else 0),
                                              "completion_tokens": 10, "prompt_tokens_details": {
                                                  "cached_tokens": prompt_tokens if warm else 0}}),
                                b"[DONE]"])
                return Response(b"".join(b"data: " + chunk + b"\n\n" for chunk in packets))

        def local_http(url, body=None, timeout=2, accept="application/json"):
            if url.endswith("/tokenize"):
                return Response(packet(count=len(body["messages"][1]["content"]) // 4 + 100))
            return Response(b"vllm:num_requests_running{engine=\"0\"} 2\nvllm:num_requests_waiting 0\n")

        output = self.directory / "evidence.jsonl"
        with patch.object(coding.http.client, "HTTPConnection", Connection), patch.object(coding, "local_http", local_http):
            status = coding.main(["--urls", "http://127.0.0.1:8000", "--backend", "vllm", "--model", "test",
                                  "--widths", "2", "--run-id", "loopback-test", "--output", str(output)])
        raw = output.read_text(encoding="utf-8")
        records = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(status, 0, [record for record in records if record["event"] == "job"])
        self.assertNotIn("RR-", raw)
        self.assertNotIn("regression replay", raw)
        waves = [record for record in records if record["event"] == "wave"]
        self.assertEqual([(wave["phase"], wave["qualified_jobs"], wave["verified_cold_parents"],
                           wave["reported_completion_tokens"], wave["peak_active"]) for wave in waves],
                         [("cold", 2, None, 80, 2), ("warm", 2, 2, 80, 2)])

    def test_failed_jobs_keep_evidence(self):
        for alter, problem in (("wrong_marker", "final_call_or_marker"), ("failed_compile", "compile_or_test_failed"),
                               ("duplicate", "crossed_or_duplicate_tool_call"), ("crossed", "crossed_or_duplicate_tool_call"),
                               ("usage", "incomplete_turn")):
            with self.subTest(alter=alter):
                row, _, _ = self.run_fixture(f"cold_{alter}", self.initial, alter)
                self.assertFalse(row["qualified"])
                self.assertEqual(row["issue"], problem)
                if alter == "usage":
                    self.assertIsNone(coding.summarize([row], [], 12, 1, "cold")["whole_job_output_tokens_per_s"])


class ActivityTest(unittest.TestCase):
    def test_deduplicates_tensor_parallel_ranks_and_ignores_priority_subsets(self):
        sample = {"prometheus": [
            ["sglang:num_running_reqs", {"priority": "", "tp_rank": "0", "dp_rank": "0"}, 3],
            ["sglang:num_running_reqs", {"priority": "", "tp_rank": "1", "dp_rank": "0"}, 3],
            ["sglang:num_running_reqs", {"priority": "1", "tp_rank": "0", "dp_rank": "0"}, 2],
            ["sglang:num_running_reqs", {"priority": "", "tp_rank": "0", "dp_rank": "1"}, 4],
        ]}
        self.assertEqual(coding.engine_gauge(sample, "running"), 7)


if __name__ == "__main__":
    unittest.main()
