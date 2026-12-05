"""Exercise distribution bounds and run the public suite against a fake HTTP server."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import tempfile
import threading
import time
import unittest

import quality_checks as quality


class FakeHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, value, status=200):
        data = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        probe = "tool" if body.get("tools") else self.path
        self.server.request_formats.append((probe, body.get("response_format"), "response_format" in body))
        factor = self.server.factor
        if self.path == "/tokenize":
            count = 4 + sum(len(message["content"].split()) for message in body["messages"]) * factor
            self.reply({"count": count})
        elif self.path == "/v1/completions":
            self.server.prompts.append(body["prompt"])
            self.server.settings.append((body["max_tokens"], body["temperature"], body["logprobs"]))
            if self.server.reject_logprobs:
                self.reply({"error": "logprobs unsupported"}, 422)
                return
            other = "reference" if factor == 1 else "candidate"
            probabilities = {"primary": 0.45, other: 0.30}
            # Candidate uses the typed content variant with raw token bytes.
            if factor == 1:
                logprobs = {"tokens": ["primary"], "token_logprobs": [math.log(0.45)],
                            "top_logprobs": [{token: math.log(p) for token, p in probabilities.items()}]}
            else:
                top = [{"token": token, "bytes": list(token.encode()), "logprob": math.log(p)}
                       for token, p in probabilities.items()]
                logprobs = {"content": [{**top[0], "top_logprobs": top}]}
            self.reply({"choices": [{"finish_reason": "length", "logprobs": logprobs}],
                        "usage": {"prompt_tokens": 22, "completion_tokens": 1}})
        elif self.path == "/v1/chat/completions":
            self.chat(body)
        else:
            self.send_error(404)

    def event(self, value):
        self.wfile.write(("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode("utf-8"))
        self.wfile.flush()

    def delta(self, delta, finish=None):
        self.event({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    def chat(self, body):
        if self.server.reject_json_mode and "response_format" in body:
            self.reply({"error": "response_format unsupported"}, 422)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if body.get("tools"):
            # Interleave call indexes and publish usage after the terminal choice.
            self.delta({"tool_calls": [
                {"index": 1, "function": {"name": "refr", "arguments": "{"}},
                {"index": 0, "function": {"name": "rec", "arguments": "{"}}]})
            time.sleep(0.025)
            nested, empty = '"event":{"kind":"cache","values":[3,true,null]}}', "}"
            if self.server.wrong_tool:
                nested, empty = empty, nested
            self.delta({"tool_calls": [
                {"index": 0, "function": {"name": "ord", "arguments": nested}},
                {"index": 1, "function": {"name": "esh", "arguments": empty}}]})
            self.delta({}, "tool_calls")
        else:
            text = body["messages"][1]["content"]
            self.server.archives.append(text)
            answer = re.findall(r"Receipt \| key=([a-z]+-[0-9a-f]+) \| state=current \| seal=([0-9a-f]+)", text)
            payload = json.dumps(dict(answer))
            if self.server.fence_retrieval and body.get("response_format") != {"type": "json_object"}:
                payload = "```json\n" + payload + "\n```"
            self.delta({"content": payload[:5]})
            time.sleep(0.025)
            self.delta({"content": payload[5:]})
            self.delta({}, "stop")
        count = 4 + sum(len(message["content"].split()) for message in body["messages"]) * self.server.factor
        self.event({"choices": [], "usage": {"prompt_tokens": count, "completion_tokens": 9,
                                           "prompt_tokens_details": {"cached_tokens": 32}}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@contextmanager
def fake(factor=1, wrong_tool=False, reject_logprobs=False, fence_retrieval=False, reject_json_mode=False):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    server.factor, server.wrong_tool = factor, wrong_tool
    server.reject_logprobs = reject_logprobs
    server.fence_retrieval = fence_retrieval
    server.reject_json_mode = reject_json_mode
    server.prompts, server.settings, server.archives = [], [], []
    server.request_formats = []
    runner = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    runner.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", server
    finally:
        server.shutdown()
        server.server_close()
        runner.join()


def distribution(items):
    first = next(iter(items))
    return {"identity_kinds": ["byte"], "observed_logprobs": {key: math.log(p) for key, p in items.items()},
            "top_token_hashes": list(items), "selected": {"token_hash": first}}


class QualityChecksTests(unittest.TestCase):
    def test_partial_top_k_tail_bounds(self):
        low, high = distribution({"a": 0.45, "b": 0.2}), distribution({"a": 0.4, "c": 0.4})
        result = quality.distribution_bounds(low, high)
        self.assertEqual(result["top_overlap_count"], 1)
        self.assertAlmostEqual(result["top_jaccard"], 1/3)
        self.assertAlmostEqual(result["tv_bounds"][0], 0.05)
        self.assertAlmostEqual(result["tv_bounds"][1], 0.60)
        self.assertAlmostEqual(result["l1_bounds"][0], 0.10)
        self.assertAlmostEqual(result["l1_bounds"][1], 1.20)
        self.assertAlmostEqual(result["first_tail_mass"], 0.35)
        self.assertAlmostEqual(result["second_tail_mass"], 0.20)
        high["identity_kinds"] = ["token_id"]
        self.assertEqual(quality.distribution_bounds(low, high)["status"], "incompatible_token_identity")

    def test_decoys_missing_duplicate_and_extra_keys(self):
        expected, decoys, sections = quality.archive_fixture(17, 0)
        self.assertEqual(quality.archive_fixture(17, 0), (expected, decoys, sections))
        self.assertNotEqual(quality.archive_fixture(17, 1)[0], expected)
        first, second, third = expected
        wrong = {first: expected[first], second: decoys[second][0], "unexpected": expected[third]}
        result = quality.score_archive(json.dumps(wrong), expected, decoys)
        self.assertEqual((result["correct"], result["known_decoy"], result["missing"], result["extra_keys"]),
                         (1, 1, 1, 1))
        self.assertFalse(result["passed"])
        self.assertTrue(quality.score_archive(json.dumps(expected), expected, decoys)["passed"])
        self.assertFalse(quality.score_archive('{"x":1,"x":2}', expected, decoys)["json_object"])
        for case in range(3):
            _, _, blocks = quality.archive_fixture(17, case)
            self.assertIn(("relay", "catalog", "roster")[case] + "-", blocks[0])

    def test_decoy_order_defeats_last_row_shortcut(self):
        for seed in (17, 39054):
            for case in range(3):
                expected, decoys, groups = quality.archive_fixture(seed, case)
                copy_last = {}
                active_positions = set()
                for group in groups:
                    rows = group.splitlines()
                    key = rows[-1].split("key=", 1)[1].split(" |", 1)[0].removesuffix("-backup")
                    copy_last[key] = rows[-1].split("seal=", 1)[1]
                    active_positions.update(index for index, row in enumerate(rows)
                                            if row.endswith("seal=" + expected[key]))
                score = quality.score_archive(json.dumps(copy_last), expected, decoys)
                self.assertEqual(active_positions, {0, 1, 2})
                self.assertEqual((score["correct"], score["known_decoy"]), (1, 2))
                self.assertFalse(score["passed"])

    def test_fenced_retrieval_scores_semantics_and_preserves_strict_failure(self):
        expected, decoys, _ = quality.archive_fixture(17, 0)
        payload = json.dumps(expected)
        strict = quality.score_archive(" \r\n" + payload + "\t", expected, decoys)
        self.assertTrue(strict["passed"] and strict["semantic_passed"] and strict["strict_json"])
        self.assertEqual(strict["output_format"], "json_object")
        fenced = quality.score_archive("```json\r\n" + payload + "\r\n```", expected, decoys)
        self.assertTrue(fenced["json_object"] and fenced["semantic_passed"])
        self.assertFalse(fenced["passed"] or fenced["strict_json"])
        self.assertEqual(fenced["output_format"], "fenced_json_object")

        first = next(iter(expected))
        wrong = {**expected, first: decoys[first][0]}
        decoy = quality.score_archive("```json\n" + json.dumps(wrong) + "\n```", expected, decoys)
        self.assertEqual((decoy["correct"], decoy["known_decoy"], decoy["incorrect"]), (2, 1, 1))
        self.assertFalse(decoy["semantic_passed"] or decoy["strict_json"])
        self.assertEqual(decoy["output_format"], "fenced_json_object")

    def test_retrieval_rejects_trailing_prose_and_ambiguous_objects(self):
        expected, decoys, _ = quality.archive_fixture(17, 0)
        payload = json.dumps(expected)
        fence = "```json\n" + payload + "\n```"
        cases = (
            (payload + "\nRetrieved above.", "trailing_content"),
            (payload + "\n{}", "trailing_content"),
            ("```json\n" + payload + "\n{}\n```", "trailing_content_in_fence"),
            (fence + "\n" + fence, "trailing_content_in_fence"),
            (fence + "\nRetrieved above.", "invalid_json"),
            ("Here it is:\n" + payload, "invalid_json"),
            ("```json\n" + payload, "invalid_json"),
            ('{"key":NaN}', "invalid_json"),
        )
        for response, classification in cases:
            with self.subTest(classification=classification, response=response):
                checked = quality.score_archive(response, expected, decoys)
                self.assertFalse(checked["json_object"] or checked["strict_json"] or checked["semantic_passed"])
                self.assertEqual(checked["output_format"], classification)

    def test_http_suite_reuses_prompts_and_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, fake() as (baseline_url, baseline), fake(2) as (new_url, new):
            first, second = Path(tmp) / "first.json", Path(tmp) / "second.json"
            fixed = ["--model", "test", "--contexts", "1800,2200,2600"]
            self.assertEqual(quality.main([*fixed, "--url", baseline_url, "--output", str(first)]), 0)
            self.assertEqual(quality.main([*fixed, "--url", new_url, "--output", str(second),
                                           "--reference", str(first)]), 0)
            result = json.loads(second.read_text(encoding="utf-8"))
            self.assertTrue(result["complete"])
            self.assertTrue(result["checks_passed"])
            self.assertEqual(baseline.prompts, new.prompts)
            self.assertEqual(len(new.prompts), 16)
            self.assertEqual(set(new.settings), {(1, 0, 20)})
            self.assertEqual(baseline.archives, new.archives)
            self.assertTrue(all(row["reference_input_matches"] for row in result["retrieval"]))
            self.assertTrue(all(row["reference_response_mode_matches"] for row in result["retrieval"]))
            self.assertTrue(all(row["cached_tokens"] == 32 for row in result["retrieval"]))
            self.assertTrue(all(row["ttft_s"] < row["latency_s"] for row in result["retrieval"]))
            self.assertTrue(all(row["comparison"]["top_overlap_count"] == 1 for row in result["logprobs"]))
            self.assertEqual(result["multi_tool"]["calls_observed"], 2)
            self.assertEqual(result["multi_tool"]["exact_call_matches"], 2)
            for name in ("Java source", "Journal |", "primary", "values"):
                self.assertNotIn(name, second.read_text(encoding="utf-8"))

    def test_wrong_tool_argument_pair_fails(self):
        with fake(wrong_tool=True) as (url, _):
            result = quality.multi_tool_probe(quality.bench.Endpoint(url, "test", 2))
        self.assertEqual(result["calls_observed"], 2)
        self.assertEqual(result["errors"], [])
        self.assertFalse(result["passed"])

    def test_unsupported_logprobs_are_preserved_without_gating_quality(self):
        with tempfile.TemporaryDirectory() as tmp, fake(reject_logprobs=True) as (url, _):
            output = Path(tmp) / "quality.json"
            self.assertEqual(quality.main(["--url", url, "--model", "test", "--contexts", "1000",
                                           "--output", str(output)]), 0)
            result = json.loads(output.read_text(encoding="utf-8"))
        self.assertTrue(result["checks_passed"])
        self.assertEqual(len(result["logprobs"]), 16)
        self.assertTrue(all(row["error"]["status"] == 422 for row in result["logprobs"]))

    def test_http_fenced_reply_keeps_strict_result_and_opt_in_literal_output(self):
        with tempfile.TemporaryDirectory() as tmp, fake(fence_retrieval=True) as (url, _):
            base = ["--url", url, "--model", "test", "--contexts", "1000"]
            output = Path(tmp) / "quality.json"
            for flags in ([], ["--debug-public-responses"]):
                self.assertEqual(quality.main([*base, "--output", str(output), *flags]), 1)
                result = json.loads(output.read_text(encoding="utf-8"))
                row, = result["retrieval"]
                self.assertTrue(result["retrieval_semantic_passed"])
                self.assertFalse(result["retrieval_strict_passed"] or result["checks_passed"])
                self.assertTrue(row["semantic_passed"])
                self.assertFalse(row["passed"] or row["answer_check"]["strict_json"])
                self.assertRegex(row["answer_hash"], r"^[0-9a-f]{64}$")
                self.assertEqual("debug_public_response" in row, bool(flags))
                if flags:
                    self.assertTrue(row["debug_public_response"].startswith("```json\n"))

    def test_http_json_mode_changes_only_retrieval_and_preserves_reference_input(self):
        response_format = {"type": "json_object"}
        with tempfile.TemporaryDirectory() as tmp, fake(fence_retrieval=True) as (url, server):
            base = ["--url", url, "--model", "test", "--contexts", "1000"]
            first, second = Path(tmp) / "first.json", Path(tmp) / "second.json"
            self.assertEqual(quality.main([*base, "--output", str(first)]), 1)
            unstructured = json.loads(first.read_text(encoding="utf-8"))
            self.assertEqual(unstructured["retrieval_mode"], "unstructured")
            self.assertIsNone(unstructured["response_format"])
            self.assertTrue(unstructured["retrieval_semantic_passed"])
            self.assertFalse(unstructured["retrieval_strict_passed"])
            self.assertFalse(any(present for _, _, present in server.request_formats))
            server.request_formats.clear()

            self.assertEqual(quality.main([*base, "--output", str(second), "--reference", str(first),
                                           "--json-mode"]), 0)
            structured = json.loads(second.read_text(encoding="utf-8"))
            row, = structured["retrieval"]
            for record in (structured, row):
                self.assertEqual(record["retrieval_mode"], "json_object")
                self.assertEqual(record["response_format"], response_format)
            self.assertTrue(row["reference_input_matches"])
            self.assertFalse(row["reference_response_mode_matches"])
            self.assertTrue(structured["retrieval_semantic_passed"])
            self.assertTrue(structured["retrieval_strict_passed"])
            self.assertEqual(row["answer_check"]["output_format"], "json_object")
            self.assertEqual(server.archives[0], server.archives[1])
            self.assertEqual([request for request in server.request_formats if request[2]],
                             [("/v1/chat/completions", response_format, True)])

    def test_http_rejected_json_mode_fails_without_fallback(self):
        with tempfile.TemporaryDirectory() as tmp, fake(reject_json_mode=True) as (url, server):
            output = Path(tmp) / "quality.json"
            self.assertEqual(quality.main(["--url", url, "--model", "test", "--contexts", "1000",
                                           "--output", str(output), "--json-mode"]), 1)
            result = json.loads(output.read_text(encoding="utf-8"))
            row, = result["retrieval"]
            self.assertTrue(result["complete"])
            self.assertFalse(row["passed"] or row["semantic_passed"])
            self.assertIn({"type": "HTTPError", "status": 422}, row["errors"])
            self.assertIn({"type": "response_format_rejected"}, row["errors"])
            self.assertEqual([request for request in server.request_formats if request[0] == "/v1/chat/completions"],
                             [("/v1/chat/completions", {"type": "json_object"}, True)])


if __name__ == "__main__":
    unittest.main()
