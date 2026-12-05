"""HTTP/SSE contract tests for the chat benchmark. No model or GPU required."""
from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark as bench


class Engine(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, kind="vllm", metrics=True, observed_occupancy=None):
        super().__init__(("127.0.0.1", 0), Handler)
        self.kind, self.expose_metrics = kind, metrics
        self.history, self.counter = [], 50
        self.active, self.waiting = 0, 0
        self.failure = None
        self.defer_counters = False
        self.pending_drafts = 0
        self.observed_occupancy = observed_occupancy
        self.occupancy_sampled = threading.Event()
        self.sglang_details = {"spec_num_proposed_drafts": 7, "spec_num_correct_drafts": 4, "spec_verify_ct": 3}
        self.tokenize_history = []
        self.strata_tokens = {"input_tokens": 23}
        self.strata_timings = {"draft_n": 7, "draft_n_accepted": 4, "cache_n": 0}
        self.lock = threading.Lock()

    @property
    def url(self):
        return "http://127.0.0.1:" + str(self.server_port)

    def publish_counters(self):
        with self.lock:
            self.counter += self.pending_drafts
            self.pending_drafts = 0


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def respond(self, payload, status=200, mime="application/json"):
        data = json.dumps(payload).encode() if mime == "application/json" else payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        engine = self.server
        if self.path == "/metrics" and engine.kind == "sglang" and engine.expose_metrics:
            with engine.lock:
                reported = (f'sglang:num_running_reqs{{model_name="test",priority=""}} {engine.active}\n'
                            f'sglang:num_running_reqs{{model_name="test",priority="2"}} {engine.active}\n'
                            f'sglang:num_queue_reqs{{model_name="test",priority=""}} {engine.waiting}\n'
                            f'sglang:num_queue_reqs{{model_name="test",priority="2"}} {engine.waiting}\n'
                            f'sglang:spec_num_draft_tokens {engine.counter}\n'
                            'sglang:spec_accept_rate 0.5\n')
            self.respond(reported, mime="text/plain")
        elif self.path == "/metrics/prometheus" and engine.kind != "sglang" and engine.expose_metrics:
            with engine.lock:
                reported = (f'vllm:num_requests_running{{model_name="test"}} {engine.active}\n'
                            f'vllm:num_requests_waiting{{model_name="test"}} {engine.waiting}\n'
                            f'vllm:spec_decode_num_draft_tokens_total {engine.counter}\n'
                            f'vllm:spec_decode_num_accepted_tokens_total {engine.counter // 2}\n'
                            f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="0"}} {engine.counter // 2}\n')
                if (engine.active, engine.waiting) == engine.observed_occupancy:
                    engine.occupancy_sampled.set()
            self.respond(reported, mime="text/plain")
        else:
            self.respond({}, 404)

    def do_POST(self):
        engine = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            engine.tokenize_history.append(body)
            if engine.kind in ("vllm", "sglang") and "messages" in body:
                self.respond({"count": self.input_tokens(body["messages"])})
            elif engine.kind == "llama":
                content = body.get("content", "")
                self.respond({"tokens": [1] * (len(content.split()) + int(body.get("add_special", False)))})
            elif engine.kind == "plain" and "prompt" in body:
                self.respond({"count": len(body["prompt"].split())})
            else:
                self.respond({}, 400)
        elif self.path == "/apply-template" and engine.kind == "llama":
            self.respond({"prompt": " ".join(message["content"] for message in body["messages"])})
        elif self.path == "/v1/messages/count_tokens" and engine.kind == "strata":
            engine.tokenize_history.append(body)
            self.respond(engine.strata_tokens)
        elif self.path == "/v1/chat/completions":
            self.chat(body)
        else:
            self.respond({}, 404)

    @staticmethod
    def input_tokens(messages):
        return 4 * len(messages) + sum(len(message["content"].split()) for message in messages)

    def chat(self, body):
        engine = self.server
        if engine.failure == "http":
            self.respond({"error": "PRIVATE chat_template_kwargs unsupported"}, 422)
            return
        if engine.failure == "timeout":
            time.sleep(0.15)
            return
        with engine.lock:
            engine.history.append(body)
            if engine.active == engine.waiting == 0:
                engine.occupancy_sampled.clear()
            waiting = engine.active > 0
            engine.waiting += int(waiting)
            engine.active += int(not waiting)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b": comment\r\n\r\n")
            if engine.failure == "empty":
                self.wfile.write(b"data: [DONE]\n\n")
                return
            if body.get("tools"):
                name = body["tools"][0]["function"]["name"]
                args = dict(bench.QUALITY[0][1]) if name == "record" else {}
                if engine.failure == "bad-tool":
                    args = {"unexpected": True}
                fragments = json.dumps(args)
                self.delta(tool_calls=[{"index": 0, "id": "tool", "function": {
                    "name": name[:2], "arguments": fragments[:1]}}])
                self.delta(tool_calls=[{"index": 0, "function": {
                    "name": name[2:], "arguments": fragments[1:]}}])
                finish_reason = "tool_calls"
            else:
                self.delta(content="café私")
                time.sleep(0.30)
                if engine.observed_occupancy is not None and not engine.occupancy_sampled.wait(2):
                    raise TimeoutError("benchmark did not sample the expected fake engine occupancy")
                self.delta(content="te")
                finish_reason = "length"
            self.event({"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
            if (engine.kind == "sglang" and body.get("return_spec_tokens_details")
                    and engine.sglang_details is not None):
                self.event({"choices": [], "sglext": {"spec_tokens_details": engine.sglang_details}})
            usage = {"prompt_tokens": self.input_tokens(body["messages"]),
                     "completion_tokens": 4, "total_tokens": self.input_tokens(body["messages"]) + 4}
            timings = {}
            if engine.kind == "llama":
                timings = {"cache_n": 10, "draft_n": 4, "draft_n_accepted": 2}
            elif engine.kind == "strata":
                timings = engine.strata_timings
            else:
                usage["prompt_tokens_details"] = {"cached_tokens": 20 if len(body["messages"]) > 2 else 0}
            self.event({"choices": [], "usage": usage, "timings": timings})
        finally:
            with engine.lock:
                engine.waiting -= int(waiting)
                engine.active -= int(not waiting)
                if engine.defer_counters:
                    engine.pending_drafts += 4
                else:
                    engine.counter += 4
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def delta(self, **delta):
        self.event({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})

    def event(self, value):
        # SSE permits multline data fields. Divide a multibyte character across network writes.
        payload = json.dumps(value, ensure_ascii=False, indent=1)
        wire = ("\r\n".join("data: " + line for line in payload.splitlines()) + "\r\n\r\n").encode("utf-8")
        split = next((i + 1 for i, char in enumerate(wire) if char >= 192), 1)
        self.wfile.write(wire[:split])
        self.wfile.flush()
        self.wfile.write(wire[split:])
        self.wfile.flush()


@contextmanager
def fake_engine(*args, **kwargs):
    server = Engine(*args, **kwargs)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def no_gpu():
    return {"at_s": time.monotonic(), "gpus": {}, "error": "test has no GPU"}


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class BenchmarkTests(unittest.TestCase):
    @patch.object(bench, "gpu_sample", no_gpu)
    def test_fixed_identity_reproduces_prompts_across_fresh_backends(self):
        hashes=[]
        for _ in range(2):
            with fake_engine() as engine, tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                bench.main(["--urls",engine.url,"--model","test","--run-id","matched-fixture-1",
                            "--widths","1","--prompt-tokens","100","--output-tokens","4",
                            "--output-dir",tmp,"--draft-description","off"])
                hashes.append([r["prompt_hash"] for r in read_records(Path(tmp)/"requests.jsonl")])
        self.assertEqual(hashes[0],hashes[1])

    def setUp(self):
        settle_spec = bench.settle_spec

        def settle_with_clock(initial, capture, pending):
            owner = threading.get_ident()
            elapsed = 0

            def monotonic():
                # Keep the HTTP metrics samples on the same clock as the requests.
                return elapsed if threading.get_ident() == owner else time.monotonic()

            def sleep(seconds):
                nonlocal elapsed
                elapsed += seconds

            clock = SimpleNamespace(monotonic=monotonic, sleep=sleep)
            with patch.object(bench, "time", clock):
                return settle_spec(initial, capture, pending)

        settle = patch.multiple(bench, SPEC_STABLE_S=0.14, SPEC_SETTLE_LIMIT_S=0.45, SPEC_POLL_S=0.02)
        settle.start()
        self.addCleanup(settle.stop)
        settle_clock = patch.object(bench, "settle_spec", settle_with_clock)
        settle_clock.start()
        self.addCleanup(settle_clock.stop)

    @patch.object(bench, "gpu_sample", no_gpu)
    def test_wave_calibration_occupancy_cache_and_privacy(self):
        with fake_engine(observed_occupancy=(1, 1)) as engine, tempfile.TemporaryDirectory() as tmp, \
                redirect_stdout(io.StringIO()):
            path = Path(tmp)
            fixture = path / "fixture.json"
            fixture.write_text(json.dumps({"system": "PRIVATE unique system", "user": "PRIVATE conclusion"}),
                               encoding="utf-8")
            self.assertEqual(bench.main([
                "--urls", engine.url + "/v1", "--model", "test", "--output-dir", str(path),
                "--widths", "2", "--prompt-tokens", "100", "--output-tokens", "4",
                "--fixture-json", str(fixture), "--draft-description", "draft test",
            ]), 0)
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            waves = summary["waves"]
            self.assertEqual([wave["phase"] for wave in waves], ["cold", "warm-1", "warm-2"])
            for wave in waves:
                self.assertEqual(wave["peak_running"], 1)
                self.assertEqual(wave["peak_waiting"], 1)
                self.assertEqual(wave["accepted_http"], 2)
                self.assertEqual(wave["reported_output_tokens"], 8)
                self.assertAlmostEqual(wave["wall_output_tok_s"] * wave["wall_s"], 8)
                self.assertGreater(wave["median_decode_tok_s_estimate"], 0)
                spec = wave["engine"][engine.url + "/v1"]["spec"]
                self.assertEqual(spec["drafted"], 8)
                self.assertEqual(spec["accepted"], 4)
                self.assertEqual(spec["accepted_by_pos"], {"0": 4})
                self.assertIsNone(spec["verified_by_pos"])
            self.assertEqual(summary["ready_gpu"]["error"], "test has no GPU")
            self.assertEqual(waves[0]["cache_range"], "0–0 (2/2)")
            self.assertEqual(waves[1]["cache_range"], "20–20 (2/2)")
            requests = read_records(path / "requests.jsonl")
            self.assertTrue(all(r["finish_reason"] == "length" for r in requests))
            self.assertTrue(all(r["usage"]["prompt_tokens"] == r["prompt_tokenizer_count"] for r in requests))
            self.assertTrue(all(abs(r["prompt_tokenizer_count"] - 100) <= 2 for r in requests[:2]))
            self.assertTrue(all(r["prompt_tokenizer_source"] == "chat /tokenize" for r in requests))
            self.assertTrue(all(r["sse_done_marker"] for r in requests))
            self.assertEqual(len({r["lane"] for r in requests}), 2)
            self.assertEqual(len({r["prompt_hash"] for r in requests}), 6)
            self.assertEqual({body["messages"][0]["content"].splitlines()[0] for body in engine.history[:2]},
                             {body["messages"][0]["content"].splitlines()[0] for body in engine.history[2:4]})
            self.assertTrue(all(body["messages"][2]["content"] == "café私te" for body in engine.history[2:]))
            self.assertTrue(all(body["chat_template_kwargs"] == {"enable_thinking": False}
                                for body in engine.history))
            self.assertTrue(all("return_spec_tokens_details" not in body for body in engine.history))
            for filename in ("requests.jsonl", "samples.jsonl", "summary.json", "results.md"):
                payload = (path / filename).read_text(encoding="utf-8")
                self.assertNotIn("PRIVATE", payload)
                self.assertNotIn("café私te", payload)

    @patch.object(bench, "gpu_sample", no_gpu)
    def test_replica_deltas_and_missing_telemetry(self):
        with fake_engine(observed_occupancy=(1, 0)) as first, fake_engine(kind="llama", metrics=False) as second:
            endpoints = [bench.Endpoint(server.url, "test", 2) for server in (first, second)]
            lanes = [bench.build_lane(endpoint, str(index), 100, bench.DEFAULT_FIXTURE)
                     for index, endpoint in enumerate(endpoints)]
            evidence = {"samples": io.StringIO(), "requests": io.StringIO()}
            wave, results = bench.run_wave(lanes, 4, {"phase": "cold"}, evidence, slots=True)
            self.assertEqual([record["endpoint"] for record, _ in results], [first.url, second.url])
            self.assertIsNone(wave["peak_running"])
            self.assertEqual(wave["engine"][first.url]["peak_running"], 1)
            self.assertIsNone(wave["engine"][second.url]["peak_running"])
            self.assertEqual(wave["engine"][first.url]["spec"]["drafted"], 4)
            spec = wave["engine"][second.url]["spec"]
            self.assertEqual(spec["drafted"], 4)
            self.assertEqual(spec["drafted_source"], "sum of llama.cpp request timings")
            self.assertIsNone(spec["accepted_by_pos"])
            self.assertEqual(wave["engine"][second.url]["spec_final_status"], "metrics_unavailable")
            llama_result = results[1][0]
            self.assertEqual(llama_result["cache_source"], "llama.cpp timings.cache_n")
            self.assertEqual(llama_result["prompt_tokenizer_source"], "chat /apply-template + /tokenize")
            self.assertIn('"/slots"', evidence["samples"].getvalue())

    @patch.object(bench, "gpu_sample", no_gpu)
    def test_delayed_spec_publication_stays_in_its_wave(self):
        with fake_engine() as engine:
            engine.defer_counters = True
            settle_spec = bench.settle_spec

            def settle_with_delayed_publication(initial, capture, pending):
                polls = 0

                def capture_after_publication(urls):
                    nonlocal polls
                    polls += 1
                    if polls == 5:
                        # Publish after four idle stale scrapes, just before the initial quiet window ends.
                        engine.publish_counters()
                    return capture(urls)

                return settle_spec(initial, capture_after_publication, pending)

            endpoint = bench.Endpoint(engine.url, "test", 2)
            lane = bench.build_lane(endpoint, "lane", 100, bench.DEFAULT_FIXTURE)
            evidence = {"samples": io.StringIO(), "requests": io.StringIO()}
            for phase in ("cold", "warm-1"):
                with patch.object(bench, "settle_spec", settle_with_delayed_publication):
                    wave, outputs = bench.run_wave([lane], 4, {"phase": phase}, evidence)
                record = outputs[0][0]
                self.assertAlmostEqual(wave["wall_s"], record["ended_s"] - record["started_s"])
                self.assertAlmostEqual(wave["wall_output_tok_s"] * wave["wall_s"], 4)
                self.assertEqual(wave["engine"][engine.url]["spec_final_status"], "settled")
                self.assertEqual(wave["engine"][engine.url]["spec"]["drafted"], 4)
                self.assertEqual(wave["engine"][engine.url]["spec"]["accepted"], 2)
            raw = [json.loads(line) for line in evidence["samples"].getvalue().splitlines()]
            for phase, baseline in (("cold", 50), ("warm-1", 54)):
                values = {entry["phase"]: entry["endpoints"][engine.url]
                          for entry in raw if entry["wave"]["phase"] == phase and "endpoints" in entry}
                before = values["before"]
                immediate = values["immediate_after"]
                final = values["after"]
                counter = bench.SPEC["drafted"]
                self.assertEqual(bench.spec_signature(immediate)[-1], (counter, (), baseline))
                self.assertEqual(bench.counter_deltas(before, immediate)["drafted"], 0)
                self.assertEqual(bench.counter_deltas(before, final)["drafted"], 4)
                self.assertEqual(bench.gauge(final, "running"), 0)
                self.assertEqual(bench.gauge(final, "waiting"), 0)
                settling = [entry["endpoints"][engine.url] for entry in raw
                            if entry["wave"]["phase"] == phase and entry.get("phase") == "settling"]
                drafts = [bench.counter_deltas(before, sample)["drafted"] for sample in settling]
                self.assertEqual(drafts[:4], [0] * 4)
                self.assertEqual(drafts[4:], [4] * len(drafts[4:]))
                self.assertGreaterEqual((len(drafts) - 5) * bench.SPEC_POLL_S, bench.SPEC_STABLE_S)

    def test_stable_counters_with_queued_work_do_not_settle(self):
        queued = {"prometheus": [[bench.GAUGES["running"][0], {}, 0],
                                 [bench.GAUGES["waiting"][0], {}, 1],
                                 [bench.SPEC["drafted"], {}, 4]]}
        idle = {"prometheus": [[key, labels, 0 if key == bench.GAUGES["waiting"][0] else value]
                               for key, labels, value in queued["prometheus"]]}
        missing = {"prometheus": None}
        samples = {"queued": queued, "missing": missing, "idle": idle}
        with patch.multiple(bench, SPEC_STABLE_S=0.025, SPEC_SETTLE_LIMIT_S=0.08):
            _, status, polls = bench.settle_spec(
                samples, lambda urls: {url: samples[url] for url in urls}, samples)
        self.assertTrue(polls)
        self.assertEqual(status, {"queued": "settle_timeout", "missing": "metrics_unavailable", "idle": "settled"})

    @patch.object(bench, "gpu_sample", no_gpu)
    def test_explicit_sglang_reports_scheduler_and_per_request_drafts(self):
        with fake_engine(kind="sglang") as first, fake_engine(kind="sglang") as second, \
                tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            second.sglang_details = {"spec_num_proposed_drafts": 11, "spec_num_correct_drafts": 5,
                                     "spec_verify_ct": 4}
            path = Path(tmp)
            with patch.object(bench, "settle_spec", wraps=bench.settle_spec) as settle:
                self.assertEqual(bench.main([
                    "--urls", first.url + "," + second.url, "--model", "test", "--backend", "sglang",
                    "--widths", "3", "--prompt-tokens", "100", "--output-tokens", "4",
                    "--draft-description", "eagle", "--output-dir", str(path),
                ]), 0)
            self.assertTrue(all(not call.args[2] for call in settle.call_args_list))
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["backend"], "sglang")
            for wave in summary["waves"]:
                self.assertEqual((wave["peak_running"], wave["peak_waiting"], wave["accepted_http"]), (2, 1, 3))
                for engine, totals in ((first, (14, 8, 6)), (second, (11, 5, 4))):
                    report = wave["engine"][engine.url]
                    self.assertEqual(report["spec_final_status"], "sglang_request_details")
                    spec = report["spec"]
                    self.assertEqual((spec["drafted"], spec["accepted"], spec["verify_count"]), totals)
                    self.assertEqual(spec["drafted_source"], "sum of SGLang request spec_tokens_details")
                    self.assertIsNone(spec["accepted_by_pos"])
            self.assertTrue(all(row["sglang_spec_tokens_details"]["spec_verify_ct"] in (3, 4)
                                for row in read_records(path / "requests.jsonl")))
            self.assertTrue(all(body["return_spec_tokens_details"] is True for body in first.history + second.history))
            self.assertTrue(all("add_generation_prompt" not in body for body in first.tokenize_history
                                + second.tokenize_history))
            self.assertNotIn("sglang:spec_num_draft_tokens", (path / "samples.jsonl").read_text(encoding="utf-8"))

    @patch.object(bench, "gpu_sample", no_gpu)
    def test_sglang_missing_stats_do_not_become_zero_or_gauge_deltas(self):
        with fake_engine(kind="sglang") as engine:
            engine.sglang_details = {"spec_num_correct_drafts": 0}
            for backend in ("auto", "sglang"):
                endpoint = bench.Endpoint(engine.url, "test", 2, backend)
                lane = bench.build_lane(endpoint, "lane", 100, bench.DEFAULT_FIXTURE)
                wave, output = bench.run_wave([lane], 4, {"phase": "cold"},
                                              {"samples": io.StringIO(), "requests": io.StringIO()})
                report = wave["engine"][engine.url]
                self.assertIsNone(report["spec"]["drafted"])
                if backend == "auto":
                    self.assertIsNone(report["spec"]["accepted"])
                    self.assertNotIn("return_spec_tokens_details", engine.history[-1])
                    self.assertNotIn("sglang_spec_tokens_details", output[0][0])
                else:
                    self.assertEqual(report["spec"]["accepted"], 0)
                    self.assertEqual(report["spec_final_status"], "partial_request_details")

    @patch.object(bench, "gpu_sample", no_gpu)
    def test_fragmented_tool_calls_and_empty_args(self):
        with fake_engine() as engine, tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)
            self.assertEqual(bench.main(["--urls", engine.url, "--model", "test", "--quality",
                                         "--output-dir", str(path)]), 0)
            records = read_records(path / "requests.jsonl")
            self.assertEqual(len(records), 2)
            self.assertTrue(all(r["protocol_pass"] and r["finish_reason"] == "tool_calls" for r in records))
            self.assertTrue(all(r["tool_call_count"] == 1 for r in records))
            self.assertNotIn("Record the requested operation", (path / "requests.jsonl").read_text("utf-8"))
            engine.failure = "bad-tool"
            lane = bench.Lane(bench.Endpoint(engine.url, "test", 2), "quality", [
                {"role": "user", "content": bench.QUALITY[0][2]}], quality=bench.QUALITY[0])
            record, _ = bench.stream(lane, 10)
            self.assertFalse(record["protocol_pass"])

    def test_http_rate_timeout_and_missing_usage_are_visible(self):
        with fake_engine(kind="unavailable") as engine:
            endpoint = bench.Endpoint(engine.url, "test", 0.08)
            lane = bench.build_lane(endpoint, "lane", 100, bench.DEFAULT_FIXTURE)
            self.assertEqual(lane.tokens, (None, "unverified: tokenizer unavailable"))
            for failure, expected in (
                    ("http", "reasoning_control_rejected"), ("timeout", socket.timeout.__name__),
                    ("empty", "no_output")):
                with self.subTest(failure=failure):
                    engine.failure = failure
                    record, text = bench.stream(lane, 4)
                    self.assertIn(expected, [error["type"] for error in record["errors"]])
                    self.assertIsNone(record["finish_reason"])
                    self.assertIsNone(record["decode_tok_s_estimate"])
                    self.assertEqual(record["usage"], {})
                    self.assertEqual(text, "")
                    self.assertNotIn("PRIVATE", json.dumps(record))
                    if failure == "http":
                        self.assertEqual(record["errors"][0]["status"], 422)

    def test_plain_provenance_and_counter_reset(self):
        with fake_engine(kind="plain") as engine:
            endpoint = bench.Endpoint(engine.url, "test", 1)
            lane = bench.build_lane(endpoint, "lane", 100, bench.DEFAULT_FIXTURE)
            self.assertEqual(lane.tokens[1], "plain /tokenize")
            self.assertLessEqual(abs(lane.tokens[0] - 100), 2)
        name = bench.SPEC["drafted"]
        before = {"prometheus": [[name, {"model_name": "one"}, 40], [name, {"model_name": "two"}, 20]]}
        after = {"prometheus": [[name, {"model_name": "one"}, 90], [name, {"model_name": "two"}, 1]]}
        self.assertIsNone(bench.counter_deltas(before, after)["drafted"])

    def test_strata_tokenizer_converts_chat_payload_and_caches_discovery(self):
        messages = [{"role": "system", "content": "one"}, {"role": "user", "content": "ask"},
                    {"role": "system", "content": "two"}, {"role": "assistant", "content": "answer"}]
        tool = bench.tool_definition("record", {"event": {}})
        tools = [tool, {"type": "other"}, {"type": "function", "function": {"name": "refresh"}}]
        for backend in ("auto", "strata"):
            with self.subTest(backend=backend), fake_engine(kind="strata") as engine:
                endpoint = bench.Endpoint(engine.url + "/v1/", "test", 2, backend)
                self.assertEqual(endpoint.tokenize(messages, tools), (23, bench.STRATA_TOKENIZER))
                attempted_chat = 1 if backend == "auto" else 0
                self.assertEqual(len(engine.tokenize_history), attempted_chat + 1)
                self.assertEqual(engine.tokenize_history[-1], {
                    "model": "test", "messages": [messages[1], messages[3]], "system": "one\ntwo",
                    "tools": [{"name": "record", "description": tool["function"]["description"],
                               "input_schema": tool["function"]["parameters"]},
                              {"name": "refresh", "description": "", "input_schema": {"type": "object"}}],
                })
                self.assertTrue(endpoint.is_strata)
                self.assertEqual(endpoint.tokenize(messages[1:2]), (23, bench.STRATA_TOKENIZER))
                self.assertEqual(len(engine.tokenize_history), attempted_chat + 2)
                self.assertEqual(engine.tokenize_history[-1], {"model": "test", "messages": [messages[1]]})
                for bad_count in (None, True, -1, 1.5, "23"):
                    with self.subTest(bad_count=bad_count):
                        engine.strata_tokens = {"input_tokens": bad_count}
                        self.assertEqual(endpoint.tokenize(messages), (None, "unverified: tokenizer unavailable"))
                        self.assertIn(bench.STRATA_TOKENIZER, endpoint.tokenizer_errors)

    @patch.object(bench, "gpu_sample", no_gpu)
    def test_strata_counts_use_native_request_timings(self):
        import steady_load as steady

        with fake_engine(kind="strata") as engine, patch.object(bench, "settle_spec", wraps=bench.settle_spec) as settle:
            endpoint = bench.Endpoint(engine.url, "test", 5, "strata")
            messages = [{"role": "user", "content": "test"}]
            lane = bench.Lane(endpoint, "lane", messages, tokens=endpoint.tokenize(messages))
            records = []
            for timings, drafted, accepted, status in (
                    ({"draft_n": 7, "draft_n_accepted": 4}, 7, 4, "strata_request_details"),
                    ({"draft_n": 0, "draft_n_accepted": 0}, 0, 0, "strata_request_details"),
                    ({"draft_n": 7}, 7, None, "partial_request_details"),
                    ({}, None, None, "request_details_unavailable")):
                with self.subTest(timings=timings):
                    engine.strata_timings = timings
                    wave, outputs = bench.run_wave([lane], 4, {}, {"samples": io.StringIO(), "requests": io.StringIO()})
                    report = wave["engine"][endpoint.url]
                    self.assertEqual(report["spec_final_status"], status)
                    self.assertEqual((report["spec"]["drafted"], report["spec"]["accepted"]), (drafted, accepted))
                    if drafted is not None:
                        self.assertEqual(report["spec"]["drafted_source"], "sum of PolyStrata request timings")
                    self.assertEqual(settle.call_args.args[2], set())
                    record = outputs[0][0]
                    records.append(record)
                    report = steady.speculation([endpoint], [record], ({}, {}), ({}, {}))["engines"][endpoint.url]
                    self.assertEqual(report["source"], "PolyStrata native request timings")
                    self.assertEqual((report["drafted"], report["accepted"]), (drafted, accepted))
            totals = steady.speculation([endpoint], records, ({}, {}), ({}, {}))["totals"]
            self.assertIsNone(totals["drafted"])
            self.assertIsNone(totals["accepted"])


if __name__ == "__main__":
    unittest.main()
