"""Exercise sustained timing, histories and counter accounting without a model or GPU."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import benchmark as bench
import steady_load as steady
from test_benchmark import fake_engine, no_gpu, read_records


GPU = {"error": None, "gpus": {"0": {"memory.free": 1400, "clocks.sm": 1620, "temperature.gpu": 71}}}
URLS = ("http://127.0.0.1:8001", "http://127.0.0.1:8002")
ANSWER = "Hidden assistant output"


def argv(path, urls=URLS[:1], *overrides):
    return [
        "--urls", ",".join(urls), "--model", "test", "--backend", "vllm",
        "--draft-description", "test draft", "--output-dir", str(path),
        "--run-id", "fixed-run", "--widths", "2", "--initial-lengths", "100,140",
        "--rounds", "2", "--output-tokens", "4", "--warm-growth-tokens", "80",
        "--max-context", "400", *overrides,
    ]


def summary(path):
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


class FakeEndpoint(bench.Endpoint):
    counts = {}

    def tokenize(self, messages, tools=None):
        return 4 * len(messages) + sum(len(message["content"].split()) for message in messages), "test chat"

    def metrics(self, slots=False):
        count = self.counts.get(self.url, 40)
        return {
            "prometheus": [[bench.GAUGES["running"][0], {}, 0], [bench.GAUGES["waiting"][0], {}, 0],
                           [bench.SPEC["drafted"], {}, count], [bench.SPEC["accepted"], {}, count // 2]],
            "errors": {},
        }


class SteadyTests(unittest.TestCase):
    def setUp(self):
        FakeEndpoint.counts = {}
        self.events = []
        self.sent = []
        self.cache_missing = None
        self.usage_missing = None
        self.prefix_loss = False
        self.final_unsettled = False
        self.runner_error_round = None
        self.prior_usage = {}
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        for name, replacement in [
            ("Endpoint", FakeEndpoint), ("run_wave", self.wave), ("settle_spec", self.settle),
            ("gpu_sample", lambda: GPU),
        ]:
            mocked = patch.object(bench, name, replacement)
            mocked.start()
            self.addCleanup(mocked.stop)

    def settle(self, initial, capture, pending):
        self.events.append("boundary")
        first = self.events[-2] == "cold"
        # Simulate publication after the last stream and after the initial metrics scrape.
        for url in pending:
            FakeEndpoint.counts[url] = 100 if first else 100 + sum(
                6 for meta, lanes in self.sent if meta["phase"] != "cold" for lane in lanes if lane.endpoint.url == url
            )
        latest = capture(pending)
        status = "settle_timeout" if not first and self.final_unsettled else "settled"
        return latest, dict.fromkeys(pending, status), [latest]

    def wave(self, lanes, output, metadata, evidence, slots=False, collect_spec=True):
        self.assertFalse(collect_spec)
        phase = metadata["phase"]
        self.events.append(phase)
        if self.runner_error_round == (metadata["width"], phase):
            raise RuntimeError("PRIVATE runner error")
        self.sent.append((metadata, copy.deepcopy(lanes)))
        base = {"cold": 1, "warm-1": 101, "warm-2": 120}[phase]
        records = []
        for index, lane in enumerate(lanes):
            started = base + index
            prompt = 4 * len(lane.messages) + sum(len(message["content"].split()) for message in lane.messages)
            cached = self.prior_usage.get(lane.identifier, 0)
            tags = (phase, index)
            if self.cache_missing == tags:
                cached = None
            if self.prefix_loss and phase == "warm-1":
                cached = 1
            count = None if self.usage_missing == tags else output
            self.prior_usage[lane.identifier] = prompt + output
            record = {
                "usage": {"prompt_tokens": prompt, "completion_tokens": count},
                "cached_tokens": cached, "lane": lane.identifier, "endpoint": lane.endpoint.url,
                "started_s": started, "ended_s": started + 4,
                "ttft_s": index + 1, "headers_after_s": 0.01, "decode_tok_s_estimate": 2 + index,
                "finish_reason": "length", "errors": [] if count is not None else [{"type": "missing_completion_usage"}],
                "prompt_hash": bench.digest(lane.messages),
            }
            records.append((record, ANSWER))
            evidence["requests"].write(json.dumps({"wave": metadata, **record}) + "\n")
        evidence["samples"].write(json.dumps({
            "wave": metadata, "gpu": {**GPU, "at_s": base + 1, "completed_s": base + 2},
        }) + "\n")
        return {
            **metadata, "submitted": len(lanes), "wall_output_tok_s": 8 if phase == "cold" else 4,
            "peak_running": 1, "peak_waiting": 1,
            "engine": {lane.endpoint.url: {"spec": {"drafted": 9876}, "spec_final_status": "unverified"}
                       for lane in lanes},
        }, records

    def test_contiguous_warm_rounds_use_exact_boundary_deltas(self):
        code = steady.main(argv(self.path))
        self.assertEqual(code, 0)
        width = summary(self.path)["widths"][0]
        warm = width["warm"]
        self.assertEqual(self.events, ["cold", "boundary", "warm-1", "warm-2", "boundary"])
        self.assertEqual((warm["started_s"], warm["ended_s"], warm["wall_s"]), (101, 125, 24))
        self.assertAlmostEqual(warm["wall_output_tok_s"], 16 / 24)
        self.assertEqual(warm["decode_tok_s_estimate"]["median"], 2.5)
        self.assertEqual(warm["ttft_s"], {"count": 4, "median": 1.5, "p95": 2, "max": 2})
        self.assertEqual(warm["request_latency_s"]["p95"], 4)
        self.assertEqual(warm["speculation"]["totals"]["drafted"], 24)
        self.assertEqual(warm["speculation"]["totals"]["accepted"], 12)
        self.assertEqual(len(warm["speculation"]["engines"]), 1)
        self.assertEqual(warm["peak_running"], 1)
        self.assertEqual(warm["round_cache_retention_confirmed"], 2)
        self.assertEqual(warm["gpu_under_load"]["gpus"]["0"]["clocks.sm"], {"min": 1620, "max": 1620, "count": 2})
        self.assertNotIn("spec", warm["rounds"][0]["engine"][URLS[0]])
        self.assertEqual(width["cold"]["cache_status"], "empty_reported")
        cold, first, second = [lanes[0] for _, lanes in self.sent]
        self.assertEqual(first.messages[:2], cold.messages)
        self.assertEqual(first.messages[2], {"role": "assistant", "content": ANSWER})
        self.assertEqual(second.messages[:4], first.messages)
        self.assertEqual(second.messages[4], {"role": "assistant", "content": ANSWER})
        self.assertNotEqual(first.messages[3]["content"], second.messages[5]["content"])
        self.assertIn("incident tool returned", first.messages[3]["content"])
        self.assertIsNone(first.tokens[0])
        for name in ("requests.jsonl", "samples.jsonl", "summary.json", "results.md"):
            self.assertNotIn(ANSWER, (self.path / name).read_text(encoding="utf-8"))
        phases = [row for row in read_records(self.path / "samples.jsonl") if row.get("kind") == "warm_boundary"]
        self.assertEqual([(row["phase"], row["sample"]) for row in phases], [
            ("before", "initial"), ("before", "poll"), ("before", "final"),
            ("after", "initial"), ("after", "poll"), ("after", "final"),
        ])

    def test_replica_routing_and_missing_values_remain_visible(self):
        self.cache_missing = ("warm-1", 0)
        self.usage_missing = ("warm-2", 1)
        self.final_unsettled = True
        self.assertEqual(steady.main(argv(self.path, URLS)), 1)
        width = summary(self.path)["widths"][0]
        self.assertEqual(width["status"], "warm_request_failed")
        warm = width["warm"]
        self.assertEqual(warm["rounds"][0]["history"]["known"], 1)
        self.assertEqual(warm["rounds"][0]["history"]["status"], "unknown")
        self.assertIsNone(warm["wall_output_tok_s"])
        self.assertEqual(warm["requests_missing_usage"], 1)
        self.assertEqual(warm["output_counts_available"], 3)
        self.assertEqual(warm["reported_output_tokens"], 12)
        self.assertEqual(set(warm["speculation"]["engines"]), set(URLS))
        for url, engine in warm["speculation"]["engines"].items():
            self.assertEqual(engine["status"], "unverified_boundaries")
            self.assertEqual(engine["after_status"], "settle_timeout")
            self.assertIsNone(engine["drafted"])
            self.assertTrue(all(url in {lane.endpoint.url for lane in lanes} for _, lanes in self.sent))
        self.assertIsNone(warm["speculation"]["totals"]["accepted"])

    def test_replica_counters_sum_once_per_engine(self):
        self.assertEqual(steady.main(argv(self.path, URLS)), 0)
        spec = summary(self.path)["widths"][0]["warm"]["speculation"]
        self.assertEqual([spec["engines"][url]["drafted"] for url in URLS], [12, 12])
        self.assertEqual(spec["totals"]["drafted"], 24)

    def test_context_limit_and_prefix_loss_preserve_evidence(self):
        self.assertEqual(steady.main(argv(self.path, URLS[:1], "--max-context", "280")), 1)
        width = summary(self.path)["widths"][0]
        self.assertEqual(width["status"], "context_limited")
        self.assertEqual(width["stopped_before_round"], 2)
        self.assertEqual(width["warm"]["completed_rounds"], 1)
        self.assertEqual(self.events, ["cold", "boundary", "warm-1", "boundary"])
        self.events.clear()
        self.sent.clear()
        self.prior_usage.clear()
        self.prefix_loss = True
        second = self.path / "prefix_loss"
        self.assertEqual(steady.main(argv(second)), 1)
        width = summary(second)["widths"][0]
        self.assertEqual(width["status"], "prefix_loss")
        self.assertEqual(width["warm"]["completed_rounds"], 1)
        self.assertEqual(width["warm"]["round_cache_retention_confirmed"], 0)

    def test_oversized_requested_context_skips_fixture_allocation_and_generation(self):
        with patch.object(bench, "build_lane", side_effect=AssertionError("oversized fixture allocation")):
            self.assertEqual(steady.main(argv(self.path, URLS[:1], "--initial-lengths", "1000000000")), 1)
        width = summary(self.path)["widths"][0]
        self.assertEqual(width["status"], "context_limited")
        self.assertEqual(width["context_limits"][0]["requested_context_tokens_with_output"], 1000000004)
        self.assertIsNone(width["cold"])
        self.assertEqual(self.events, [])

    def test_runner_error_keeps_completed_round_and_previous_width(self):
        self.runner_error_round = (2, "warm-2")
        first = self.path / "partial"
        with self.assertRaises(RuntimeError):
            steady.main(argv(first, URLS[:1], "--widths", "1,2"))
        data = summary(first)
        self.assertEqual(data["status"], "runner_error")
        self.assertEqual(data["widths"][0]["warm"]["completed_rounds"], 2)
        self.assertEqual(data["widths"][1]["warm"]["completed_rounds"], 1)
        self.assertIsNotNone(data["widths"][1]["cold"])
        self.assertNotIn("PRIVATE", (first / "summary.json").read_text(encoding="utf-8"))


class RequestStatsTests(unittest.TestCase):
    def test_native_details_require_complete_coverage_per_count(self):
        for backend, field, expected in [
            ("sglang", "sglang_spec_tokens_details",
             {"spec_num_proposed_drafts": 10, "spec_num_correct_drafts": 5, "spec_verify_ct": 4}),
            ("llama", "server_timings", {"draft_n": 10, "draft_n_accepted": 5}),
        ]:
            with self.subTest(backend=backend):
                ep = bench.Endpoint(URLS[0], "test", 1, backend=backend)
                exact = {"endpoint": ep.url, "errors": [], "finish_reason": "length", field: expected}
                records = [exact, {**exact, field: {next(iter(expected)): 2}}]
                counts = steady.speculation([ep], records, ({}, {}), ({}, {}))
                report = counts["engines"][ep.url]
                self.assertEqual(report["status"], "partial_request_details")
                self.assertEqual(report["request_coverage"]["drafted"], 2)
                self.assertEqual(report["request_coverage"]["accepted"], 1)
                self.assertEqual(counts["totals"]["drafted"], 12)
                self.assertIsNone(counts["totals"]["accepted"])


class HttpContractTests(unittest.TestCase):
    def test_fixed_initial_prompts_and_delayed_publication(self):
        hashes = []
        for _ in range(2):
            with fake_engine() as engine, tempfile.TemporaryDirectory() as tmp, \
                    patch.object(bench, "gpu_sample", no_gpu), \
                    patch.multiple(bench, SPEC_STABLE_S=0.12, SPEC_POLL_S=0.02, SPEC_SETTLE_LIMIT_S=0.5):
                engine.publish_delay = 0.08
                path = Path(tmp)
                # The shared fake reports 20 cached tokens, below the sustained retention threshold.
                code = steady.main(argv(path, (engine.url,), "--widths", "1"))
                self.assertEqual(code, 1)
                self.assertEqual(len(engine.history), 2)
                self.assertEqual(engine.history[1]["messages"][2]["content"], "café私te")
                width = summary(path)["widths"][0]
                self.assertEqual(width["status"], "prefix_loss")
                self.assertEqual(width["warm"]["speculation"]["totals"]["drafted"], 4)
                self.assertEqual(width["warm"]["speculation"]["totals"]["accepted"], 2)
                requests = read_records(path / "requests.jsonl")
                self.assertIsNone(requests[1]["prompt_tokenizer_count"])
                hashes.append(requests[0]["prompt_hash"])
                self.assertNotIn("café", (path / "requests.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(hashes[0], hashes[1])


if __name__ == "__main__":
    unittest.main()
