#!/usr/bin/env python3
"""Measure cold and extended chat waves through one or two local model servers."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
import uuid


THINKING_OFF = {"enable_thinking": False}
STRATA_TOKENIZER = "Anthropic /v1/messages/count_tokens"
DEFAULT_FIXTURE = {
    "system": "You maintain a Java service. Use the incident material to produce a specific technical review.",
    "user": ("Review this service for related operational risks. Discuss the likely causes, alternatives, "
             "and a staged rollout with tests. Give a detailed technical report."),
}
# Source names come from the servers' Prometheus exporters.
GAUGES = {
    "running": ("vllm:num_requests_running", "llamacpp:requests_processing", "sglang:num_running_reqs"),
    "waiting": ("vllm:num_requests_waiting", "llamacpp:requests_deferred", "sglang:num_queue_reqs"),
}
SPEC = {
    "drafted": "vllm:spec_decode_num_draft_tokens",
    "accepted": "vllm:spec_decode_num_accepted_tokens",
    "drafts": "vllm:spec_decode_num_drafts",
    "accepted_by_pos": "vllm:spec_decode_num_accepted_tokens_per_pos",
    "verified_by_pos": "vllm:spec_decode_num_verified_tokens_per_pos",
}
OBSERVED_COUNTERS = {
    "vllm:request_prefill_time_seconds_sum", "vllm:request_prefill_time_seconds_count",
    "vllm:prompt_tokens_total", "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total",
}
SGLANG_SPEC = {
    "drafted": "spec_num_proposed_drafts",
    "accepted": "spec_num_correct_drafts",
    "verify_count": "spec_verify_ct",
}
SPEC_STABLE_S = 12
SPEC_SETTLE_LIMIT_S = 30
SPEC_POLL_S = 0.5
QUALITY = (
    ("record", {"event": {"kind": "cache", "values": [3, True, None]}},
     'Call record exactly once with {"event":{"kind":"cache","values":[3,true,null]}}.'),
    ("refresh", {}, "Call refresh exactly once with an empty JSON object."),
)
HTTP_ERRORS = (OSError, HTTPError, URLError, http.client.HTTPException, ValueError)
METRIC = re.compile(r'^([:\w]+)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?$')
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode("utf-8")).hexdigest()


def http(url, body=None, timeout=2, accept="application/json"):
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    return urlopen(Request(url, data=payload, headers={"Accept": accept, "Content-Type": "application/json"}),
                   timeout=timeout)


def http_json(url, body=None, timeout=2):
    with http(url, body, timeout) as response:
        return json.load(response)


def error_detail(error):
    # Server errors can echo fixture text. Keep only the category and status.
    if isinstance(error, HTTPError):
        return {"type": type(error).__name__, "status": error.code}
    if isinstance(error, URLError) and isinstance(error.reason, OSError):
        error = error.reason
    return {"type": type(error).__name__}


def read_sse(response, deadline):
    """Group data lines into events before decoding UTF-8 and JSON."""
    data = []
    for line in response:
        if time.monotonic() > deadline:
            raise TimeoutError
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data.append(line[5:].removeprefix(b" "))
        elif not line and data:
            yield b"\n".join(data)
            data.clear()
    if data:
        yield b"\n".join(data)


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def token_count(payload):
    count = payload.get("count")
    if type(count) is int and count > 0:
        return count
    tokens = payload.get("tokens")
    if isinstance(tokens, list) and tokens:
        return len(tokens)
    raise ValueError("Tokenizer returned no count")


class Endpoint:
    def __init__(self, url, model, timeout, backend="auto"):
        self.url = url.rstrip("/")
        self.root = self.url.removesuffix("/v1")
        self.chat = self.root + "/v1/chat/completions"
        self.model = model
        self.timeout = timeout
        self.backend = backend
        self.tokenizer = None
        self.tokenizer_errors = {}
        self.metric_path = None
        self.spec_seen = False
        self.spec_pending = False

    @property
    def is_strata(self):
        return self.backend == "strata" or (self.backend == "auto" and self.tokenizer == STRATA_TOKENIZER)

    def strata_token_count(self, messages, tools, timeout):
        request = {"model": self.model, "messages": [item for item in messages if item["role"] != "system"]}
        system = [item["content"] for item in messages if item["role"] == "system"]
        if system:
            request["system"] = "\n".join(system)
        if tools:
            request["tools"] = [
                {"name": function["name"], "description": function.get("description", ""),
                 "input_schema": function.get("parameters", {"type": "object"})}
                for item in tools if item.get("type") == "function"
                for function in [item["function"]]
            ]
        result = http_json(self.root + "/v1/messages/count_tokens", request, timeout)
        count = result["input_tokens"]
        if type(count) is not int or count < 0:
            raise ValueError("Invalid input_tokens from PolyStrata")
        return count

    def tokenize(self, messages, tools=None):
        body = {"model": self.model, "messages": messages,
                "chat_template_kwargs": THINKING_OFF}
        if tools:
            body["tools"] = tools
        timeout = min(self.timeout, 120)
        chat, template, plain = "chat /tokenize", "chat /apply-template + /tokenize", "plain /tokenize"
        methods = (chat, template, plain)
        if self.is_strata:
            methods = (STRATA_TOKENIZER,)
        elif self.backend == "auto":
            methods = (chat, template, STRATA_TOKENIZER, plain)
        for method in (self.tokenizer,) if self.tokenizer else methods:
            try:
                if method == STRATA_TOKENIZER:
                    count = self.strata_token_count(messages, tools, min(timeout, 30))
                    self.tokenizer = method
                    return count, method
                if method == chat:
                    # SGLang renders messages as for chat completions when this option is omitted.
                    request = body if self.backend == "sglang" else {**body, "add_generation_prompt": True}
                    result = http_json(self.root + "/tokenize", request, timeout)
                elif method == template:
                    rendered = http_json(self.root + "/apply-template", body, timeout)["prompt"]
                    result = http_json(self.root + "/tokenize",
                                       {"model": self.model, "content": rendered,
                                        "parse_special": True, "add_special": True}, timeout)
                else:
                    joined = "\n".join(msg["content"] for msg in messages)
                    try:
                        result = http_json(self.root + "/tokenize", {"model": self.model, "prompt": joined}, timeout)
                    except HTTPError as error:
                        if error.code not in (400, 422):
                            raise
                        result = http_json(self.root + "/tokenize", {"model": self.model, "content": joined}, timeout)
                count = token_count(result)
                self.tokenizer = method
                return count, method
            except (*HTTP_ERRORS, KeyError, TypeError) as error:
                self.tokenizer_errors[method] = error_detail(error)
        return None, "unverified: tokenizer unavailable"

    def metrics(self, slots=False):
        sample = {"at_s": time.monotonic(), "prometheus": None, "errors": {}}
        fallback = ("/metrics", "/metrics/prometheus", "/metrics?" + urlencode({"model": self.model}))
        paths = self.metric_path or fallback
        for path in paths if isinstance(paths, tuple) else (paths,):
            try:
                with http(self.root + path, timeout=1, accept="text/plain") as response:
                    metrics = parse_metrics(response.read().decode("utf-8"))
                if not metrics:
                    raise ValueError("No recognized metrics")
                self.metric_path = path
                sample.update(prometheus=metrics, metrics_path=path)
                self.spec_seen = self.spec_seen or reports_spec_or_vllm(sample)
                break
            except HTTP_ERRORS as error:
                sample["errors"][path] = error_detail(error)
        if slots:
            try:
                values = http_json(self.root + "/slots")
                sample["slots"] = [{"id": s.get("id"), "is_processing": s.get("is_processing"),
                                    "n_ctx": s.get("n_ctx")} for s in values]
            except (*HTTP_ERRORS, TypeError, AttributeError) as error:
                sample["errors"]["/slots"] = error_detail(error)
        return sample


def parse_metrics(raw):
    wanted = {name for names in GAUGES.values() for name in names} | set(SPEC.values()) | OBSERVED_COUNTERS
    result = []
    for line in raw.splitlines():
        match = METRIC.match(line)
        if not match:
            continue
        name, raw_labels, value = match.groups()
        name = name.removesuffix("_total") if name.startswith("vllm:spec_decode_") else name
        if name in wanted and (value := number(float(value))) is not None:
            result.append([name, dict(LABEL.findall(raw_labels or "")), value])
    return result


def gauge(sample, field):
    if sample["prometheus"] is not None:
        for name in GAUGES[field]:
            # SGLang's empty priority label already holds the total across priorities.
            entries = [value for key, labels, value in sample["prometheus"]
                       if key == name and (not name.startswith("sglang:") or not labels.get("priority"))]
            if entries:
                return sum(entries)
    slots = sample.get("slots")
    if field == "running" and slots and all(type(slot["is_processing"]) is bool for slot in slots):
        return sum(slot["is_processing"] for slot in slots)
    return None


def counter_deltas(before, after):
    def series(sample, name):
        return {tuple(sorted(labels.items())): value for key, labels, value in sample["prometheus"] or []
                if key == name}

    deltas = {}
    for field, name in SPEC.items():
        start, end = series(before, name), series(after, name)
        if not start or start.keys() != end.keys() or any(end[key] < start[key] for key in start):
            deltas[field] = None
            continue
        if field.endswith("_by_pos"):
            by_position = {}
            for key, value in start.items():
                position = dict(key).get("position")
                if position is not None:
                    by_position[position] = by_position.get(position, 0) + end[key] - value
            deltas[field] = by_position or None
        else:
            deltas[field] = sum(end[key] - value for key, value in start.items())
    return deltas


def spec_signature(sample):
    return sorted((key, tuple(sorted(labels.items())), value)
                  for key, labels, value in sample["prometheus"] or [] if key in SPEC.values())


def reports_spec_or_vllm(sample):
    return any(key in SPEC.values() or key.startswith("vllm:num_requests_")
               for key, _, _ in sample["prometheus"] or [])


def settle_spec(initial, capture, pending):
    """Wait for idle occupancy and a quiet spec counter window on each relevant endpoint."""
    latest, statuses, previous, quiet_since = dict(initial), {}, {}, {}
    pending = set(pending)
    polls = []
    deadline = time.monotonic() + SPEC_SETTLE_LIMIT_S
    sample = initial
    while pending:
        sampled_at = time.monotonic()
        for url in tuple(pending):
            data = sample[url]
            latest[url] = data
            if gauge(data, "running") != 0 or gauge(data, "waiting") != 0:
                quiet_since.pop(url, None)
                continue
            signature = spec_signature(data)
            if signature != previous.get(url) or url not in quiet_since:
                previous[url], quiet_since[url] = signature, sampled_at
            if sampled_at - quiet_since[url] >= SPEC_STABLE_S:
                statuses[url] = "settled" if signature else "counters_unavailable"
                pending.remove(url)
        if not pending or sampled_at >= deadline:
            break
        time.sleep(min(SPEC_POLL_S, deadline - sampled_at))
        sample = capture(pending)
        polls.append(sample)
    for url in pending:
        data = latest[url]
        if data["prometheus"] is None:
            statuses[url] = "metrics_unavailable"
        elif gauge(data, "running") is None or gauge(data, "waiting") is None:
            statuses[url] = "idle_gauges_unavailable"
        else:
            statuses[url] = "settle_timeout"
    return latest, statuses, polls


def gpu_sample():
    fields = ("index", "memory.used", "memory.free", "utilization.gpu", "power.draw",
              "power.limit", "temperature.gpu", "clocks.sm", "clocks.mem", "fan.speed")
    started = time.monotonic()
    try:
        result = subprocess.run(["nvidia-smi", "--id=0,1", "--query-gpu=" + ",".join(fields),
                                 "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True, timeout=3)
        rows = {}
        for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            index, *values = row
            if index in ("0", "1"):
                rows[index] = {field: float(value) if re.fullmatch(r"\d+(\.\d+)?", value.strip()) else None
                               for field, value in zip(fields[1:], values)}
        return {"at_s": started, "completed_s": time.monotonic(), "gpus": rows,
                "error": None if rows else "no GPUs 0 or 1"}
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"at_s": started, "completed_s": time.monotonic(), "gpus": {}, "error": type(error).__name__}


def tool_definition(name, args):
    properties = {"event": {"type": "object"}} if args else {}
    return {"type": "function", "function": {"name": name, "description": "Record the requested operation.",
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}}


def same_json(first, second):
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


@dataclass
class Lane:
    endpoint: Endpoint
    identifier: str
    messages: list
    quality: tuple | None = None
    tokens: tuple = (None, "not calibrated")
    previous_error: bool = False
    response_format: dict[str, str] | None = None

    @property
    def tools(self):
        return [tool_definition(*self.quality[:2])] if self.quality else None


def stream(lane, max_tokens):
    endpoint = lane.endpoint
    body = {"model": endpoint.model, "messages": lane.messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0, "chat_template_kwargs": THINKING_OFF}
    if endpoint.backend == "sglang":
        body["return_spec_tokens_details"] = True
    if lane.tools:
        body.update(tools=lane.tools, tool_choice="auto")
    if lane.response_format is not None:
        body["response_format"] = lane.response_format
    started = time.monotonic()
    first = last = headers = None
    usage = finish = None
    content, calls, problems = [], {}, []
    timings = {}
    sglang_details = None
    reasoning = False
    done = False
    try:
        with http(endpoint.chat, body, endpoint.timeout, accept="text/event-stream") as response:
            headers = time.monotonic()
            for packet in read_sse(response, started + endpoint.timeout):
                arrived = time.monotonic()
                if arrived - started > endpoint.timeout:
                    raise TimeoutError
                if packet == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(packet)
                if "error" in chunk:
                    problems.append({"type": "server_stream_error"})
                    break
                usage = chunk.get("usage") or usage
                timings.update(chunk.get("timings") or {})
                extension = chunk.get("sglext")
                if endpoint.backend == "sglang" and isinstance(extension, dict):
                    details = extension.get("spec_tokens_details")
                    if isinstance(details, dict):
                        sglang_details = {key: details[key] for key in SGLANG_SPEC.values()
                                          if type(details.get(key)) is int and details[key] >= 0}
                for choice in chunk.get("choices") or []:
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    thinking = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    tool_calls = delta.get("tool_calls") or []
                    if text or thinking or any(call.get("function") for call in tool_calls):
                        first = arrived if first is None else first
                        last = arrived
                    content.append(text)
                    reasoning = reasoning or bool(thinking)
                    for call in tool_calls:
                        index = call["index"]
                        parts = calls.setdefault(index, {"name": "", "arguments": ""})
                        for key in parts:
                            parts[key] += (call.get("function") or {}).get(key) or ""
    except HTTPError as error:
        problems.append(error_detail(error))
        if error.code in (400, 422):
            try:
                body = error.read(8192).lower()
            except HTTP_ERRORS:
                body = b""
            if b"chat_template_kwargs" in body or b"enable_thinking" in body:
                problems.append({"type": "reasoning_control_rejected"})
            if endpoint.backend == "sglang" and b"return_spec_tokens_details" in body:
                problems.append({"type": "spec_details_control_rejected"})
            if lane.response_format is not None and b"response_format" in body:
                problems.append({"type": "response_format_rejected"})
        error.close()
    except (*HTTP_ERRORS, TypeError, AttributeError, KeyError) as error:
        problems.append(error_detail(error))
    if isinstance(usage, dict):
        # Preserve all numerics without persisting arbitrary extension strings from the server.
        usage = numeric_tree(usage)
    else:
        usage = {}
    completion = number(usage.get("completion_tokens"))
    if first is None:
        problems.append({"type": "no_output"})
    if finish is None:
        problems.append({"type": "missing_finish_reason"})
    if completion is None:
        problems.append({"type": "missing_completion_usage"})
    if number(usage.get("prompt_tokens")) is None:
        problems.append({"type": "missing_prompt_usage"})
    if reasoning:
        problems.append({"type": "reasoning_emitted_with_enable_thinking_false"})
    answer = "".join(content)
    quality_pass = None
    if lane.quality:
        name, expected, _ = lane.quality
        try:
            call, = calls.values()
            valid = call["name"] == name and same_json(json.loads(call["arguments"]), expected)
        except ValueError:
            valid = False
        quality_pass = valid and finish == "tool_calls" and not problems
    cache = number((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    cache_source = "usage.prompt_tokens_details.cached_tokens"
    if cache is None:
        cache = number(timings.get("cache_n"))
        cache_source = None if cache is None else (
            "PolyStrata timings.cache_n" if endpoint.is_strata else "llama.cpp timings.cache_n")
    end = time.monotonic()
    return {
        "lane": lane.identifier, "endpoint": endpoint.url, "started_s": started, "ended_s": end,
        "headers_after_s": headers - started if headers is not None else None,
        "ttft_s": first - started if first is not None else None,
        "decode_span_s": last - first if first is not None else None,
        "decode_tok_s_estimate": (completion - 1) / (last - first)
        if first is not None and last > first and completion is not None and completion > 1 else None,
        "finish_reason": finish, "sse_done_marker": done, "errors": problems,
        "usage": usage, "cached_tokens": cache, "cache_source": cache_source,
        **({"sglang_spec_tokens_details": sglang_details} if endpoint.backend == "sglang" else {}),
        "server_timings": {key: number(timings.get(key)) for key in
                           ("prompt_n", "cache_n", "predicted_n", "predicted_per_second", "draft_n", "draft_n_accepted")},
        "prompt_tokenizer_count": lane.tokens[0], "prompt_tokenizer_source": lane.tokens[1],
        "prompt_hash": digest(lane.messages), "assistant_hash": digest([answer, calls]),
        "tool_call_count": len(calls), "protocol_pass": quality_pass, "prior_wave_error": lane.previous_error,
        "content_check": "protocol" if lane.quality else "not evaluated",
        "thinking": ("emitted" if reasoning else "no separate reasoning emitted"
                     if finish is not None else "request failed or incomplete"),
    }, answer


def numeric_tree(obj):
    output = {}
    for key, value in obj.items():
        if isinstance(value, dict):
            output[key] = numeric_tree(value)
        elif number(value) is not None:
            output[key] = value
    return output


def build_lane(endpoint, identifier, target, fixture):
    # The lane marker is at the front, before any fixture text or padding.
    system = {"role": "system", "content": f"{digest(identifier)}\n{fixture['system']}"}
    prefix = fixture["user"] + "\n\nSource and event material:\n"
    fragment = ('final class CacheProbe { int retry(int attempt) { return attempt + 1; } }\n'
                'INFO stage=refresh region=blue retry=2 cache-hit=false elapsed-ms=44\n')
    padding = fragment * (max(0, target) // 4 + 2)

    def measure(size):
        messages = [system, {"role": "user", "content": prefix + padding[:size]}]
        return messages, endpoint.tokenize(messages)

    messages, info = measure(0)
    if info[0] is None:
        messages[1]["content"] += padding[:target * 4]
        return Lane(endpoint, identifier, messages, tokens=info)
    best, distance = (messages, info), abs(target - info[0])
    base_count = info[0]
    low, high, size = 1, len(padding), min(len(padding), target * 4)
    for _ in range(18):
        if distance <= 2 or low > high:
            break
        messages, info = measure(size)
        if info[0] is None:
            high = size - 1
            size = (low + high) // 2
            continue
        measured = info[0]
        if abs(target - measured) < distance:
            best, distance = (messages, info), abs(target - measured)
        if measured < target:
            low = size + 1
        else:
            high = size - 1
        # Scale the first estimate by the observed token density before falling back to bisection.
        # This avoids sending a many-times-oversized prompt to /tokenize after a small undershoot.
        proposed = round(size * (target - base_count) / max(1, measured - base_count))
        size = proposed if low <= proposed <= high else (low + high) // 2
    return Lane(endpoint, identifier, best[0], tokens=best[1])


def summarize_wave(records, before, samples, after, gpu_samples, spec_status, baseline_status):
    duration = max(record["ended_s"] for record in records) - min(record["started_s"] for record in records)
    counts = [record["usage"].get("completion_tokens") for record in records]
    reports = {}
    for url in before:
        endpoint_records = [r for r in records if r["endpoint"] == url]
        baseline_idle = gauge(before[url], "running") == gauge(before[url], "waiting") == 0
        baseline_ready = baseline_idle and baseline_status.get(url, "settled") == "settled"
        status = spec_status.get(url, "metrics_unavailable" if after[url]["prometheus"] is None
                                 else "counters_unavailable")
        delta = (counter_deltas(before[url], after[url]) if baseline_ready and status == "settled"
                 else dict.fromkeys(SPEC))
        if status == "sglang_request_details":
            request_counts = SGLANG_SPEC
            request_field = "sglang_spec_tokens_details"
            source = "sum of SGLang request spec_tokens_details"
        else:
            request_counts = {"drafted": "draft_n", "accepted": "draft_n_accepted"}
            request_field = "server_timings"
            source = ("sum of PolyStrata request timings" if status == "strata_request_details"
                      else "sum of llama.cpp request timings")
        coverage = {}
        for label, key in request_counts.items():
            values = [(r.get(request_field) or {}).get(key) for r in endpoint_records]
            coverage[label] = sum(value is not None for value in values)
            delta.setdefault(label, None)
            if delta[label] is None and values and all(value is not None for value in values):
                delta[label] = sum(values)
                delta[label + "_source"] = source
        if status in ("sglang_request_details", "strata_request_details"):
            delta["request_coverage"] = coverage
            if not any(coverage.values()):
                status = "request_details_unavailable"
            elif min(coverage.values()) < len(endpoint_records):
                status = "partial_request_details"
        reports[url] = {"spec": delta, "spec_final_status": status,
                        "spec_baseline_status": baseline_status.get(
                            url, "idle" if baseline_idle else "idle_unconfirmed"),
                        "baseline_running": gauge(before[url], "running"),
                        "baseline_waiting": gauge(before[url], "waiting"),
                        "peak_running": peak(gauge(sample[url], "running") for sample in samples),
                        "peak_waiting": peak(gauge(sample[url], "waiting") for sample in samples),
                        "submitted": len(endpoint_records)}
    occupancy = {}
    for field in GAUGES:
        concurrent = [[gauge(value, field) for value in batch.values()] for batch in samples]
        occupancy["peak_" + field] = peak(
            sum(values) if all(value is not None for value in values) else None for values in concurrent)
    spans = [r["decode_tok_s_estimate"] for r in records if r["decode_tok_s_estimate"] is not None]
    first = [r["ttft_s"] for r in records if r["ttft_s"] is not None]
    gpu_summary = {}
    for index in ("0", "1"):
        rows = [sample["gpus"].get(index, {}) for sample in gpu_samples]
        free = [row["memory.free"] for row in rows if row.get("memory.free") is not None]
        used = [row["memory.used"] for row in rows if row.get("memory.used") is not None]
        gpu_summary[index] = {"minimum_free_mib": min(free, default=None),
                              "maximum_used_mib": max(used, default=None)}
    return {
        "submitted": len(records), "accepted_http": sum(r["headers_after_s"] is not None for r in records),
        "completed_without_stream_errors": sum(not r["errors"] for r in records),
        "protocol_passes": sum(r["protocol_pass"] is True for r in records),
        "protocol_cases": sum(r["protocol_pass"] is not None for r in records),
        "wall_s": duration, "reported_output_tokens": sum(count for count in counts if count is not None),
        "output_counts_available": sum(count is not None for count in counts),
        "wall_output_tok_s": sum(counts) / duration if duration and None not in counts else None,
        "median_decode_tok_s_estimate": statistics.median(spans) if spans else None,
        "median_ttft_s": statistics.median(first) if first else None,
        "engine": reports, "in_wave_metrics_samples": len(samples), **occupancy,
        "gpus": gpu_summary,
    }


def peak(values):
    return max((value for value in values if value is not None), default=None)


def run_wave(lanes, max_tokens, wave, evidence, slots=False, collect_spec=True):
    endpoints = {lane.endpoint.url: lane.endpoint for lane in lanes}
    samples, gpus = [], []
    stop = threading.Event()
    worker_gate = threading.Barrier(len(lanes) + 1)

    with ThreadPoolExecutor(max_workers=len(endpoints)) as metrics_pool:
        def snapshot(urls=None):
            selected = {url: ep for url, ep in endpoints.items() if urls is None or url in urls}
            return dict(zip(selected, metrics_pool.map(lambda ep: ep.metrics(slots), selected.values())))

        # Poll GPU and HTTP separately so subprocess latency cannot delay engine samples.
        def monitor(destination, capture, period):
            while not stop.is_set():
                start = time.monotonic()
                destination.append(capture())
                stop.wait(max(0, period - (time.monotonic() - start)))

        def run(lane):
            worker_gate.wait()
            return stream(lane, max_tokens)

        before = snapshot()
        baseline_status, baseline_polls = {}, []
        pending = {url for url, ep in endpoints.items() if ep.spec_pending}
        if collect_spec and pending:
            before, baseline_status, baseline_polls = settle_spec(before, snapshot, pending)
        engine_thread = threading.Thread(target=monitor, args=(samples, snapshot, 0.25))
        gpu_thread = threading.Thread(target=monitor, args=(gpus, gpu_sample, 1))
        with ThreadPoolExecutor(max_workers=len(lanes)) as requests:
            futures = [requests.submit(run, lane) for lane in lanes]
            measured_start = time.monotonic()
            worker_gate.wait()
            engine_thread.start()
            gpu_thread.start()
            try:
                outputs = [future.result() for future in futures]
            finally:
                measured_end = time.monotonic()
                stop.set()
                engine_thread.join()
                gpu_thread.join()
        immediate = snapshot()
        relevant = {url for url, ep in endpoints.items()
                    if ep.backend != "sglang" and not ep.is_strata and (ep.spec_seen or url in pending)}
        if collect_spec:
            after, spec_status, settle_polls = settle_spec(immediate, snapshot, relevant)
        else:
            after, spec_status, settle_polls = immediate, dict.fromkeys(endpoints, "disabled"), []
        for url, ep in endpoints.items():
            if ep.backend == "sglang":
                spec_status[url] = "sglang_request_details"
            elif ep.is_strata:
                spec_status[url] = "strata_request_details"
            ep.spec_pending = spec_status.get(url) in (
                "settle_timeout", "metrics_unavailable", "idle_gauges_unavailable")
    records = [record for record, _ in outputs]
    for phase, batches in (("baseline_settling", baseline_polls), ("before", [before]), ("during", samples),
                           ("immediate_after", [immediate]), ("settling", settle_polls), ("after", [after])):
        for batch in batches:
            evidence["samples"].write(json.dumps({"wave": wave, "phase": phase, "endpoints": batch}) + "\n")
    for sample in gpus:
        evidence["samples"].write(json.dumps({"wave": wave, "gpu": sample}) + "\n")
    for record in records:
        evidence["requests"].write(json.dumps({"wave": wave, **record}) + "\n")
    for handle in evidence.values():
        handle.flush()
    wave_samples = [batch for batch in samples
                    if all(measured_start <= sample["at_s"] <= measured_end for sample in batch.values())]
    gpu_in_wave = [sample for sample in gpus if measured_start <= sample["at_s"] <= measured_end]
    return {**wave, **summarize_wave(records, before, wave_samples, after, gpu_in_wave,
                                    spec_status, baseline_status)}, outputs


def format_value(value):
    if value is None:
        return "—"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def summary_markdown(result):
    columns = ("Requested input", "Width", "Wave", "Reported prompt range", "Output tokens/s",
               "Decode tok/s est.", "TTFT s", "Running", "Waiting", "Reported cache tokens",
               "Drafted / accepted", "Completed", "Protocol")
    lines = ["# Chat benchmark", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for wave in result["waves"]:
        spec = [values["spec"] for values in wave["engine"].values()]
        spec_totals = [sum(item[key] for item in spec) if spec and all(item[key] is not None for item in spec)
                       else None for key in ("drafted", "accepted")]
        row = (wave["target_prompt_tokens"], wave["width"], wave["phase"], wave["prompt_range"],
               wave["wall_output_tok_s"], wave["median_decode_tok_s_estimate"], wave["median_ttft_s"],
               wave["peak_running"], wave["peak_waiting"], wave["cache_range"],
               " / ".join(map(format_value, spec_totals)),
               f'{wave["completed_without_stream_errors"]}/{wave["submitted"]}',
               f'{wave["protocol_passes"]}/{wave["protocol_cases"]}' if wave["protocol_cases"] else None)
        lines.append("| " + " | ".join(map(format_value, row)) + " |")
    return "\n".join(lines + ["", *result["measurement_notes"], ""])


def value_range(values):
    available = [value for value in values if value is not None]
    return f"{min(available)}–{max(available)} ({len(available)}/{len(values)})" if available else None


def run_benchmark(args):
    endpoints = [Endpoint(url, args.model, args.timeout, args.backend) for url in args.urls]
    fixture = DEFAULT_FIXTURE
    if args.fixture_json:
        fixture = json.loads(args.fixture_json.read_text(encoding="utf-8"))
        if not isinstance(fixture, dict) or any(not isinstance(fixture.get(key), str) for key in DEFAULT_FIXTURE):
            raise ValueError("Fixture JSON must contain system and user strings")
    # Using a fresh run identifier keeps repeated cold waves distinct without resetting shared caches.
    run_id = getattr(args, "run_id", None) or uuid.uuid4().hex
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {"run_id": run_id, "model": args.model, "backend": args.backend,
              "draft_description": args.draft_description,
              "ready_gpu": None, "waves": [], "measurement_notes": [
                  "Aggregate throughput uses reported completion usage over the whole request wave.",
                  "Per-conversation decode is estimated from the first and last output SSE events. "
                  "An event can contain several tokens.",
                  "Engine occupancy is sampled separately from accepted HTTP responses. "
                  "Prometheus counters and occupancy may include concurrent server traffic.",
                  "Prometheus speculation counters require idle occupancy and 12 seconds of unchanged counters "
                  "after the final stream, with a 30-second settling deadline outside wave timing. "
                  "SGLang uses final per-request draft details.",
                  "Prompt and cache ranges use server-reported usage or the documented llama.cpp timing fallback. "
                  "The count in parentheses shows evidence coverage.",
                  "GPU memory is measured in MiB. Readiness is the sample taken before the first wave.",
                  "A fixed run ID reproduces fixture bytes. Use it only across fresh backends and verify cold cache counts.",
                  "The thinking toggle is sent on every request. A completed response without a separate "
                  "reasoning field cannot prove that an engine honored the toggle.",
              ]}

    def persist():
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        (args.output_dir / "results.md").write_text(summary_markdown(result), encoding="utf-8")

    with (args.output_dir / "samples.jsonl").open("x", encoding="utf-8") as samples, \
         (args.output_dir / "requests.jsonl").open("x", encoding="utf-8") as requests:
        evidence = {"samples": samples, "requests": requests}

        def run(lanes, width, target, phase):
            if result["ready_gpu"] is None:
                result["ready_gpu"] = gpu_sample()
            wave, outputs = run_wave(lanes, args.output_tokens,
                                     {"width": width, "target_prompt_tokens": target, "phase": phase},
                                     evidence, args.slots, args.draft_description != "off")
            records = [record for record, _ in outputs]
            wave["prompt_range"] = value_range([record["usage"].get("prompt_tokens") for record in records])
            wave["tokenizer_prompt_range"] = value_range([record["prompt_tokenizer_count"] for record in records])
            wave["cache_range"] = value_range([record["cached_tokens"] for record in records])
            result["waves"].append(wave)
            result["tokenizers"] = {ep.url: {"source": ep.tokenizer, "errors": ep.tokenizer_errors} for ep in endpoints}
            persist()
            print(f'{phase} width={width} target={target} tok/s={format_value(wave["wall_output_tok_s"])}',
                  flush=True)
            return outputs

        if args.quality:
            # Run every case on every endpoint, in isolation.
            for endpoint_index, endpoint in enumerate(endpoints):
                for case_index, case in enumerate(QUALITY):
                    identifier = f"{run_id}-{endpoint_index}-{case_index}"
                    lane = Lane(endpoint, identifier, [{"role": "system", "content": identifier},
                                                       {"role": "user", "content": case[2]}], quality=case)
                    lane.tokens = endpoint.tokenize(lane.messages, lane.tools)
                    run([lane], 1, None, "quality")
        else:
            for target in args.prompt_tokens:
                for width in args.widths:
                    lanes = [
                        build_lane(endpoints[index % len(endpoints)], f"{run_id}-{target}-{width}-{index}",
                                   target, fixture)
                        for index in range(width)
                    ]
                    for phase in ("cold", "warm-1", "warm-2"):
                        outputs = run(lanes, width, target, phase)
                        if phase == "warm-2":
                            break
                        for lane, (record, answer) in zip(lanes, outputs):
                            lane.previous_error = bool(record["errors"]) or not answer
                            lane.messages.extend([
                                {"role": "assistant", "content": answer},
                                {"role": "user", "content": f"{lane.identifier} {phase}: "
                                 "A second region shows higher retry latency. Expand the review with specific "
                                 "measurements, regression tests and steps to restore normal service."},
                            ])
                            lane.tokens = lane.endpoint.tokenize(lane.messages)
    failed = any(wave["completed_without_stream_errors"] < wave["submitted"]
                 or wave["protocol_passes"] < wave["protocol_cases"] for wave in result["waves"])
    return int(failed)


def positive_csv(value):
    parts = tuple(int(item) for item in value.split(","))
    if not parts or any(item < 1 for item in parts) or len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError("Use distinct positive comma-separated integers")
    return parts


def local_urls(value):
    urls = tuple(url.strip().rstrip("/") for url in value.split(","))
    if not 1 <= len(urls) <= 2 or len(set(urls)) != len(urls):
        raise argparse.ArgumentTypeError("Use one or two distinct local HTTP URLs")
    for url in urls:
        parsed = urlsplit(url)
        if (parsed.scheme not in ("http", "https") or parsed.hostname not in ("localhost", "127.0.0.1", "::1")
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ("", "/v1")):
            raise argparse.ArgumentTypeError("Use localhost, 127.0.0.1 or [::1], with optional /v1")
    if len({url.removesuffix("/v1") for url in urls}) != len(urls):
        raise argparse.ArgumentTypeError("Use distinct local servers")
    return urls


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urls", required=True, type=local_urls)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", choices=("auto", "vllm", "llama", "sglang", "strata"), default="auto")
    parser.add_argument("--widths", type=positive_csv, default="1,2,4,6,8,12")
    parser.add_argument("--prompt-tokens", type=positive_csv, default="54000,90000")
    parser.add_argument("--output-tokens", type=int, default=480)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fixture-json", type=Path)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--slots", action="store_true")
    parser.add_argument("--draft-description", help="Loaded draft model or heuristic, or 'off'")
    parser.add_argument("--run-id", help="Fixed fixture identity for exact comparisons across freshly started backends")
    args = parser.parse_args(argv)
    if args.output_tokens <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--output-tokens and --timeout must be positive")
    if args.run_id is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", args.run_id):
        parser.error("--run-id must be 1–80 letters, digits, underscores or hyphens")
    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
