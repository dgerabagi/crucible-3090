#!/usr/bin/env python3
"""Run a prompt-free evidence benchmark for native, compiled Java coding jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import benchmark as bench


LENGTHS = (90484, 98280, 113913)
FILE = "RealmRule.java"
COMMAND = "java RealmRule.java"
ORDER = ("read_file", "patch", "terminal")
STRING = {"type": "string"}
TASK = """Repair the current RealmRule.java. Its return expression is wrong. Read the file with
read_file first, edit only with patch, then verify with the terminal command exactly
java RealmRule.java. Report success only after it passes and quote the marker printed
on its PASS line. The earlier archive and any prior assignments are historical."""
ERRORS = (*bench.HTTP_ERRORS, KeyError, TypeError, AttributeError, subprocess.SubprocessError)
TIMINGS = ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms",
           "queue_ms", "queued_ms", "queue_time_ms")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def local_http(url, body=None, timeout=2, accept="application/json"):
    # The CLI validates endpoints; disable ambient proxies and server redirects.
    data = None if body is None else json.dumps(body).encode("utf-8")
    opener = build_opener(ProxyHandler({}), NoRedirect())
    return opener.open(Request(url, data=data, headers={
        "Accept": accept, "Content-Type": "application/json",
    }), timeout=timeout)


def function(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


def catalog(path):
    if path is None:
        return [
            function("read_file", "Read the contents of a text file.", {"path": STRING}, ["path"]),
            function("patch", "Replace exact matching text in one file.",
                     {"path": STRING, "old_string": STRING, "new_string": STRING,
                      "replace_all": {"type": "boolean"}}, ["path", "old_string", "new_string"]),
            function("terminal", "Run the fixture verification command.", {"command": STRING}, ["command"]),
            *(function(f"unavailable_{index:02}", "Synthetic placeholder. Unavailable in this fixture.",
                       {"input": STRING}, ["input"]) for index in range(1, 28)),
        ]
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("tools")
    if not isinstance(raw, list):
        raise ValueError("Catalog must contain a list of native function tools")
    tools = []
    for entry in raw:
        spec = entry["function"]
        if (entry["type"] != "function" or not isinstance(spec["parameters"], dict)
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", spec["name"])):
            raise ValueError("Invalid native tool catalog")
        tools.append({"type": "function", "function": {key: spec[key] for key in
                      ("name", "description", "parameters", "strict") if key in spec}})
    names = {tool["function"]["name"] for tool in tools}
    if len(tools) != 30 or len(names) != 30 or not set(ORDER) <= names:
        raise ValueError("Catalog must contain 30 distinct tools including read_file, patch and terminal")
    return tools


def java_binary():
    java = os.environ.get("JAVA_BIN") or shutil.which("java")
    if not java or not Path(java).is_absolute() or not Path(java).is_file():
        raise ValueError("Java 11+ must be on PATH or specified as an absolute JAVA_BIN")
    result = subprocess.run([java, "-version"], capture_output=True, text=True, timeout=15, shell=False)
    match = re.search(r'version "(\d+)', result.stderr + result.stdout)
    if result.returncode or not match or int(match[1]) < 11:
        raise ValueError("Java 11+ is required")
    return java, int(match[1])


class Fixture:
    def __init__(self, directory, java, run_id, seed, width, lane, phase):
        self.path = directory / FILE
        self.java = java
        identity = [run_id, seed, width, lane, phase]
        self.marker = "RR-" + bench.digest(identity)[:24].upper()
        pair = random.Random(bench.digest(identity)).sample(range(12, 151), 2)
        offset = 11 + 2 * lane + 101 * (phase == "warm")
        cases = ", ".join(f"{{{a}, {b}, {a * b - max(a, b) + offset}}}"
                          for a, b in [(3, 4), (5, 2), (6, 6), (1, 9), pair])
        self.prefix = ("public class RealmRule {\n"
                       f"    // Compute the product minus the larger operand, then add {offset}.\n"
                       "    static int rule(int a, int b) {\n")
        self.suffix = f"""    }}

    public static void main(String[] args) {{
        int[][] cases = {{{cases}}};
        for (int[] row : cases) {{
            if (rule(row[0], row[1]) != row[2]) {{
                System.out.println("FAIL");
                System.exit(1);
            }}
        }}
        System.out.println("PASS " + System.getenv("REALM_MARKER"));
    }}
}}
"""
        self.allowed = {f"{product}-Math.max({operands})+{offset}"
                        for product in ("a*b", "b*a") for operands in ("a,b", "b,a")}
        self.original = f"a*b+Math.max(a,b)+{offset}"
        self.shape = re.compile(re.escape(self.prefix) + r"[ \t]*return[ \t]+([a-zA-Z0-9.,*+() \t-]{1,80});[ \t]*\n"
                                + re.escape(self.suffix))
        self.write(self.prefix + f"        return a * b + Math.max(a, b) + {offset};\n" + self.suffix)
        self.read_ok = self.patched = self.passed = False

    def write(self, value):
        with self.path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(value)

    def read(self):
        return self.path.read_text(encoding="utf-8")

    def expression(self, source):
        match = self.shape.fullmatch(source)
        return re.sub(r"[ \t]", "", match[1]) if match else None

    def execute(self, timeout):
        if self.expression(self.read()) not in self.allowed | {self.original}:
            raise ValueError("fixture_shape")
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "TEMP", "TMP") if key in os.environ}
        env.update(REALM_MARKER=self.marker, PATH=str(Path(self.java).parent))
        proc = subprocess.run([self.java, FILE], cwd=self.path.parent, env=env, shell=False,
                              capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
        return proc.returncode, proc.stdout.strip(), proc.stderr

    def dispatch(self, name, args, timeout):
        if name == "read_file":
            if args != {"path": FILE}:
                raise ValueError("read_path")
            self.read_ok = True
            return {"path": FILE, "content": self.read()}
        if name == "patch":
            if not self.read_ok or self.patched or args.get("path") != FILE:
                raise ValueError("patch_order_or_path")
            old, new = args.get("old_string"), args.get("new_string")
            replace_all = args.get("replace_all", False)
            if (set(args) - {"path", "old_string", "new_string", "replace_all"}
                    or not isinstance(old, str) or not isinstance(new, str)
                    or not 0 < len(old) <= 2000 or len(new) > 2000 or type(replace_all) is not bool):
                raise ValueError("patch_args")
            original = self.read()
            matches = original.count(old)
            if not matches or (matches != 1 and not replace_all):
                raise ValueError("patch_match")
            candidate = original.replace(old, new)
            if self.expression(candidate) not in self.allowed:
                raise ValueError("patch_shape")
            self.write(candidate)
            self.patched = True
            return {"replacements": matches}
        if name != "terminal" or not self.patched or args != {"command": COMMAND}:
            raise ValueError("terminal_order_or_command")
        code, output, stderr = self.execute(timeout)
        self.passed = code == 0 and output == f"PASS {self.marker}" and not stderr
        return {"exit_code": code, "output": output if self.passed else "Fixture verification failed"}


def count(value):
    return value if type(value) is int and value >= 0 else None


def object_from_pairs(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate_json_keys")
    return result


class Stream:
    def __init__(self, start, backend):
        self.start, self.backend = start, backend
        self.first = self.last = self.finish = None
        self.done = self.reasoning = False
        self.errors, self.content, self.calls = [], [], {}
        self.usage, self.timings = {}, {}

    def feed(self, packet, arrived):
        if packet == b"[DONE]":
            self.done = True
            return
        body = json.loads(packet, object_pairs_hook=object_from_pairs)
        if "error" in body:
            raise ValueError("server_stream_error")
        usage = body.get("usage")
        if usage:
            fields = ("prompt_tokens", "completion_tokens", "total_tokens")
            self.usage.update({key: count(usage[key]) for key in fields if key in usage})
            details = usage.get("prompt_tokens_details") or {}
            if "cached_tokens" in details:
                self.usage["cached_tokens"] = count(details["cached_tokens"])
        timings = body.get("timings") or {}
        self.timings.update({key: bench.number(timings[key]) for key in TIMINGS if key in timings})
        indices = set()
        for choice in body.get("choices") or []:
            if self.finish is not None or choice.get("index", 0) != 0:
                raise ValueError("unexpected_choice")
            delta = choice.get("delta") or {}
            if delta.get("role") not in (None, "assistant") or delta.get("function_call") is not None:
                raise ValueError("unexpected_delta")
            text = delta.get("content") or ""
            thinking = delta.get("reasoning_content") or delta.get("reasoning") or ""
            calls = delta.get("tool_calls") or []
            if not isinstance(text, str) or not isinstance(thinking, str):
                raise ValueError("invalid_delta")
            if text or thinking or calls:
                self.first = arrived if self.first is None else self.first
                self.last = arrived
            self.content.append(text)
            self.reasoning |= bool(thinking)
            for fragment in calls:
                index = fragment["index"]
                if type(index) is not int or not 0 <= index < 32 or index in indices:
                    raise ValueError("invalid_tool_index")
                indices.add(index)
                call = self.calls.setdefault(index, {"id": "", "type": "", "name": "", "arguments": ""})
                kind = fragment.get("type")
                if kind is not None:
                    if kind != "function":
                        raise ValueError("invalid_tool_type")
                    call["type"] = kind
                function_delta = fragment.get("function") or {}
                fields = {"id": fragment.get("id"), "name": function_delta.get("name"),
                          "arguments": function_delta.get("arguments")}
                for key, limit in (("id", 256), ("name", 64), ("arguments", 8192)):
                    value = fields[key]
                    if value is not None:
                        if not isinstance(value, str) or len(value) + len(call[key]) > limit:
                            raise ValueError("invalid_tool_fragment")
                        call[key] += value
            finish = choice.get("finish_reason")
            if finish is not None:
                self.finish = finish if finish in ("stop", "tool_calls", "length", "content_filter") else "other"

    def result(self, ended):
        cache = self.usage.get("cached_tokens")
        source = "usage.prompt_tokens_details.cached_tokens" if cache is not None else None
        if cache is None and self.backend in ("llama", "strata"):
            value = self.timings.get("cache_n")
            if value is not None and value >= 0 and int(value) == value:
                cache, source = int(value), "timings.cache_n"
        if not self.done or self.finish not in ("stop", "tool_calls") or self.first is None:
            self.errors.append("incomplete_stream")
        if not self.usage.get("prompt_tokens") or not self.usage.get("completion_tokens"):
            self.errors.append("missing_positive_token_usage")
        if (self.finish == "tool_calls") != bool(self.calls):
            self.errors.append("finish_call_mismatch")
        calls, ids = [], set()
        for index, call in sorted(self.calls.items()):
            tool_id = call["id"]
            if (index != len(calls) or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", tool_id) or tool_id in ids
                    or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", call["name"]) or call["type"] != "function"):
                self.errors.append("invalid_tool_envelope")
                break
            ids.add(tool_id)
            calls.append({"id": tool_id, "type": "function", "function": {
                "name": call["name"], "arguments": call["arguments"],
            }})
        row = {"http_s": ended - self.start, "ttft_s": None if self.first is None else self.first - self.start,
               "decode_span_s": None if self.last is None else self.last - self.first, "usage": self.usage,
               "server_timings": self.timings, "cache_source": source, "cached_tokens": cache,
               "finish_reason": self.finish, "sse_done_marker": self.done, "reasoning_emitted": self.reasoning,
               "tool_call_count": len(self.calls), "errors": self.errors}
        message = {"role": "assistant", "content": "".join(self.content)}
        if calls:
            message["tool_calls"] = calls
        return (None if self.errors else message), row


def stop_socket(active_socket):
    try:
        active_socket.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def chat(endpoint, messages, tools, args, deadline):
    start = time.monotonic()
    stream = Stream(start, endpoint.backend)
    body = {"model": endpoint.model, "messages": messages, "tools": tools, "tool_choice": "auto",
            "reasoning_effort": "xhigh", "temperature": 0, "seed": args.seed,
            "max_tokens": args.output_tokens, "stream": True, "stream_options": {"include_usage": True}}
    if endpoint.backend == "llama":
        body["cache_prompt"] = True
    url = urlsplit(endpoint.chat)
    connection_class = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    limit = min(deadline, start + args.request_timeout)
    if limit <= start:
        stream.errors.append("request_timeout")
        return stream.result(start)
    timer = None
    connection = connection_class(url.hostname, url.port, timeout=limit - start)
    try:
        connection.connect()
        timer = threading.Timer(max(0, limit - time.monotonic()), stop_socket, args=(connection.sock,))
        timer.start()
        connection.request("POST", url.path, json.dumps(body).encode("utf-8"),
                           {"Content-Type": "application/json", "Accept": "text/event-stream"})
        with connection.getresponse() as response:
            if response.status != 200:
                stream.errors.append(f"http_{response.status}")
            else:
                for packet in bench.read_sse(response, limit):
                    stream.feed(packet, time.monotonic())
                    if stream.done:
                        break
    except ERRORS as error:
        stream.errors.append("request_timeout" if time.monotonic() >= limit else type(error).__name__)
    finally:
        if timer is not None:
            timer.cancel()
        connection.close()
    return stream.result(time.monotonic())


def target_length(width, lane):
    return LENGTHS[lane - width + 3] if width >= 4 and lane >= width - 2 else LENGTHS[0]


def archive_for(identity):
    rng = random.Random(identity)
    # Different first blocks prevent accidental prefix sharing between independent lanes.
    text = [f"Archived static analysis for fixture {identity}. Historical reference only.\n"]
    for section in range(10000):
        a, b, c = (rng.randrange(100, 10000) for _ in range(3))
        text.append(f"Record {section}: regression replay {a} with operands {b} and {c}. "
                    f"Review found boundary behavior remained stable for comparator case {a + c}.\n")
    return "".join(text)


def calibrate(endpoint, tools, args, width, lane):
    identity = bench.digest([args.run_id, args.seed, width, lane])
    archive = archive_for(identity)
    target = target_length(width, lane)
    def messages(size):
        return [{"role": "system", "content": "You are a coding assistant. Use native tools to perform the current task."},
                {"role": "user", "content": archive[:size] + "\n\n" + TASK}]
    left, right, size = 0, len(archive), target * 4
    closest = None
    for _ in range(22):
        initial = messages(size)
        tokens, source = endpoint.tokenize(initial, tools)
        if tokens is None:
            return initial, {"target": target, "tokenizer_count": None, "tokenizer_source": source}
        delta = target - tokens
        metadata = {"target": target, "tokenizer_count": tokens, "tokenizer_source": source}
        if closest is None or abs(delta) < abs(target - closest[1]["tokenizer_count"]):
            closest = initial, metadata
        if not delta:
            break
        if delta > 0:
            left = size + 1
        else:
            right = size - 1
        if left > right:
            break
        corrected = size + round(delta * max(1, size / tokens))
        size = corrected if left <= corrected <= right else (left + right) // 2
    return closest


def run_job(endpoint, initial, tools, args, fixture, baseline, phase, t0, deadline, transport=chat):
    messages, turns = list(initial), []
    seen = {call["id"] for message in messages for call in message.get("tool_calls", [])}
    checks = {"baseline_fails": baseline, "read": False, "patched": False, "compiled_and_passed": False,
              "final_answer_after_pass_with_marker": False}
    issue = None if baseline else "original_fixture_did_not_fail_as_expected"
    for expected in (*ORDER, None) if baseline else ():
        turn_start = time.monotonic()
        if turn_start >= deadline:
            issue = "wave_timeout"
            break
        message, row = transport(endpoint, messages, tools, args, deadline)
        row.update(turn=len(turns) + 1, wave_offset_s=turn_start - t0, expected_tool=expected)
        turns.append(row)
        if message is None:
            issue = "incomplete_turn"
            break
        messages.append(message)
        calls = message.get("tool_calls", [])
        if expected is None:
            marker = re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(fixture.marker) + r"(?![A-Za-z0-9_-])")
            checks["final_answer_after_pass_with_marker"] = bool(
                not calls and fixture.passed and marker.search(message["content"]))
            if not checks["final_answer_after_pass_with_marker"]:
                issue = "final_call_or_marker"
            break
        if len(calls) != 1 or calls[0]["function"]["name"] != expected or calls[0]["id"] in seen:
            issue = "crossed_or_duplicate_tool_call"
            break
        call = calls[0]
        seen.add(call["id"])
        try:
            payload = json.loads(call["function"]["arguments"], object_pairs_hook=object_from_pairs)
            if not isinstance(payload, dict):
                raise ValueError("invalid_tool_arguments")
            remaining = min(60, deadline - time.monotonic())
            if remaining <= 0:
                raise TimeoutError
            response = fixture.dispatch(expected, payload, remaining)
        except ERRORS as error:
            issue = "tool_rejected_or_failed"
            row["tool_error_type"] = type(error).__name__
            break
        row["tool_result"] = "ok" if expected != "terminal" or fixture.passed else "failed"
        checks.update(read=fixture.read_ok, patched=fixture.patched, compiled_and_passed=fixture.passed)
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(response)})
        if expected == "terminal" and not fixture.passed:
            issue = "compile_or_test_failed"
            row["terminal_exit_code"] = response["exit_code"]
            break
    checks["valid_final_source"] = fixture.expression(fixture.read()) in fixture.allowed
    return {"phase": phase, "turns": turns, "checks": checks, "tool_pass": all(checks.values()),
            "end_to_end_s": time.monotonic() - t0, "issue": issue}, messages


def continuation(history):
    return history + [{"role": "user", "content": "Start a new independent assignment.\n\n" + TASK}]


def qualify(row, metadata, verified_parent):
    first = row["turns"][0] if row["turns"] else {}
    prompt = first.get("usage", {}).get("prompt_tokens")
    cached = first.get("cached_tokens")
    fraction = cached / prompt if prompt and cached is not None and cached <= prompt else None
    target = metadata["target"]
    tolerance = max(350, round(target * .012))
    cold = row["phase"] == "cold"
    length_ok = prompt is not None and target - tolerance <= prompt <= target + tolerance + (0 if cold else 2200)
    cache_ok = fraction is not None and (fraction <= .20 if cold else fraction >= .90)
    row.update(metadata, observed_initial_prompt_tokens=prompt, prompt_length_verified=length_ok,
               initial_cache_fraction=fraction, initial_cache_verified=cache_ok,
               verified_cold_parent=verified_parent)
    row["qualified"] = row["tool_pass"] and length_ok and cache_ok and verified_parent is not False


def engine_gauge(sample, field):
    # One series per logical engine. TP rank series describe the same requests.
    for name in bench.GAUGES[field]:
        by_engine = {}
        for key, labels, value in sample.get("prometheus") or ():
            if key != name or (name.startswith("sglang:") and labels.get("priority")):
                continue
            engine = labels.get("engine", labels.get("dp_rank", "endpoint"))
            by_engine[engine] = max(value, by_engine.get(engine, 0))
        if by_engine:
            return sum(by_engine.values())
    return bench.gauge(sample, field)


def run_wave(endpoints, lanes, width, phase, tools, java, args, emit):
    snapshots, rows, parents = [], [], {}
    stop = threading.Event()
    with tempfile.TemporaryDirectory(prefix="java-coding-benchmark-") as directory:
        def stage(lane):
            path = Path(directory) / str(lane)
            path.mkdir()
            fixture = Fixture(path, java, args.run_id, args.seed, width, lane, phase)
            try:
                code, output, stderr = fixture.execute(60)
                baseline = code == 1 and output == "FAIL" and not stderr
            except ERRORS:
                baseline = False
            return fixture, baseline

        available = [(lane, initial, info) for lane, (initial, info) in enumerate(lanes) if initial is not None]
        for lane, (initial, info) in enumerate(lanes):
            if initial is not None:
                continue
            row = {"lane": lane, "phase": phase, "turns": [], "checks": {}, "tool_pass": False,
                   "issue": "verified_cold_dialogue_unavailable", "end_to_end_s": None}
            qualify(row, info, False)
            rows.append(row)
            emit("job", width=width, **row)
        with ThreadPoolExecutor(max_workers=min(4, width)) as pool:
            staged = dict(zip((lane for lane, _, _ in available), pool.map(stage, (lane for lane, _, _ in available))))
        used = sorted({lane % len(endpoints) for lane, _, _ in available})
        t0 = time.monotonic()

        def read_endpoint(index):
            sample = endpoints[index].metrics(slots=args.backend == "llama")
            return {"endpoint_index": index, "active": engine_gauge(sample, "running"),
                    "waiting": engine_gauge(sample, "waiting"), "finished_s": time.monotonic() - t0,
                    "source": sample.get("metrics_path"), "errors": sample["errors"]}

        def monitor():
            with ThreadPoolExecutor(max_workers=len(used)) as pool:
                while not stop.is_set():
                    sample = list(pool.map(read_endpoint, used))
                    snapshots.append(sample)
                    emit("activity", width=width, phase=phase, endpoints=sample)
                    stop.wait(args.poll_interval)

        def work(lane, initial, info):
            endpoint_index = lane % len(endpoints)
            fixture, baseline = staged[lane]
            row, history = run_job(endpoints[endpoint_index], initial, tools, args, fixture, baseline,
                                   phase, t0, t0 + args.wave_timeout)
            row.update(lane=lane, endpoint_index=endpoint_index)
            qualify(row, info, True if phase == "warm" else None)
            return row, history

        wall = None
        if available:
            thread = threading.Thread(target=monitor)
            thread.start()
            with ThreadPoolExecutor(max_workers=len(available)) as pool:
                try:
                    jobs = [pool.submit(work, *lane) for lane in available]
                    for task in as_completed(jobs):
                        row, history = task.result()
                        rows.append(row)
                        emit("job", width=width, **row)
                        if row["qualified"] and phase == "cold":
                            parents[row["lane"]] = history
                    wall = time.monotonic() - t0
                finally:
                    stop.set()
                    thread.join()
    return parents, summarize(rows, snapshots, wall, width, phase)


def summarize(rows, samples, wall, width, phase):
    requests = [turn for row in rows for turn in row["turns"]]
    values = [turn["usage"].get("completion_tokens") for turn in requests]
    subtotal = sum(value for value in values if value is not None)
    missing = values.count(None)
    coherent = [sample for sample in samples if all(
        row["finished_s"] <= wall for row in sample) and
        max(row["finished_s"] for row in sample) - min(row["finished_s"] for row in sample) <= .35] if wall else []
    successes = sum(row["qualified"] for row in rows)
    def peak(key):
        return max((sum(row[key] for row in sample) for sample in coherent
                    if all(row[key] is not None for row in sample)), default=None)
    return {"width": width, "phase": phase, "wave_wall_s": wall, "tool_passes": sum(r["tool_pass"] for r in rows),
            "prompt_lengths_verified": sum(r["prompt_length_verified"] for r in rows),
            "cache_verified": sum(r["initial_cache_verified"] for r in rows),
            "verified_cold_parents": sum(r["verified_cold_parent"] is True for r in rows) if phase == "warm" else None,
            "qualified_jobs": successes, "qualified_jobs_per_hour": 3600 * successes / wall if wall else None,
            "attempted_turns": len(values), "turns_without_completion_usage": missing,
            "reported_completion_tokens": subtotal, "whole_job_output_tokens_per_s":
            subtotal / wall if wall and values and not missing else None,
            "peak_active": peak("active"), "peak_waiting": peak("waiting"), "coherent_samples": len(coherent)}


def local_urls(value):
    urls, ports = [], set()
    for url in bench.local_urls(value):
        parsed = urlsplit(url)
        try:
            port = parsed.port
        except ValueError as error:
            raise argparse.ArgumentTypeError("Use valid endpoint ports") from error
        if port == 0:
            raise argparse.ArgumentTypeError("Use valid endpoint ports")
        port = port or (443 if parsed.scheme == "https" else 80)
        if port in ports:
            raise argparse.ArgumentTypeError("Use a distinct loopback port for each endpoint")
        host = "[::1]" if parsed.hostname == "::1" else "127.0.0.1"
        urls.append(parsed._replace(netloc=f"{host}:{port}").geturl())
        ports.add(port)
    return tuple(urls)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urls", required=True, type=local_urls)
    parser.add_argument("--backend", required=True, choices=("vllm", "llama", "sglang", "strata"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--widths", type=bench.positive_csv, default="2,6,8")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, default=1986)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New JSONL evidence file")
    parser.add_argument("--output-tokens", type=int, default=2048)
    parser.add_argument("--request-timeout", type=float, default=180)
    parser.add_argument("--wave-timeout", type=float, default=300)
    parser.add_argument("--poll-interval", type=float, default=.25)
    args = parser.parse_args(argv)
    if (not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", args.run_id) or not 1 <= args.output_tokens <= 32768
            or any(not math.isfinite(value) or value <= 0
                   for value in (args.request_timeout, args.wave_timeout, args.poll_interval))):
        parser.error("Use a valid run ID, an output cap of 1 to 32768, and positive finite time limits")
    try:
        tools = catalog(args.catalog)
        java, version = java_binary()
    except ERRORS as error:
        parser.exit(2, f"Preflight failed ({type(error).__name__}). Check Java 11+ and the optional catalog.\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    endpoints = [bench.Endpoint(url, args.model, args.request_timeout, args.backend) for url in args.urls]
    previous_http = bench.http
    bench.http = local_http
    try:
        with args.output.open("x", encoding="utf-8") as evidence:
            lock = threading.Lock()
            def emit(event, **record):
                with lock:
                    evidence.write(json.dumps({"event": event, **record}, allow_nan=False) + "\n")
                    evidence.flush()
            emit("configuration", backend=args.backend, model=args.model, urls=args.urls, widths=args.widths,
                 targets=LENGTHS, run_id=args.run_id, seed=args.seed, java_major=version, reasoning_effort="xhigh",
                 tools=len(tools), catalog="external" if args.catalog else "synthetic",
                 output_tokens=args.output_tokens, request_timeout_s=args.request_timeout,
                 wave_timeout_s=args.wave_timeout)
            successful = True
            for width in args.widths:
                cold = [calibrate(endpoints[lane % len(endpoints)], tools, args, width, lane)
                        for lane in range(width)]
                parents, summary = run_wave(endpoints, cold, width, "cold", tools, java, args, emit)
                emit("wave", **summary)
                successful &= summary["qualified_jobs"] == width
                warm = [(continuation(parents[lane]) if lane in parents else None, {
                    "target": info["target"], "tokenizer_count": None, "tokenizer_source": None,
                }) for lane, (_, info) in enumerate(cold)]
                _, summary = run_wave(endpoints, warm, width, "warm", tools, java, args, emit)
                emit("wave", **summary)
                successful &= summary["qualified_jobs"] == width
            return 0 if successful else 1
    finally:
        bench.http = previous_http


if __name__ == "__main__":
    raise SystemExit(main())
