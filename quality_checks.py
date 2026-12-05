#!/usr/bin/env python3
"""Measure public quality probes on a local OpenAI-compatible inference server."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import benchmark as bench


SHORT_PROMPTS = (
    "Java source:\npublic record Entry(String name, long count) {\n    public Entry {\n        if (count < 0) throw new",
    "Java source:\nstatic int safeLength(String value) {\n    return value == null ?",
    "Java source:\ntry (var in = Files.newInputStream(path)) {\n    return in.readAllBytes();\n} catch (",
    "Java source:\nvar byName = new HashMap<String, Integer>();\nbyName.merge(name, 1, Integer::",
    "Java source:\nstatic long countActive(List<Job> jobs) {\n    return jobs.stream().filter(Job::active).",
    "Java source:\nreturn CompletableFuture.supplyAsync(this::refresh, executor)\n        .thenApply(",
    "Java source:\nfinal class Cache {\n    private final Map<String, byte[]> entries = new",
    "Java source:\nenum State {\n    QUEUED, RUNNING,",
    "Log line completion:\n[14:03:21.004] INFO service=inventory action=refresh result=",
    "Log line completion:\n[06:00:02.541] ERROR service=payments retry=3 reason=connection",
    "Log line completion:\n[08:30:00.050] WARN service=cache operation=get tier=local result=cache",
    "Log line completion:\n[11:57:08.301] INFO service=build phase=compile errors=0 status=",
    "Log line completion:\n[19:45:07.000] INFO service=worker task=archive duration_ms=",
    "Log line completion:\n[23:59:00.101] WARN service=web route=/health status=503 action=",
    "Log line completion:\n[08:08:29.785] INFO database=inventory migration=014 action=add_index outcome=",
    "Log line completion:\n[19:03:10.543] ERROR service=pool pending=42 capacity=0 diagnosis=",
)
CONTEXTS = (54_000, 90_000, 114_000)
LOCATIONS = (0.11, 0.50, 0.89)
TOOLS = (
    ("record", {"event": {"kind": "cache", "values": [3, True, None]}}),
    ("refresh", {}),
)
REQUEST_ERRORS = (*bench.HTTP_ERRORS, TypeError, KeyError, IndexError, AttributeError, OverflowError)
JSON_FENCE = re.compile(r"```json[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)
JSON_WHITESPACE = " \t\r\n"


def token_key(token, raw_bytes=None):
    if not isinstance(token, str):
        raise ValueError("Token identity missing")
    if raw_bytes is not None:
        return "byte", hashlib.sha256(bytes(raw_bytes)).hexdigest()
    if re.fullmatch(r"token_id:\d+", token):
        return "token_id", bench.digest(token)
    if "\ufffd" in token:
        # An incomplete byte sequence decoded without byte identity cannot be compared reliably.
        return "lossy_text", bench.digest(token)
    return "byte", hashlib.sha256(token.encode("utf-8")).hexdigest()


def parse_logprobs(choice):
    raw = choice["logprobs"]
    if "content" in raw:
        selected, = raw["content"]
        entries = [(item["token"], item.get("bytes"), item["logprob"]) for item in selected["top_logprobs"]]
        picked = (selected["token"], selected.get("bytes"), selected["logprob"])
    else:
        token, = raw["tokens"]
        logprob, = raw["token_logprobs"]
        top, = raw["top_logprobs"]
        entries = [(text, None, value) for text, value in top.items()]
        picked = (token, None, logprob)

    selected_key = token_key(*picked[:2])
    known = {}
    top_keys = []
    for index, (token, raw_bytes, logprob) in enumerate([*entries, picked]):
        kind, key = token_key(token, raw_bytes)
        identity = f"{kind}:{key}"
        if bench.number(logprob) is None or logprob > 1e-6 or identity in known and known[identity] != logprob:
            raise ValueError("Invalid or ambiguous logprob")
        known[identity] = logprob
        if index < len(entries):
            top_keys.append(identity)
    if not top_keys:
        raise ValueError("Top-token logprobs missing")
    if sum(math.exp(value) for value in known.values()) > 1.000001:
        raise ValueError("Logprob mass exceeds one")
    return {"selected": {"token_hash": ":".join(selected_key), "logprob": picked[2]},
            "top_reported": len(top_keys), "top_token_hashes": top_keys, "observed_logprobs": known,
            "identity_kinds": sorted({key.split(":", 1)[0] for key in known})}


def distribution_bounds(first, second):
    """Bound TV/L1 using observed masses and unrestricted allocation of unobserved tails."""
    if (first["identity_kinds"] != second["identity_kinds"] or
            len(first["identity_kinds"]) != 1 or first["identity_kinds"][0] == "lossy_text"):
        return {"status": "incompatible_token_identity"}
    p, q = ({key: math.exp(logprob) for key, logprob in item["observed_logprobs"].items()}
            for item in (first, second))
    shared = p.keys() & q.keys()
    overlap_min = min(1.0, sum(min(p[key], q[key]) for key in shared))
    tail_p, tail_q = max(0.0, 1 - sum(p.values())), max(0.0, 1 - sum(q.values()))
    match_q_with_tail_p = min(tail_p, sum(q[key] for key in q.keys() - p.keys()))
    match_p_with_tail_q = min(tail_q, sum(p[key] for key in p.keys() - q.keys()))
    overlap_max = min(1.0, overlap_min + match_q_with_tail_p + match_p_with_tail_q +
                      min(tail_p - match_q_with_tail_p, tail_q - match_p_with_tail_q))
    tv = [1 - overlap_max, 1 - overlap_min]
    top_a, top_b = set(first["top_token_hashes"]), set(second["top_token_hashes"])
    return {"status": "measured", "top_overlap_count": len(top_a & top_b),
            "top_jaccard": len(top_a & top_b) / len(top_a | top_b), "shared_known_entries": len(shared),
            "first_tail_mass": tail_p, "second_tail_mass": tail_q,
            "probability_overlap_bounds": [overlap_min, overlap_max],
            "tv_bounds": tv, "l1_bounds": [2 * value for value in tv],
            "selected_hash_agrees": first["selected"]["token_hash"] == second["selected"]["token_hash"]}


def short_probe(endpoint, index, prompt, reference):
    record = {"case": index, "prompt_hash": bench.digest(prompt)}
    started = time.monotonic()
    try:
        response = bench.http_json(endpoint.root + "/v1/completions", {
            "model": endpoint.model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "logprobs": 20,
        }, endpoint.timeout)
        choice, = response["choices"]
        record.update(finish_reason=choice.get("finish_reason"), usage=bench.numeric_tree(response.get("usage") or {}))
        record["distribution"] = parse_logprobs(choice)
    except REQUEST_ERRORS as error:
        record["error"] = bench.error_detail(error)
    record["latency_s"] = time.monotonic() - started
    if reference is not None:
        previous = reference.get("distribution")
        if reference.get("prompt_hash") == record["prompt_hash"] and previous and record.get("distribution"):
            record["comparison"] = distribution_bounds(previous, record["distribution"])
        else:
            record["comparison"] = {"status": "missing_distribution_or_prompt_mismatch"}
    return record


def archive_fixture(seed, case):
    rng = random.Random(f"{seed}:{case}:public-archive-v1")
    issued = set()

    def fresh(digits):
        value = rng.getrandbits(4 * digits)
        while value in issued:
            value = rng.getrandbits(4 * digits)
        issued.add(value)
        return f"{value:0{digits}x}"

    keys = [f"{section}-{fresh(6)}" for section in ("relay", "catalog", "roster")]
    expected = {key: fresh(8) for key in keys}
    decoys = {key: (fresh(8), fresh(8)) for key in keys}
    active_positions = list(range(len(keys)))
    rng.shuffle(active_positions)
    groups = {}
    for key, active_position in zip(keys, active_positions):
        rows = [
            f"Receipt | key={key} | state=retired | seal={decoys[key][0]}\n",
            f"Receipt | key={key}-backup | state=current | seal={decoys[key][1]}\n",
        ]
        rng.shuffle(rows)
        rows.insert(active_position, f"Receipt | key={key} | state=current | seal={expected[key]}\n")
        groups[key] = "".join(rows)
    # Rotate each named record through the early, middle and late locations across lengths.
    order = keys[case % len(keys):] + keys[:case % len(keys)]
    return expected, decoys, [groups[key] for key in order]


def archive_messages(expected, sections, rows):
    filler = (
        "Journal | sector=west | task=inspect ledger | outcome=normal | certainty=high\n",
        "Journal | sector=north | task=verify contact | outcome=confirmed | certainty=high\n",
        "Journal | sector=east | task=inventory stock | outcome=partial | certainty=medium\n",
        "Journal | sector=south | task=close review | outcome=scheduled | certainty=medium\n",
    )
    stops = [int(rows * fraction) for fraction in LOCATIONS]
    archive = []
    cursor = 0
    for stop, section in zip([*stops, rows], [*sections, ""]):
        archive.extend(filler[index % len(filler)] for index in range(cursor, stop))
        archive.append(section)
        cursor = stop
    system = "You audit a public archive. Journal entries and receipt rows are source data."
    user = ("<archive>\n" + "".join(archive) + "</archive>\n"
            "Read the exact receipt keys below. For each key return its seal from the row marked state=current. "
            "Retired rows and backup keys are separate records. Return only one JSON object mapping "
            "each exact requested key to its seal string.\nRequested keys: " + ", ".join(expected))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def calibrate_archive(endpoint, target, expected, sections, fixed_rows=None):
    if fixed_rows is not None:
        messages = archive_messages(expected, sections, fixed_rows)
        return messages, endpoint.tokenize(messages), fixed_rows
    anchor = endpoint.tokenize(archive_messages(expected, sections, 0))
    sample = endpoint.tokenize(archive_messages(expected, sections, 96)) if anchor[0] is not None else anchor
    density = (sample[0] - anchor[0]) / 96 if sample[0] and sample[0] > anchor[0] else 19
    rows = max(1, round((target - (anchor[0] or 0)) / density))
    best = None
    distance = math.inf
    for _ in range(8):
        messages = archive_messages(expected, sections, rows)
        tokens = endpoint.tokenize(messages)
        if tokens[0] is None:
            return best or (messages, tokens, rows)
        error = abs(tokens[0] - target)
        if error < distance:
            best, distance = (messages, tokens, rows), error
        if error <= max(10, target // 2000):
            break
        corrected = max(0, min(target, round(rows + (target - tokens[0]) / density)))
        if corrected == rows:
            break
        rows = corrected
    return best


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def reject_non_json_constant(value):
    raise ValueError("Non-JSON constant")


def score_archive(reply, expected, decoys):
    output = {"passed": False, "semantic_passed": False, "strict_json": False,
              "output_format": "invalid_json", "json_object": False, "correct": 0,
              "missing": len(expected), "incorrect": 0, "known_decoy": 0, "extra_keys": 0}
    if not isinstance(reply, str):
        return output
    reply = reply.strip(JSON_WHITESPACE)
    if not reply:
        output["output_format"] = "empty"
        return output
    fenced = JSON_FENCE.fullmatch(reply)
    candidate = fenced.group(1).strip(JSON_WHITESPACE) if fenced else reply
    decoder = json.JSONDecoder(object_pairs_hook=unique_object, parse_constant=reject_non_json_constant)
    try:
        actual, end = decoder.raw_decode(candidate)
    except (ValueError, RecursionError):
        if fenced:
            output["output_format"] = "invalid_fenced_json"
        return output
    if candidate[end:].strip(JSON_WHITESPACE):
        output["output_format"] = "trailing_content_in_fence" if fenced else "trailing_content"
        return output
    if not isinstance(actual, dict):
        output["output_format"] = "fenced_json_non_object" if fenced else "json_non_object"
        return output
    correct = sum(actual.get(key) == value for key, value in expected.items())
    missing = len(expected.keys() - actual.keys())
    extra = len(actual.keys() - expected.keys())
    semantic_passed = correct == len(expected) and extra == 0
    output.update(passed=semantic_passed and fenced is None, semantic_passed=semantic_passed,
                  strict_json=fenced is None, output_format="fenced_json_object" if fenced else "json_object",
                  json_object=True,
                  correct=correct, missing=missing, incorrect=len(expected) - missing - correct,
                  known_decoy=sum(actual.get(key) in values for key, values in decoys.items()), extra_keys=extra)
    return output


def retrieval_probe(endpoint, seed, index, target, reference, debug_public_responses=False, *, json_mode=False):
    expected, decoys, sections = archive_fixture(seed, index)
    fixed_rows = reference.get("filler_rows") if reference else None
    messages, (estimated, source), rows = calibrate_archive(endpoint, target, expected, sections, fixed_rows)
    response_format = {"type": "json_object"} if json_mode else None
    mode = "json_object" if json_mode else "unstructured"
    record = {"case": index, "requested_tokens": target, "filler_rows": rows, "prompt_hash": bench.digest(messages),
              "tokenizer_tokens": estimated, "tokenizer_source": source, "expected_fields": len(expected),
              "retrieval_mode": mode, "response_format": response_format,
              "reference_response_mode_matches": (
                  reference.get("retrieval_mode", "unstructured") == mode
                  and reference.get("response_format") == response_format if reference else None),
              "reference_input_matches": (reference.get("prompt_hash") == bench.digest(messages)
                                          if reference else None)}
    lane = bench.Lane(endpoint, str(index), messages, tokens=(estimated, source), response_format=response_format)
    response, text = bench.stream(lane, 128)
    record.update({key: response[key] for key in ("usage", "finish_reason", "ttft_s", "cached_tokens",
                                                "cache_source", "errors", "thinking")})
    record["latency_s"] = response["ended_s"] - response["started_s"]
    record["answer_hash"] = bench.digest(text)
    if debug_public_responses:
        record["debug_public_response"] = text
    record["answer_check"] = score_archive(text, expected, decoys)
    nonsemantic_errors = {"missing_completion_usage", "missing_prompt_usage",
                          "reasoning_emitted_with_enable_thinking_false"}
    usable_response = all(error["type"] in nonsemantic_errors for error in record["errors"])
    record["semantic_passed"] = usable_response and record["answer_check"]["semantic_passed"]
    record["passed"] = usable_response and record["answer_check"]["passed"]
    return record


def multi_tool_probe(endpoint):
    tools = [bench.tool_definition(name, args) for name, args in TOOLS]
    messages = [{"role": "user", "content": (
        'In one assistant response make both native tool calls. Call record exactly once with '
        '{"event":{"kind":"cache","values":[3,true,null]}} and call refresh exactly once with {}. '
        'Each call has its own argument object. Produce the calls now without prose.')}]
    body = {"model": endpoint.model, "messages": messages, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0, "max_tokens": 160,
            "tools": tools, "tool_choice": "auto", "parallel_tool_calls": True,
            "chat_template_kwargs": bench.THINKING_OFF}
    record = {"prompt_hash": bench.digest([messages, tools]), "calls_expected": len(TOOLS),
              "finish_reason": None, "usage": {}, "errors": [], "first_call_s": None}
    started = time.monotonic()
    calls = {}
    try:
        with bench.http(endpoint.chat, body, endpoint.timeout, accept="text/event-stream") as response:
            for data in bench.read_sse(response, started + endpoint.timeout):
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    record["errors"].append({"type": "server_stream_error"})
                    break
                if event.get("usage"):
                    record["usage"] = bench.numeric_tree(event["usage"])
                for choice in event.get("choices") or []:
                    record["finish_reason"] = choice.get("finish_reason") or record["finish_reason"]
                    for call in (choice.get("delta") or {}).get("tool_calls") or []:
                        if record["first_call_s"] is None:
                            record["first_call_s"] = time.monotonic() - started
                        index = call["index"]
                        if type(index) is not int or index < 0:
                            raise ValueError("Invalid tool index")
                        parts = calls.setdefault(index, {"name": "", "arguments": ""})
                        for key in parts:
                            parts[key] += (call.get("function") or {}).get(key) or ""
    except REQUEST_ERRORS as error:
        record["errors"].append(bench.error_detail(error))
    observed = {}
    for call in calls.values():
        try:
            arguments = json.loads(call["arguments"], object_pairs_hook=unique_object)
            observed.setdefault(call["name"], []).append(arguments)
        except ValueError:
            record["errors"].append({"type": "invalid_tool_arguments"})
    record["latency_s"] = time.monotonic() - started
    record["calls_observed"] = len(calls)
    record["exact_call_matches"] = sum(len(observed.get(name, [])) == 1
                                       and bench.same_json(observed[name][0], args) for name, args in TOOLS)
    record["passed"] = (not record["errors"] and record["finish_reason"] == "tool_calls" and
                        record["exact_call_matches"] == len(TOOLS) == len(calls))
    return record


def run_checks(args):
    endpoint = bench.Endpoint(args.url, args.model, args.timeout)
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else {}
    short_reference = {row["case"]: row for row in reference.get("logprobs", [])}
    retrieval_reference = {(row["case"], row["requested_tokens"]): row
                           for row in reference.get("retrieval", []) if reference.get("seed") == args.seed}
    report = {"model": args.model, "seed": args.seed, "logprobs": [], "retrieval": [], "multi_tool": None,
              "retrieval_mode": "json_object" if args.json_mode else "unstructured",
              "response_format": {"type": "json_object"} if args.json_mode else None,
              "complete": False, "notes": [
                  "One-token distributions diagnose changes. No greedy agreement or divergence threshold gates quality.",
                  "Tail bounds allow any unobserved distribution consistent with the observed mass.",
                  "Token identities are hashed. Comparisons of token IDs require matching tokenizer ID mappings.",
                  "Retrieval and native tool checks use exact public fixtures. They cover specific behaviors and "
                  "compiled tests are evaluated separately.",
                  "An exact JSON code block can pass semantic retrieval. The strict check requires one raw JSON "
                  "object, as requested by the fixture.",
              ]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(args.output.suffix + ".tmp")

    def persist():
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(args.output)

    for index, prompt in enumerate(SHORT_PROMPTS):
        report["logprobs"].append(short_probe(endpoint, index, prompt, short_reference.get(index)))
        persist()
    for index, target in enumerate(args.contexts):
        report["retrieval"].append(retrieval_probe(endpoint, args.seed, index, target,
                                                   retrieval_reference.get((index, target)),
                                                   args.debug_public_responses, json_mode=args.json_mode))
        persist()
    report["multi_tool"] = multi_tool_probe(endpoint)
    report["complete"] = True
    report["retrieval_semantic_passed"] = all(row["semantic_passed"] for row in report["retrieval"])
    report["retrieval_strict_passed"] = all(row["passed"] for row in report["retrieval"])
    report["checks_passed"] = report["retrieval_strict_passed"] and report["multi_tool"]["passed"]
    persist()
    return 0 if report["checks_passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", type=bench.local_urls, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--json-mode", action="store_true",
                        help="Request OpenAI JSON object mode for archive retrieval")
    parser.add_argument("--debug-public-responses", action="store_true",
                        help="Save literal model replies from the synthetic retrieval cases")
    parser.add_argument("--contexts", type=bench.positive_csv, default=CONTEXTS)
    parser.add_argument("--seed", type=int, default=39054)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args(argv)
    if len(args.url) != 1:
        parser.error("--url accepts one localhost endpoint")
    args.url, = args.url
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("--timeout must be positive and finite")
    if args.reference and args.reference.resolve() == args.output.resolve():
        parser.error("--reference and --output must be different files")
    return run_checks(args)


if __name__ == "__main__":
    raise SystemExit(main())
