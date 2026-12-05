#!/usr/bin/env python3
"""Measure sustained warm conversations against up to two local inference endpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
from pathlib import Path
import re
import statistics
import uuid

import benchmark as bench


CACHE_THRESHOLD = 0.90
CONTEXT_MARGIN = 16
WARM_INTRO = (
    "\nThe incident tool returned the following new evidence. Expand the technical "
    "review with concrete measurements, regression tests, and recovery steps.\n"
)
WARM_LINE = "INFO stage=reload region=green shard=12 cache-hit=false elapsed-ms=58 retries=2\n"
WARM_TOKEN_SOURCE = "server usage; warm prompt not locally retokenized"
USAGE_ERRORS = {"missing_prompt_usage", "missing_completion_usage"}


def token_number(value):
    value = bench.number(value)
    return value if value is not None and value >= 0 and value == int(value) else None


def usage(record, key):
    return token_number(record["usage"].get(key))


def warm_text(marker, padding):
    return f"Incident follow-up {marker}\n" + WARM_INTRO + padding


def calibrate_growth(endpoint, target):
    """Calibrate each endpoint using a short chat before sending full histories."""
    user = {"role": "user", "content": "Review the incident."}
    assistant = {"role": "assistant", "content": "The incident is under review."}
    empty = {"role": "user", "content": ""}
    base_count, _ = endpoint.tokenize([user])
    answer_count, _ = endpoint.tokenize([user, assistant])
    empty_count, _ = endpoint.tokenize([user, assistant, empty])
    calibration = {
        "requested_content_tokens": target, "estimated_content_tokens": None,
        "estimated_role_overhead_tokens": None, "context_margin_tokens": CONTEXT_MARGIN,
        "source": None,
    }
    if None in (base_count, answer_count, empty_count):
        return None, calibration

    calibration["estimated_role_overhead_tokens"] = max(0, empty_count - answer_count)
    fragment = WARM_LINE * (target * 8 // len(WARM_LINE) + 2)
    low, high, size = 0, len(fragment), min(len(fragment), target * 4)
    best = None
    for _ in range(18):
        follow_up = {"role": "user", "content": warm_text("0000000000000000", fragment[:size])}
        measured, source = endpoint.tokenize([user, assistant, follow_up])
        if measured is None:
            break
        actual = measured - empty_count
        if actual <= 0:
            break
        distance = abs(target - actual)
        if best is None or distance < best[0]:
            best = (distance, size, actual, source)
        if distance <= 2:
            break
        if actual < target:
            low = size + 1
        else:
            high = size - 1
        if low > high:
            break
        size = (low + high) // 2
    if best is None:
        return None, calibration
    _, size, actual, source = best
    calibration.update(estimated_content_tokens=actual, source=source)
    return fragment[:size], calibration


def boundary(endpoints, slots, samples, width, phase):
    """Persist the idle samples used to attribute delayed counters to this width."""
    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        def capture(urls):
            selected = [ep for ep in endpoints if ep.url in urls]
            return dict(zip((ep.url for ep in selected), pool.map(lambda ep: ep.metrics(slots), selected)))

        initial = capture({ep.url for ep in endpoints})
        pending = {
            ep.url for ep in endpoints if ep.backend == "vllm"
            or (ep.backend == "auto" and not ep.is_strata
                and (ep.spec_seen or bench.reports_spec_or_vllm(initial[ep.url])))
        }
        latest, statuses, polls = bench.settle_spec(initial, capture, pending)
    for label, batch in [("initial", initial), *(("poll", poll) for poll in polls), ("final", latest)]:
        row = {"kind": "warm_boundary", "width": width, "phase": phase, "sample": label, "endpoints": batch}
        if label == "final":
            row["spec_status"] = statuses
        samples.write(json.dumps(row) + "\n")
    samples.flush()
    return latest, statuses


def request_stats(records, field, names, source):
    final = [
        record for record in records
        if record["finish_reason"] is not None
        and not any(error["type"] not in USAGE_ERRORS for error in record["errors"])
    ]
    totals, coverage = {}, {}
    for name, key in names.items():
        counts = [token_number((record.get(field) or {}).get(key)) for record in final]
        counts = [value for value in counts if value is not None]
        coverage[name] = len(counts)
        totals[name] = sum(counts) if len(counts) == len(records) and counts else None
    status = "exact" if all(value is not None for value in totals.values()) else (
        "partial_request_details" if any(coverage.values()) else "request_details_unavailable"
    )
    return {"source": source, "status": status, "requests": len(records), "request_coverage": coverage, **totals}


def speculation(endpoints, records, before, after):
    start, start_status = before
    end, end_status = after
    reports = {}
    for ep in endpoints:
        url = ep.url
        subset = [record for record in records if record["endpoint"] == url]
        if ep.backend == "sglang":
            report = request_stats(subset, "sglang_spec_tokens_details", bench.SGLANG_SPEC,
                                   "SGLang final SSE details")
        elif ep.is_strata:
            report = request_stats(subset, "server_timings", {"drafted": "draft_n", "accepted": "draft_n_accepted"},
                                   "PolyStrata native request timings")
        elif ep.backend == "llama" or (ep.backend == "auto" and url not in start_status and url not in end_status):
            report = request_stats(subset, "server_timings", {"drafted": "draft_n", "accepted": "draft_n_accepted"},
                                   "llama.cpp native request timings")
        else:
            baseline = start_status.get(url, "unavailable")
            final = end_status.get(url, "unavailable")
            settled = baseline == final == "settled"
            counts = bench.counter_deltas(start[url], end[url]) if settled else dict.fromkeys(bench.SPEC)
            status = "unverified_boundaries"
            if settled:
                status = "exact" if counts["drafted"] is not None and counts["accepted"] is not None else (
                    "counter_series_missing_or_reset"
                )
            report = {"source": "settled vLLM Prometheus counter deltas", "status": status,
                      "before_status": baseline, "after_status": final, "requests": len(subset), **counts}
        reports[url] = report
    totals = {}
    for field in ("drafted", "accepted", "drafts", "verify_count"):
        values = [report.get(field) for report in reports.values()]
        totals[field] = sum(values) if values and None not in values else None
    drafted, accepted = totals["drafted"], totals["accepted"]
    totals["acceptance_fraction"] = accepted / drafted if drafted and accepted is not None else None
    return {"engines": reports, "totals": totals}


def distribution(values):
    values = sorted(value for value in values if value is not None)
    return {
        "count": len(values),
        "median": statistics.median(values) if values else None,
        "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None,
        "max": max(values, default=None),
    }


def token_range(values):
    values = list(values)
    known = [value for value in values if value is not None]
    return {"min": min(known, default=None), "max": max(known, default=None),
            "known": len(known), "total": len(values)}


def request_summary(records):
    return {
        "prompt_tokens": token_range(usage(record, "prompt_tokens") for record in records),
        "cached_tokens": token_range(token_number(record["cached_tokens"]) for record in records),
        "accepted_http": sum(record["headers_after_s"] is not None for record in records),
        "completed": sum(not record["errors"] for record in records),
        "request_errors": sum(any(error["type"] not in USAGE_ERRORS for error in record["errors"])
                              for record in records),
        "requests_missing_usage": sum(None in (usage(record, "prompt_tokens"), usage(record, "completion_tokens"))
                                      for record in records),
        "ttft_s": distribution(record["ttft_s"] for record in records),
        "request_latency_s": distribution(record["ended_s"] - record["started_s"] for record in records),
        "decode_tok_s_estimate": distribution(record["decode_tok_s_estimate"] for record in records),
    }


def history_report(records, previous):
    lane_reports = []
    for record in records:
        lane = record["lane"]
        prev_prompt = usage(previous[lane], "prompt_tokens")
        prev_output = usage(previous[lane], "completion_tokens")
        history = prev_prompt + prev_output if None not in (prev_prompt, prev_output) else None
        prompt = usage(record, "prompt_tokens")
        cached = token_number(record["cached_tokens"])
        fraction = min(1.0, cached / history) if (
            history and prompt is not None and cached is not None and cached <= prompt
        ) else None
        growth = prompt - history if prompt is not None and history is not None else None
        lane_reports.append({"lane": lane, "previous_history_tokens": history, "prompt_tokens": prompt,
                             "reported_prompt_growth_tokens": growth, "cached_tokens": cached,
                             "retained_fraction": fraction})
    known = [row["retained_fraction"] for row in lane_reports if row["retained_fraction"] is not None]
    # A server reporting a smaller prompt than the carried history is evidence of loss.
    loss = any(value < CACHE_THRESHOLD for value in known) or any(
        row["prompt_tokens"] is not None and row["previous_history_tokens"]
        and row["prompt_tokens"] < row["previous_history_tokens"] * CACHE_THRESHOLD for row in lane_reports
    )
    status = "prefix_loss" if loss else ("confirmed" if len(known) == len(records) else "unknown")
    return {"status": status, "threshold": CACHE_THRESHOLD, "known": len(known), "total": len(records),
            "minimum_retained_fraction": min(known, default=None), "lanes": lane_reports}


def annotate_wave(wave, records):
    # The group owns counter attribution even if a backend emitted per-request timings.
    for engine in wave["engine"].values():
        for key in ("spec", "spec_final_status", "spec_baseline_status"):
            engine.pop(key, None)
    wave.update(request_summary(records))
    return wave


def prepare_round(lanes, previous_pairs, growth, round_number, args):
    additions, limits = [], []
    for lane, (record, answer) in zip(lanes, previous_pairs, strict=True):
        padding, estimates = growth[lane.endpoint.url]
        prompt, output = usage(record, "prompt_tokens"), usage(record, "completion_tokens")
        cost = estimates["estimated_content_tokens"]
        if None in (padding, prompt, output, cost):
            limits.append({"lane": lane.identifier, "reason": "context_budget_unverified"})
            continue
        predicted = prompt + output + cost + estimates["estimated_role_overhead_tokens"] + CONTEXT_MARGIN
        if predicted + args.output_tokens > args.max_context:
            limits.append({"lane": lane.identifier, "reason": "context_limited",
                           "estimated_prompt_tokens": predicted,
                           "estimated_context_tokens_with_output": predicted + args.output_tokens})
        marker = bench.digest([lane.identifier, round_number])[:16]
        additions.append((lane, answer, warm_text(marker, padding)))
    if not limits:
        for lane, answer, text in additions:
            lane.messages.extend([{"role": "assistant", "content": answer}, {"role": "user", "content": text}])
            lane.tokens = (None, WARM_TOKEN_SOURCE)
    return limits


def gpu_ranges(samples, offset, started, ended):
    samples.seek(offset)
    stats = {}
    count = 0
    for line in samples:
        if not line.startswith('{"wave":') or '"gpu":' not in line:
            continue
        row = json.loads(line)
        gpu = row.get("gpu")
        if gpu is None or started is None or not started <= gpu["at_s"] <= gpu.get("completed_s", gpu["at_s"]) <= ended:
            continue
        count += 1
        for index, values in gpu["gpus"].items():
            for metric, value in values.items():
                if value is None:
                    continue
                fields = stats.setdefault(index, {})
                metric_stats = fields.setdefault(metric, {"min": value, "max": value, "count": 0})
                metric_stats["min"] = min(metric_stats["min"], value)
                metric_stats["max"] = max(metric_stats["max"], value)
                metric_stats["count"] += 1
    samples.seek(0, 2)
    return {"samples": count, "gpus": stats}


def finish_warm(warm, records):
    warm.update(request_summary(records))
    start = min((record["started_s"] for record in records), default=None)
    end = max((record["ended_s"] for record in records), default=None)
    duration = end - start if start is not None else None
    outputs = [usage(record, "completion_tokens") for record in records]
    total = sum(count for count in outputs if count is not None)
    waves = warm["rounds"]
    retention = [wave["history"]["status"] for wave in waves]
    warm.update(
        started_s=start, ended_s=end, wall_s=duration,
        reported_output_tokens=total, output_counts_available=sum(count is not None for count in outputs),
        wall_output_tok_s=total / duration if duration and None not in outputs else None,
        peak_running=bench.peak(wave["peak_running"] for wave in waves),
        peak_waiting=bench.peak(wave["peak_waiting"] for wave in waves),
        round_cache_retention_confirmed=retention.count("confirmed"),
        completed_rounds=sum(wave["completed"] == wave["submitted"] for wave in waves),
    )


def run_width(args, endpoints, run_id, width, result, evidence, persist):
    initial = [args.initial_lengths[index % len(args.initial_lengths)] for index in range(width)]
    routes = [(endpoints[index % len(endpoints)], f"{run_id}-{width}-{target}-{index}", target)
              for index, target in enumerate(initial)]
    selected = list({endpoint.url: endpoint for endpoint, _, _ in routes}.values())
    warm = {"requested_rounds": args.rounds, "rounds": [], "speculation": None}
    report = {"width": width, "status": "in_progress", "cold": None, "warm": warm,
              "lanes": [{"lane": identifier, "endpoint": endpoint.url, "requested_initial_tokens": target,
                         "tokenizer_count": None, "tokenizer_source": None}
                        for endpoint, identifier, target in routes],
              "warm_growth": {}}
    result["widths"].append(report)
    all_records = []
    samples = evidence["samples"]
    offset = samples.tell()
    try:
        oversized = [{"lane": identifier, "requested_context_tokens_with_output": target + args.output_tokens}
                     for _, identifier, target in routes if target + args.output_tokens > args.max_context]
        if oversized:
            report.update(status="context_limited", context_limits=oversized)
            return
        lanes = [bench.build_lane(endpoint, identifier, target, bench.DEFAULT_FIXTURE)
                 for endpoint, identifier, target in routes]
        for lane, details in zip(lanes, report["lanes"]):
            details.update(tokenizer_count=lane.tokens[0], tokenizer_source=lane.tokens[1])
        for lane in lanes:
            count = lane.tokens[0]
            if count is None:
                report["status"] = "context_budget_unverified"
                return
            if count + args.output_tokens + CONTEXT_MARGIN > args.max_context:
                report["status"] = "context_limited"
                report["context_limits"] = [{"lane": lane.identifier, "tokenizer_prompt_tokens": count,
                                             "estimated_context_tokens_with_output":
                                                 count + args.output_tokens + CONTEXT_MARGIN}]
                return

        cold_wave, previous_pairs = bench.run_wave(
            lanes, args.output_tokens, {"width": width, "phase": "cold"}, evidence,
            slots=args.slots, collect_spec=False,
        )
        previous = {record["lane"]: record for record, _ in previous_pairs}
        report["cold"] = annotate_wave(cold_wave, list(previous.values()))
        cache = report["cold"]["cached_tokens"]
        report["cold"]["cache_status"] = (
            "cache_reused" if cache["max"] else "empty_reported" if cache["known"] == width else "unknown"
        )
        persist()
        if report["cold"]["completed"] < width:
            report["status"] = "cold_request_failed"
            return
        if args.warm_growth_tokens + args.output_tokens > args.max_context:
            report.update(status="context_limited", stopped_before_round=1,
                          context_limits=[{"requested_warm_growth_with_output":
                                           args.warm_growth_tokens + args.output_tokens}])
            return

        growth = {ep.url: calibrate_growth(ep, args.warm_growth_tokens) for ep in selected}
        report["warm_growth"] = {url: estimate for url, (_, estimate) in growth.items()}

        # Carry failed baseline verification forward to results without introducing inter-round settling.
        before = boundary(selected, args.slots, samples, width, "before")
        offset = samples.tell()
        report["status"] = "completed"
        warm["ready_for_first_round"] = True
        persist()
        for round_number in range(1, args.rounds + 1):
            limits = prepare_round(lanes, previous_pairs, growth, round_number, args)
            if limits:
                report["context_limits"] = limits
                report["stopped_before_round"] = round_number
                report["status"] = "context_limited" if any(row["reason"] == "context_limited" for row in limits) else (
                    "context_budget_unverified"
                )
                break
            metadata = {"width": width, "phase": f"warm-{round_number}", "round": round_number}
            wave, previous_pairs = bench.run_wave(lanes, args.output_tokens, metadata, evidence,
                                                 slots=args.slots, collect_spec=False)
            records = [record for record, _ in previous_pairs]
            all_records.extend(records)
            wave = annotate_wave(wave, records)
            wave["history"] = history_report(records, previous)
            warm["rounds"].append(wave)
            previous = {record["lane"]: record for record in records}
            if wave["completed"] < width:
                report["status"] = "warm_request_failed"
                break
            if wave["history"]["status"] == "prefix_loss":
                report["status"] = "prefix_loss"
                break
            if wave["history"]["status"] == "unknown":
                report["status"] = "cache_retention_unverified"

        if all_records:
            after = boundary(selected, args.slots, samples, width, "after")
            warm["speculation"] = speculation(selected, all_records, before, after)
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "runner_error",
                      error_type=type(error).__name__)
        raise
    finally:
        finish_warm(warm, all_records)
        warm["gpu_under_load"] = gpu_ranges(samples, offset, warm["started_s"], warm["ended_s"])
        persist()


def value(number):
    return "—" if number is None else f"{number:.2f}"


def markdown(result):
    rows = [
        "# Sustained inference benchmark", "",
        "| Width submitted | Completed warm rounds | Running / waiting peaks | Cold output tok/s | Warm output tok/s | Median SSE decode tok/s | p95 TTFT / latency (s) | Cache-confirmed rounds | Drafted / accepted | Status |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for report in result["widths"]:
        warm = report["warm"]
        cold = report["cold"] or {}
        draft = (warm.get("speculation") or {}).get("totals", {})
        rows.append(
            f"| {report['width']} | {warm.get('completed_rounds', 0)}/{warm['requested_rounds']} | "
            f"{value(warm.get('peak_running'))} / {value(warm.get('peak_waiting'))} | "
            f"{value(cold.get('wall_output_tok_s'))} | {value(warm.get('wall_output_tok_s'))} | "
            f"{value(warm.get('decode_tok_s_estimate', {}).get('median'))} | "
            f"{value(warm.get('ttft_s', {}).get('p95'))} / {value(warm.get('request_latency_s', {}).get('p95'))} | "
            f"{warm.get('round_cache_retention_confirmed', 0)}/{len(warm['rounds'])} | "
            f"{value(draft.get('drafted'))} / {value(draft.get('accepted'))} | {report['status']} |"
        )
    return "\n".join([*rows, "", *("- " + note for note in result["measurement_notes"]), ""])


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = ("samples.jsonl", "requests.jsonl", "summary.json", "results.md")
    if any((args.output_dir / name).exists() for name in files):
        raise FileExistsError("Use an output directory with fresh benchmark evidence filenames")
    endpoints = [bench.Endpoint(url, args.model, args.timeout, args.backend) for url in args.urls]
    run_id = args.run_id or uuid.uuid4().hex
    result = {
        "run_id": run_id, "model": args.model, "backend": args.backend,
        "draft_description": args.draft_description, "status": "in_progress", "ready_gpu": None,
        "widths": [], "max_context": args.max_context, "output_tokens": args.output_tokens,
        "initial_lengths": args.initial_lengths, "requested_warm_growth_tokens": args.warm_growth_tokens,
        "measurement_notes": [
            "Warm output rate uses completion usage from the first warm request start to the last end. "
            "This interval includes inter-round client gaps and excludes final counter settling.",
            "Per-conversation SSE decode is an estimate based on output event timing. "
            "Sample p95 uses the nearest rank.",
            "Scheduler peaks are observations from engine samples. Each URL represents one engine. "
            "Use isolated endpoints because engine counters and gauges can include unrelated requests.",
            "Cache coverage compares reported cached tokens with the previous prompt and completion usage. "
            "See summary.json for actual input lengths, lane coverage, and in-load GPU telemetry.",
            "A fixed run ID reproduces initial prompt bytes across fresh engines. Check reported cold reuse.",
            "The context guard estimates growth from a short chat tokenizer delta and adds a safety margin.",
            "Semantic quality requires separate qualification.",
        ],
    }
    with ExitStack() as stack:
        samples, requests, summary, results = [
            stack.enter_context((args.output_dir / name).open("x+", encoding="utf-8")) for name in files
        ]

        def persist():
            for handle, payload in ((summary, json.dumps(result, indent=2) + "\n"), (results, markdown(result))):
                handle.seek(0)
                handle.write(payload)
                handle.truncate()
                handle.flush()

        try:
            result["ready_gpu"] = bench.gpu_sample()
            persist()
            for width in args.widths:
                run_width(args, endpoints, run_id, width, result, {"samples": samples, "requests": requests}, persist)
            failed = any(report["status"] != "completed" for report in result["widths"])
            result["status"] = "incomplete" if failed else "completed"
            return int(failed)
        except (Exception, KeyboardInterrupt) as error:
            result.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "runner_error",
                          error_type=type(error).__name__)
            raise
        finally:
            persist()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--urls", required=True, type=bench.local_urls)
    cli.add_argument("--model", required=True)
    cli.add_argument("--backend", choices=("auto", "vllm", "llama", "sglang", "strata"), default="auto")
    cli.add_argument("--output-dir", required=True, type=Path)
    cli.add_argument("--widths", type=bench.positive_csv, default="6,8")
    cli.add_argument("--initial-lengths", type=bench.positive_csv, default="54000,90000,114000")
    cli.add_argument("--rounds", type=int, default=6)
    cli.add_argument("--output-tokens", type=int, default=480)
    cli.add_argument("--warm-growth-tokens", type=int, default=2200)
    cli.add_argument("--timeout", type=float, default=600)
    cli.add_argument("--max-context", type=int, default=131072)
    cli.add_argument("--run-id", help="Fixed fixture identity for freshly started engines")
    cli.add_argument("--draft-description", required=True, help="Actual loaded draft head or heuristic, or 'off'")
    cli.add_argument("--slots", action="store_true")
    args = cli.parse_args(argv)
    if min(args.rounds, args.output_tokens, args.warm_growth_tokens, args.timeout, args.max_context) <= 0 \
            or not math.isfinite(args.timeout):
        cli.error("Round count, token budgets, and timeout must be positive and finite")
    if args.run_id is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", args.run_id):
        cli.error("--run-id must be 1–80 letters, digits, underscores or hyphens")
    if not args.draft_description.strip():
        cli.error("--draft-description must identify the draft head or say 'off'")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
