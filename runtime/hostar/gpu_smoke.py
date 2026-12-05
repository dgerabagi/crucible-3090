"""Exercise the mounted TP2 communicator in a bounded two-GPU smoke run."""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import timedelta
from pathlib import Path


def mark(rank, phase, **data):
    print(json.dumps({"rank": rank, "phase": phase, "epoch_ns": time.time_ns(),
                      "monotonic_ns": time.monotonic_ns(), **data}), flush=True)


def run_parent():
    def interrupted(signum, frame):
        raise InterruptedError(f"smoke interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    deadline = time.monotonic() + 285
    with tempfile.TemporaryDirectory(prefix="hostar-smoke-") as scratch:
        processes = []
        try:
            for rank in range(2):
                processes.append(subprocess.Popen(
                    [sys.executable, __file__, "--rank", str(rank),
                     "--rendezvous", str(Path(scratch) / "c10d-store")],
                    stdin=subprocess.DEVNULL, start_new_session=True,
                ))
            while time.monotonic() < deadline:
                codes = [process.poll() for process in processes]
                if any(code not in (0, None) for code in codes):
                    raise RuntimeError(f"hostAR smoke worker failed: {codes}")
                if codes == [0, 0]:
                    mark(None, "passed")
                    return
                time.sleep(0.1)
            raise TimeoutError("hostAR smoke exceeded the 285-second worker limit")
        finally:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                for process in processes:
                    try:
                        os.killpg(process.pid, sig)
                    except ProcessLookupError:
                        pass
                if sig == signal.SIGTERM and any(p.poll() is None for p in processes):
                    time.sleep(2)
            for process in processes:
                process.wait(timeout=5)


def run_rank(rank, rendezvous):
    import torch
    import torch.distributed as dist
    import hostar
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.distributed.parallel_state import set_custom_all_reduce

    def canonical_uuid(value):
        return uuid.UUID(str(value).lower().removeprefix("gpu-"))

    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(visible) != 2 or torch.cuda.device_count() != 2:
        raise RuntimeError("expected the two guarded GPU UUIDs")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)
    assert canonical_uuid(properties.uuid) == canonical_uuid(visible[rank])
    assert (properties.major, properties.minor) == (8, 6)
    timeout = timedelta(seconds=30)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank,
                            world_size=2, timeout=timeout)
    gloo = dist.group.WORLD
    nccl = dist.new_group([0, 1], backend="nccl", timeout=timeout)
    set_custom_all_reduce(False)
    mark(rank, "process_groups_ready", device=visible[rank])

    def communicator():
        return CudaCommunicator(gloo, device, nccl, unique_name="tp:hostar-smoke")

    generator = torch.Generator(device=device).manual_seed(1109 + rank)

    def sample(count, dtype):
        floating = torch.rand(count, device=device, generator=generator)
        return (floating * 32 - 16).to(dtype)

    def baseline(value):
        expected = value.contiguous().clone()
        dist.all_reduce(expected, group=nccl)
        return expected

    def check(actual, expected):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=False)

    def snapshot(backend):
        torch.cuda.synchronize(device)
        dist.barrier(group=gloo)
        flags = backend.observe_progress()["flags"]
        dist.barrier(group=gloo)
        return flags

    def verify_delta(backend, before, expected):
        after = snapshot(backend)
        delta = tuple(tuple((end - start) % 2**32 for start, end in zip(old, new))
                      for old, new in zip(before, after))
        if delta != ((expected,) * backend.blocks,) * 2:
            raise AssertionError(f"GPU flag changes {delta} differ from {expected} per CTA")
        return delta

    def check_fallback():
        comm = communicator()
        try:
            assert comm._host_ar is None and comm._host_ar_observer is None
            assert comm.pynccl_comm is not None and not comm.pynccl_comm.disabled
            value = sample(8192, torch.bfloat16)
            expected = baseline(value)
            check(comm.all_reduce(value), expected)
        finally:
            comm.destroy()
        dist.barrier(group=gloo)

    try:
        if rank == 1:
            os.environ["VLLM_HOST_ALLREDUCE"] = "0"
        check_fallback()
        os.environ["VLLM_HOST_ALLREDUCE"] = "1"
        mark(rank, "one_rank_opt_out_nccl_passed")

        comm = communicator()
        try:
            backend = comm._host_ar
            assert backend is not None and comm._host_ar_observer is not None
            assert (backend.cap, backend.blocks, backend.threads) == (262144, 4, 256)
            matrix = []
            for dtype, element_size in [(torch.bfloat16, 2), (torch.float16, 2),
                                        (torch.float32, 4)]:
                for size in (16, 16384, 262144, 262160):
                    matrix.append((f"{dtype}/{size}", sample(size // element_size, dtype),
                                   size <= backend.cap))
            matrix.extend([
                ("noncontiguous", sample(8192, torch.bfloat16).reshape(32, 256).t(), False),
                ("unsupported", sample(4096, torch.int32), False),
                ("partial_vector", sample(9, torch.float16), False),
                ("unaligned", sample(8193, torch.bfloat16)[1:], False),
            ])

            for name, value, eligible in matrix:
                assert backend.eligible(value) == eligible, name
                expected = baseline(value)
                before = snapshot(backend)
                check(comm.all_reduce(value), expected)
                verify_delta(backend, before, int(eligible))
            mark(rank, "eager_fallback_matrix_passed", cases=[name for name, _, _ in matrix])

            # Queue mixed messages and collect results afterwards to exercise parity-slot reuse.
            mixed = [matrix[index] for index in (0, 2, 3, 5, 10, 12, 13)]
            expected = [baseline(value) for _, value, _ in mixed]
            before = snapshot(backend)
            repetitions = 64
            outputs = [[comm.all_reduce(value) for _, value, _ in mixed]
                       for _ in range(repetitions)]
            mixed_delta = verify_delta(
                backend, before, repetitions * sum(eligible for _, _, eligible in mixed)
            )
            for batch in outputs:
                for actual, reference in zip(batch, expected):
                    check(actual, reference)
            mark(rank, "mixed_repetition_passed", repetitions=repetitions, flags_delta=mixed_delta)

            # Warm the same explicit capture stream before recording two raw calls and NCCL fallback.
            graph_inputs = [matrix[index][1] for index in (1, 3, 8)]
            capture_stream = torch.cuda.Stream(device=device)
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(capture_stream):
                for value in graph_inputs:
                    comm.all_reduce(value)
            capture_stream.synchronize()
            before_capture = snapshot(backend)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                graph_outputs = [comm.all_reduce(value) for value in graph_inputs]
            verify_delta(backend, before_capture, 0)

            replays = 12
            before_replay = snapshot(backend)
            for _ in range(replays):
                for value in graph_inputs:
                    value.copy_(sample(value.numel(), value.dtype))
                reference = [baseline(value) for value in graph_inputs]
                graph.replay()
                for actual, expected in zip(graph_outputs, reference):
                    check(actual, expected)
            delta = verify_delta(backend, before_replay, 2 * replays)
            mark(rank, "graph_replay_passed", replays=replays, flags_delta=delta,
                 flags_before=before_replay, flags_after=backend.observe_progress()["flags"])
            del graph, graph_outputs
        finally:
            comm.destroy()

        # A constructor is rejected on rank 1 after the shared name has been created.
        def constructor_failure(*args, **kwargs):
            raise RuntimeError("injected hostAR constructor failure on rank 1")

        original = hostar.HostAllReduce
        if rank == 1:
            hostar.HostAllReduce = constructor_failure
        try:
            check_fallback()
        finally:
            hostar.HostAllReduce = original
        assert not list(Path("/dev/shm").glob("vllm_hostar_*"))
        assert not hostar._registered_mappings
        mark(rank, "one_rank_constructor_failure_nccl_passed")
    finally:
        dist.destroy_process_group(nccl)
        dist.destroy_process_group(gloo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=(0, 1))
    parser.add_argument("--rendezvous")
    args = parser.parse_args()
    if args.rank is None:
        run_parent()
    else:
        run_rank(args.rank, args.rendezvous)
