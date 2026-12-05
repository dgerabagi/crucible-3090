"""Native vLLM TP2 adapter for the raw mapped-host all-reduce."""

import json
import os
import threading
import time
import uuid
from pathlib import Path

from control import DEFAULT_BLOCKS, DEFAULT_CAP, DEFAULT_THREADS, Descriptor, init_host_ar


class TorchGloo:
    backend = "gloo"
    world_size = 2

    def __init__(self, torch, group, ranks, rank):
        self.torch = torch
        self.group = group
        self.rank = rank
        self.source_rank = ranks[0]

    def all_gather_object(self, descriptor):
        result = [None] * self.world_size
        self.torch.distributed.all_gather_object(result, descriptor, group=self.group)
        return result

    def consensus(self, ok):
        flag = self.torch.tensor([int(ok)], device="cpu", dtype=self.torch.int32)
        dist = self.torch.distributed
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.group)
        return bool(flag.item())

    def broadcast_name(self, candidate):
        result = [candidate]
        self.torch.distributed.broadcast_object_list(
            result, src=self.source_rank, group=self.group
        )
        return result[0]


class FlagObserver:
    """Write CPU views of GPU-published flags once per second."""

    def __init__(self, backend, directory, group_name, log):
        self._stop = threading.Event()
        self.path = Path(directory) / (
            f"rank-{backend.rank}-pid-{os.getpid()}-{uuid.uuid4().hex[:8]}.jsonl"
        )
        self._file = self.path.open("x", encoding="utf-8", buffering=1)
        self._thread = threading.Thread(
            target=self._sample, args=(backend, group_name, log), daemon=True,
            name="hostar-flags",
        )
        try:
            self._thread.start()
        except BaseException:
            self._file.close()
            raise

    def _sample(self, backend, group_name, log):
        try:
            with self._file:
                while not self._stop.is_set():
                    record = {
                        "epoch_ns": time.time_ns(),
                        "monotonic_ns": time.monotonic_ns(),
                        "group": group_name,
                        "rank": backend.rank,
                        **backend.observe_progress(),
                    }
                    self._file.write(json.dumps(record) + "\n")
                    self._stop.wait(1)
        except Exception:
            log.exception("hostAR flag observation stopped")

    def stop(self):
        self._stop.set()
        self._thread.join()


def _describe(torch, device, rank):
    enabled = os.environ.get("VLLM_HOST_ALLREDUCE", "0") == "1"
    if not enabled or device.type != "cuda":
        return Descriptor(False, "", "", rank)
    properties = torch.cuda.get_device_properties(device)
    if (properties.major, properties.minor) != (8, 6):
        return Descriptor(False, "", "", rank)
    physical_device = str(uuid.UUID(str(properties.uuid).lower().removeprefix("gpu-")))
    host = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    return Descriptor(
        True, host, physical_device, rank,
        int(os.environ.get("VLLM_HOST_ALLREDUCE_MAX_BYTES", DEFAULT_CAP)),
        int(os.environ.get("VLLM_HOST_ALLREDUCE_BLOCKS", DEFAULT_BLOCKS)),
        int(os.environ.get("VLLM_HOST_ALLREDUCE_THREADS", DEFAULT_THREADS)),
    )


def start_host_ar(torch, group, ranks, rank, device, group_name, log):
    """Join descriptor exchange before importing the extension backend."""
    dist = torch.distributed
    try:
        backend_name = dist.get_backend(group)
    except (KeyError, ValueError):
        return None, None
    if backend_name != "gloo":
        return None, None
    api = TorchGloo(torch, group, ranks, rank)
    module = None

    def build():
        nonlocal module
        import hostar

        hostar.ext()
        module = hostar

    def create(name, cap):
        module.create_shm(name, cap)

    def construct(name, group_rank, cap, blocks, threads):
        with torch.cuda.device(device):
            return module.HostAllReduce(name, group_rank, cap, device, blocks, threads)

    backend = init_host_ar(
        api, lambda group_rank: _describe(torch, device, group_rank), build, create,
        construct, lambda name: os.unlink(f"/dev/shm/{name}"), log=log,
    )
    if backend is None:
        return None, None

    observer = None
    try:
        directory = os.environ.get("HOSTAR_PROGRESS_DIR")
        if directory:
            observer = FlagObserver(backend, directory, group_name, log)
    except Exception:
        backend.close()
        raise
    log.info("Raw hostAR enabled for %s: %d bytes, %d CTAs, %d threads",
             group_name, backend.cap, backend.blocks, backend.threads)
    return backend, observer
