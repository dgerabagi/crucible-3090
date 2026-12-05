"""Two-rank host all-reduce startup, independent of Torch and CUDA."""

import logging
import re
import uuid
from dataclasses import dataclass


DEFAULT_CAP = 262144
DEFAULT_BLOCKS = 4
DEFAULT_THREADS = 256
MAX_BLOCKS = 256
_NAME = re.compile(r"vllm_hostar_[0-9a-f]{32}")


class CleanupError(RuntimeError):
    """A startup failure left a resource live and requires trial teardown."""


@dataclass(frozen=True)
class Descriptor:
    enabled: bool
    host: str
    device: str
    rank: int
    cap: int = DEFAULT_CAP
    blocks: int = DEFAULT_BLOCKS
    threads: int = DEFAULT_THREADS


def _matching_config(descriptors):
    if len(descriptors) != 2:
        return None
    for rank, desc in enumerate(descriptors):
        if not isinstance(desc, Descriptor) or desc.enabled is not True:
            return None
        if type(desc.rank) is not int or desc.rank != rank:
            return None
        if not isinstance(desc.host, str) or not desc.host.strip():
            return None
        if not isinstance(desc.device, str) or not desc.device.strip():
            return None
        if any(type(value) is not int for value in (desc.cap, desc.blocks, desc.threads)):
            return None
        if not (desc.cap > 0 and desc.cap % 16 == 0):
            return None
        if not (1 <= desc.blocks <= MAX_BLOCKS and 1 <= desc.threads <= 1024):
            return None
    first, second = descriptors
    config = first.cap, first.blocks, first.threads
    if first.host == second.host and first.device != second.device:
        if config == (second.cap, second.blocks, second.threads):
            return config
    return None


def init_host_ar(group_api, local_descriptor, build, create_shm, construct, unlink, *,
                 log=None):
    """Return a ready backend or a group-wide pre-enqueue fallback.

    The adapter provides backend, world_size, group-relative rank, and three
    CPU collectives: ordered all_gather_object, AND consensus, broadcast_name.
    It must call this on both TP ranks, including the rank opting out.
    """
    if group_api.backend != "gloo" or group_api.world_size != 2:
        return None
    log = log if log is not None else logging.getLogger(__name__)
    rank = group_api.rank
    try:
        descriptor = local_descriptor(rank)
        if not isinstance(descriptor, Descriptor) or descriptor.rank != rank:
            raise ValueError("hostAR descriptor must use the local group rank")
    except Exception:
        log.warning("Could not read rank %d hostAR configuration", rank, exc_info=True)
        descriptor = None
    descriptors = group_api.all_gather_object(descriptor)
    config = _matching_config(descriptors)
    if config is None:
        log.debug("TP2 hostAR descriptors do not enable a common configuration")
        return None
    cap, blocks, threads = config

    candidate = None
    built = False
    try:
        build()
        if rank == 0:
            candidate = f"vllm_hostar_{uuid.uuid4().hex}"
        built = True
    except Exception:
        log.warning("Rank %d could not prepare hostAR", rank, exc_info=True)
    if not group_api.consensus(built):
        return None
    name = group_api.broadcast_name(candidate)
    if not isinstance(name, str) or _NAME.fullmatch(name) is None:
        raise RuntimeError("hostAR broadcast returned an invalid shared memory name")

    owns_name = False
    backend = None
    try:
        create_error = None
        if rank == 0:
            try:
                create_shm(name, cap)
                owns_name = True
            except Exception as error:
                create_error = error
                log.warning("Could not create hostAR shared memory", exc_info=True)
        if not group_api.consensus(create_error is None):
            # The exclusive creator rolls back files created before an error.
            if not group_api.consensus(not isinstance(create_error, CleanupError)):
                raise CleanupError("hostAR shared memory creation cleanup failed") from create_error
            return None

        construct_error = None
        try:
            backend = construct(name, rank, cap, blocks, threads)
            if backend is None:
                raise RuntimeError("hostAR constructor returned no backend")
        except Exception as error:
            construct_error = error
            log.warning("Rank %d could not construct hostAR", rank, exc_info=True)
        ready = group_api.consensus(construct_error is None)

        # Neither rank can still need to open this name once readiness is known.
        cleanup_errors = []
        if owns_name:
            owns_name = False
            try:
                unlink(name)
            except Exception as error:
                cleanup_errors.append(error)
        if not ready and backend is not None:
            handle, backend = backend, None
            try:
                handle.close(synchronize=False)
            except Exception as error:
                cleanup_errors.append(error)
        if isinstance(construct_error, CleanupError):
            cleanup_errors.append(construct_error)
        if not group_api.consensus(not cleanup_errors):
            error = CleanupError("hostAR startup cleanup failed on at least one rank")
            for cause in cleanup_errors:
                error.add_note(repr(cause))
            raise error
        return backend
    except BaseException as error:
        # A collective failure is fatal even if local rollback succeeds.
        if backend is not None:
            try:
                backend.close(synchronize=False)
            except Exception as cleanup_error:
                error.add_note(f"hostAR local backend rollback failed: {cleanup_error!r}")
        if owns_name:
            try:
                unlink(name)
            except Exception as cleanup_error:
                error.add_note(f"hostAR local shared memory rollback failed: {cleanup_error!r}")
        raise
