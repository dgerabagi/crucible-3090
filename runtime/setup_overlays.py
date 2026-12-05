#!/usr/bin/env python3
"""Prepare and mount the pinned sm_86 vLLM overlays from lulakien/qwen4-35b-a3b-2x3090.

Each overlay replaces whole Python files of the pinned vLLM image or adds helper modules beside
them. Setup downloads every file at one source commit and checks its SHA-256. Serving checks each
file again, and checks that every image file it replaces still has the stock bytes the overlay was
written against. Image files are bound read-only over the image; helper modules are bound under
/run/overlay on the sandbox's private tmpfs, because the image root stays read-only.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import sys

from setup_vllm import PACKAGE, fetch, require_file

SOURCE = "lulakien/qwen4-35b-a3b-2x3090"
COMMIT = "40e5cb27f43a0668a15732ddcb48baac0c4c070c"
RAW = f"https://raw.githubusercontent.com/{SOURCE}/{COMMIT}"
LICENSE_SHA = "c95bae1d1ce0235ecccd3560b772ec1efb97f348a79f0fbe0a634f0c2ccefe2c"
SITE = "/" + PACKAGE.as_posix() + "/"
HELPERS = "/run/overlay"
STATE = "/run/local-state"

# Unmodified bytes of each image file an overlay replaces, at vLLM f247de72ba79.
STOCK = {
    "distributed/device_communicators/cuda_communicator.py":
        "f6e3f9c0fa2c4d63179feb8f6e5a606fd77306d7080dbe986cc23f8daffb46a2",
    "model_executor/layers/fused_moe/experts/marlin_moe.py":
        "5078f2df0ac8421e47d6d19abae0d7b08c25dd12f712dbe542a143f4f70e5a4a",
    "model_executor/layers/fused_moe/runner/moe_runner.py":
        "44ff4bda84db9897da1703beaada559d7c2b5f7943d3c254413a237342c67a22",
    "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py":
        "5aab050494a828908c24b2da186a29ab8dbd7d721fdbc2f185dad0d036a99c9e",
    "model_executor/models/qwen3_dflash2.py":
        "ad979f22cd9bfeae8ee4ba640ac4f26f319264f915e8af869f693c5b9363137f",
    "models/qwen4_exp/nvidia/hyperconnection.py":
        "32927826670ec210d6fd2c8ed055067cf47b705436ec13109ed238313a217ac9",
    "models/qwen4_exp/nvidia/low_latency_gemm.py":
        "6181194b2c0838256e3a425b5ebaaa50db97b92ff76c6add01c68184896b27fe",
    "models/qwen4_exp/nvidia/model.py":
        "7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb",
    "models/qwen4_exp/nvidia/mtp.py":
        "5de0c296fc30d7cd7bad6440d6d5b4b7e1801dcd3d3b474d8f40e64f757d2eb3",
    "models/qwen4_exp/nvidia/ops/qsa.py":
        "2ea1f4311de602f63574ed0856e1b9e32caff062ac6b4a255e1331e8f13cc046",
}

# Upstream mounts.txt and env files, with the helper directories moved under /run/overlay.
# A target starting with "vllm/" replaces that image file; any other target is a helper path.
# Overlays apply in this order. A later file at the same target replaces an earlier one, so
# hostll's hostar.py and pov's cear.py replace hostar_ce's.
OVERLAYS = {
    "skinny86": {
        "requires": (),
        "env": {"QWEN4_SKINNY86": "1", "QWEN4_SKINNY86_DIR": f"{HELPERS}/skinny86"},
        "files": (
            ("low_latency_gemm.py", "vllm/models/qwen4_exp/nvidia/low_latency_gemm.py",
             "3d78c3d4f024a69444656ff2602d8ca3c28ca542a71fe84037c6510da8466b4e"),
            ("skinny86.py", "skinny86/skinny86.py",
             "8e75661a917c244e5c9aa80b3239fa7217ef07aa21362921102692864407a084"),
            ("plans_sm86.json", "skinny86/plans_sm86.json",
             "4495eefbc7dd514a1c8fea4d617efa10ccda1e9af3a93675a1b3d493eeaac298"),
            ("w8_gemm.py", "skinny86/w8_gemm.py",
             "26dbd1c6036753066aea46d534d4d65e33522f1c3f4587fc0b52f762f683fc22"),
            ("plans_w8_sm86.json", "skinny86/plans_w8_sm86.json",
             "1a1bb0dd26b4cfa818a005bacb0399136390585015dfa50e850ce7ddec5efac3"),
        ),
    },
    "hostar_ce": {
        "requires": (),
        "env": {
            "VLLM_HOST_ALLREDUCE": "1", "VLLM_HOST_ALLREDUCE_DIR": f"{HELPERS}/hostar",
            "HOSTAR_BUILD_DIR": f"{STATE}/hostar-build", "VLLM_CE_ALLREDUCE": "1",
            "VLLM_CE_ALLREDUCE_MAX_BYTES": "67108864", "VLLM_CE_ALLREDUCE_PIECES": "10",
            "VLLM_CE_ALLGATHER": "1",
        },
        "files": (
            ("cuda_communicator.py", "vllm/distributed/device_communicators/cuda_communicator.py",
             "eeaf179bcab8ae334960047a9b490a832a0149dc40461b137e2f47eb5784bf16"),
            ("hostar.py", "hostar/hostar.py",
             "dbd1ed5bdfddd0808a82b9b1c11b21c940b4b85177d7dd6788260114eb2c5b94"),
            ("cear.py", "hostar/cear.py",
             "16cfbe7328fe022bd015b5e8dc0e8e81be2acdc54904f4f5ffe33724fbd61755"),
        ),
    },
    "hostll": {
        "requires": ("hostar_ce",),
        "env": {
            "HOSTAR_LL_MAX_BYTES": "16384", "HOSTAR_LL_BLOCKS": "8", "HOSTAR_LL_THREADS": "128",
            "HOSTAR_PF_BLOCKS": "16", "HOSTAR_PF_DELAY_NS": "1500",
        },
        "files": (
            ("hostar.py", "hostar/hostar.py",
             "fe86e529932dde33208f8acdcbae824c0766466ebcf514c768e053516f5b251d"),
        ),
    },
    "draftw8": {
        "requires": (),
        "env": {
            "QWEN4_DRAFT_HEAD_W8": "1", "QWEN4_DRAFT_BODY_W8": "1", "QWEN4_MTP_FC_REPL": "1",
            "QWEN4_DRAFT_HEAD_W8_DIR": f"{HELPERS}/draftw8",
            "QWEN4_DRAFT_VOCAB": f"{HELPERS}/draftw8/draft_vocab_order.npy",
        },
        "files": (
            ("mtp.py", "vllm/models/qwen4_exp/nvidia/mtp.py",
             "1141f4d071afb0c5639c3a74b1ccde1815f338d361f7f1b9e90238eb2fa99e48"),
            ("qwen3_dflash2.py", "vllm/model_executor/models/qwen3_dflash2.py",
             "67d297a16592e0aea0435b2f6f869c0758d4dab8072b5f3d8fddec9df3ce2b7f"),
            ("w8_gemm.py", "draftw8/w8_gemm.py",
             "26dbd1c6036753066aea46d534d4d65e33522f1c3f4587fc0b52f762f683fc22"),
            ("draft_vocab.py", "draftw8/draft_vocab.py",
             "2a70b932d42dd85b5b940dfcb0f7c83db05d32bc8d8ed5d49b862e7ef682e0a3"),
            ("draft_vocab_order.npy", "draftw8/draft_vocab_order.npy",
             "7f5441abb7ec3ee82c44af97fecc72c359340ace07339af87dfddadebeb647a3"),
            ("draft_vocab_order_special.txt", "draftw8/draft_vocab_order_special.txt",
             "8a9893d76389392f9f80332f3527b76ec7d73939958c49cc253e6891d44c76cd"),
        ),
    },
    "qsa86": {
        "requires": (),
        "env": {"QWEN4_QSA86": "1"},
        "files": (
            ("qsa.py", "vllm/models/qwen4_exp/nvidia/ops/qsa.py",
             "3e358b25609aa343b73fa8c8bb0aa05e22edd46ddcc3a2e3ca0d1b5b8d70af81"),
        ),
    },
    "w8dense": {
        "requires": ("skinny86",),
        "env": {"QWEN4_W8": "gdn,qsa,hc,shared,mtpfc"},
        "files": (),
    },
    "pov": {
        "requires": ("hostar_ce",),
        "env": {
            "QWEN4_PREFILL_OVERLAP": "1", "QWEN4_POV_PIPE": "1", "QWEN4_POV_PRE": "1",
            "QWEN4_POV_ATTN_SPLIT": "1", "QWEN4_POV_ATTN_SPLIT_QSA": "1", "QWEN4_POV_PRE_QSA": "1",
        },
        "files": (
            ("cear.py", "hostar/cear.py",
             "1fdb79c3932caa473cf5b40f12a7793ce7a35d87580e3c81af607d4e3d9c9d4a"),
            ("model.py", "vllm/models/qwen4_exp/nvidia/model.py",
             "635b4f445a3fae952d5ad38025d0bec0176b4257136133cc462b0d4794faa123"),
        ),
    },
    "gdn86": {
        "requires": (),
        "env": {"QWEN4_GDN86": "1"},
        "files": (
            ("qwen_gdn_linear_attn.py", "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
             "788552adeaa9bab391c50186b875cfa6176b0a3db4ce7b8541bba0e95c65ca04"),
        ),
    },
    "hcfuse": {
        "requires": ("w8dense",),
        "env": {"QWEN4_HCFUSE": "1", "QWEN4_HC_PREFETCH": "1", "QWEN4_HCFUSE_DIR": f"{HELPERS}/hcfuse"},
        "files": (
            ("hyperconnection.py", "vllm/models/qwen4_exp/nvidia/hyperconnection.py",
             "4d85749ad33f420099843f134790c3cd72a83456984e4f9f983239347ccef38d"),
            ("hcfuse.py", "hcfuse/hcfuse.py",
             "5c77bc5322b8b10ba126cb9cc1f6a7a7385996d0e3b00f285ec52d2cdc33c344"),
        ),
    },
    "moefast": {
        "requires": (),
        "env": {"QWEN4_MOEFAST": "1", "QWEN4_MOEFAST_FUSE": "0", "QWEN4_MOEFAST_DIR": f"{HELPERS}/moefast"},
        "files": (
            ("moefast.py", "moefast/moefast.py",
             "33bb79728a43c195fb7bc6344c5beb9165c6cbc6384f57056dcc2536b3c52d98"),
            ("moe_runner.py", "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
             "9d754dcf0fb78429090606b74a1dd8a4d2730b1cd4b8115e7995d65b1254073d"),
            ("marlin_moe.py", "vllm/model_executor/layers/fused_moe/experts/marlin_moe.py",
             "7ecc746b8afc2938a21716c66ccdf6df911d584feb238450601a923383b20682"),
        ),
    },
}
ORDER = tuple(OVERLAYS)
# The reference "general" profile's overlay set.
GENERAL = ("skinny86", "hostar_ce", "hostll", "draftw8", "qsa86", "w8dense", "pov", "gdn86", "hcfuse", "moefast")


def parse(value):
    """Return the selected overlays in application order, or () when none are selected."""
    names = [name for name in re.split(r"[,\s]+", value or "") if name]
    if names == ["general"]:
        names = list(GENERAL)
    unknown = [name for name in names if name not in OVERLAYS]
    if unknown:
        raise ValueError("Unknown overlay: " + ", ".join(unknown) + ". Choose from " + ", ".join(ORDER) + ".")
    if len(set(names)) != len(names):
        raise ValueError("List each overlay once.")
    chosen = set(names)
    for name in names:
        missing = [need for need in OVERLAYS[name]["requires"] if need not in chosen]
        if missing:
            raise ValueError(f"Overlay {name} requires " + ", ".join(missing) + ".")
    return tuple(name for name in ORDER if name in chosen)


def source_dir(cache):
    return cache / "overlays" / COMMIT


def verify_sources(cache, names=ORDER):
    root = source_dir(cache)
    require_file(root / "LICENSE", LICENSE_SHA)
    for name in names:
        for source, _, expected in OVERLAYS[name]["files"]:
            require_file(root / name / source, expected)
    return root


def verify_stock(rootfs, names):
    for name in names:
        for _, target, _ in OVERLAYS[name]["files"]:
            if target.startswith("vllm/"):
                relative = target[len("vllm/"):]
                require_file(rootfs / PACKAGE / relative, STOCK[relative])


def mount_target(target):
    if target.startswith("vllm/"):
        return SITE + target[len("vllm/"):]
    return f"{HELPERS}/{target}"


def serving_args(cache, rootfs, names):
    """Return (bwrap bind arguments, environment) for the selected overlays."""
    root = verify_sources(cache, names)
    verify_stock(rootfs, names)
    binds, environment = {}, {}
    for name in names:
        for source, target, _ in OVERLAYS[name]["files"]:
            binds[mount_target(target)] = root / name / source
        environment.update(OVERLAYS[name]["env"])
    args = []
    for target, source in binds.items():
        args.extend(["--ro-bind", str(source), target])
    return args, environment


def install(cache, rate):
    root = source_dir(cache)
    root.mkdir(parents=True, exist_ok=True)
    fetch(f"{RAW}/LICENSE", root / "LICENSE", LICENSE_SHA, rate)
    for name in ORDER:
        (root / name).mkdir(exist_ok=True)
        for source, _, expected in OVERLAYS[name]["files"]:
            fetch(f"{RAW}/patches/{name}/{source}", root / name / source, expected, rate)
    return verify_sources(cache)


def main():
    import fcntl
    import platform

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path, help="The cache prepared by setup_vllm.py")
    parser.add_argument("--rate", default="40M", help="Maximum bytes per second in curl units")
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("This pinned image is for Linux x86_64.")
    if shutil.which("curl") is None:
        parser.error("Missing required command: curl")
    os.umask(0o077)
    cache = args.cache_dir.resolve(strict=True)
    with (cache / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_stock(cache / "bundle/rootfs", ORDER)
        root = install(cache, args.rate)
    print(f"Ready: {root}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
