"""Compile or verify the pinned extension with no NVIDIA device nodes."""

import ast
import glob
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def main(mode):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or glob.glob("/dev/nvidia*"):
        raise RuntimeError("hostAR build verification requires GPUs to be hidden")
    network_interfaces = sorted(
        line.split(":", 1)[0].strip()
        for line in Path("/proc/net/dev").read_text().splitlines()[2:]
    )
    if network_interfaces != ["lo"]:
        raise RuntimeError(f"expected a private loopback interface: {network_interfaces}")

    import torch
    import hostar

    if torch.cuda.is_initialized() or torch.__version__ != "2.14.0+cu132":
        raise RuntimeError(f"unexpected Torch runtime: {torch.__version__}")
    if not hasattr(torch._C._CudaDeviceProperties, "uuid"):
        raise RuntimeError("pinned Torch lacks physical CUDA device UUIDs")
    communicator = Path(
        "/usr/local/lib/python3.14/dist-packages/vllm/distributed/device_communicators/"
        "cuda_communicator.py"
    ).read_bytes()
    ast.parse(communicator)
    if b"from torch_gloo import start_host_ar" not in communicator:
        raise RuntimeError("prepared vLLM communicator is missing from the sandbox")
    module = hostar.ext()
    if torch.cuda.is_initialized() or not callable(module.hostar):
        raise RuntimeError("GPU-hidden raw hostAR extension load failed")
    artifact = Path(module.__file__)
    cubins = subprocess.check_output(
        ["/usr/local/cuda/bin/cuobjdump", "--list-elf", str(artifact)], text=True
    ).splitlines()
    if not any(".sm_86.cubin" in line for line in cubins):
        raise RuntimeError(f"extension lacks SM86 machine code: {cubins}")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    receipt = artifact.parent / "verified.sha256"
    entry = f"{digest}  {artifact.name}\n"
    if mode == "build":
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(entry, encoding="ascii")
        temporary.replace(receipt)
    elif receipt.read_text(encoding="ascii") != entry:
        raise RuntimeError("hostAR build artifact fingerprint changed")
    print(json.dumps({
        "mode": mode, "torch": torch.__version__, "cuda": torch.version.cuda,
        "python": sys.version.split()[0], "module": str(artifact), "sha256": digest,
        "cubin": cubins, "cuda_visible_devices": "", "nvidia_device_nodes": [],
        "network_interfaces": network_interfaces,
        "communicator_sha256": hashlib.sha256(communicator).hexdigest(),
    }, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
