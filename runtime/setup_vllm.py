#!/usr/bin/env python3
"""Prepare the pinned Linux amd64 vLLM image and the optional DFlash2 overlay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import urlencode
from urllib.request import urlopen

IMAGE = "vllm/vllm-openai"
INDEX = "sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
MANIFEST = "sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"
OCI_MANIFEST = "sha256:14a9cbb5c78248232dbed511b0a40a1a5fda642dc776cb503caf73f57c8549b2"
CONFIG = "sha256:35f69816aef3217582356dad224c86c4bacd4fe301ef9c53b97e2b656d0321f8"
IMAGE_COMMIT = "f247de72ba79b767ef778ec3b8ae042f77f56c13"
IMAGE_PIN = {"index": INDEX, "manifest": MANIFEST, "oci_manifest": OCI_MANIFEST, "config": CONFIG}
REGISTRY = f"https://registry-1.docker.io/v2/{IMAGE}"
UMOCI_URL = "https://github.com/opencontainers/umoci/releases/download/v0.6.0/umoci.linux.amd64"
UMOCI_SHA = "b51c267ec394499e42c6fde47f240b7b7dba57ea49df0b5acd304378b82a3b71"
PATCH_REVISION = "f096eabd229052461170fb5c08299ec042713146"
PATCH_URL = (f"https://raw.githubusercontent.com/tonyd2wild/Qwen4-35B-A3B-RTX3090/"
             f"{PATCH_REVISION}/patches/qwen4_dflash2_taps.diff")
PATCH_SHA = "1383a994073a6f8e56aab82e6c4724b6752aca4e59bb4382851553da0cca93bd"
PACKAGE = Path("usr/local/lib/python3.14/dist-packages/vllm")
# Each entry records the unmodified image bytes and the clean patch output.
FILES = {
    Path("model_executor/models/config.py"): (
        "307e3633a8449cf0f401e976e3247a69504f9061be2eb7894b62b5af5e03848a",
        "568db3b2feab89b9b27b3aa29dd0742afb01959082cf1f07c15034226c1b8032",
    ),
    Path("models/qwen4_exp/nvidia/model.py"): (
        "7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb",
        "fd15b646f527be29798ac3fcebd1f05607a39af1ae552f9222423d6d039b1e69",
    ),
}
MEDIATYPES = {
    "application/vnd.docker.distribution.manifest.v2+json": "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.container.image.v1+json": "application/vnd.oci.image.config.v1+json",
    "application/vnd.docker.image.rootfs.diff.tar.gzip": "application/vnd.oci.image.layer.v1.tar+gzip",
}
ACCEPT = ", ".join((
    "application/vnd.oci.image.index.v1+json", MEDIATYPES["application/vnd.docker.distribution.manifest.v2+json"],
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
))


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def check_file(path, expected, size=None):
    return (path.is_file() and (size is None or path.stat().st_size == size) and sha256(path) == expected)


def require_file(path, expected, size=None):
    if not check_file(path, expected, size):
        raise ValueError(f"Missing file or checksum mismatch: {path}")


def fetch(url, path, expected, rate, *, headers=None, size=None, resume=False):
    if path.exists():
        require_file(path, expected, size)
        return path
    partial = path.with_name(path.name + ".partial")
    if partial.is_symlink():
        raise ValueError(f"Refusing symlink for download scratch file: {partial}")
    if partial.exists() and size is not None and partial.stat().st_size > size:
        partial.unlink()
    if not partial.exists() or size is None or partial.stat().st_size < size:
        command = [
            "curl", "-q", "--fail", "--silent", "--show-error", "--location",
            "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "15",
            "--max-time", "7200", "--speed-limit", "32768", "--speed-time", "60",
            "--limit-rate", rate, "--output", str(partial),
        ]
        if resume:
            command += ["--continue-at", "-"]
        if headers is not None:
            command += ["--header", "@-"]
        print(f"Fetching {path.name}", flush=True)
        transfer = subprocess.run([*command, url], input=headers, text=True, check=False)
        if transfer.returncode:
            if transfer.returncode == 33:
                partial.unlink(missing_ok=True)
            raise RuntimeError(f"Download returned curl status {transfer.returncode}. Run setup again to retry.")
    if not check_file(partial, expected, size):
        partial.unlink(missing_ok=True)
        raise ValueError(f"Download checksum or size mismatch: {path.name}")
    partial.replace(path)
    return path


def blob(layout, digest):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Invalid OCI digest")
    return layout / "blobs/sha256" / digest[7:]


def registry_file(layout, kind, digest, rate, size=None):
    path = blob(layout, digest)
    if path.exists():
        require_file(path, digest[7:], size)
        return path
    query = urlencode({"service": "registry.docker.io", "scope": f"repository:{IMAGE}:pull"})
    with urlopen(f"https://auth.docker.io/token?{query}", timeout=30) as response:
        token = json.load(response)["token"]
    if any(character in token for character in "\r\n"):
        raise ValueError("Invalid registry authorization header")
    return fetch(f"{REGISTRY}/{kind}/{digest}", path, digest[7:], rate,
                 headers=f"Authorization: Bearer {token}\nAccept: {ACCEPT}\n",
                 size=size, resume=kind == "blobs")


def json_file(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def prepare_layout(layout, rate):
    (layout / "blobs/sha256").mkdir(parents=True, exist_ok=True)
    index = json_file(registry_file(layout, "manifests", INDEX, rate))
    amd64 = [ref for ref in index["manifests"] if
             ref.get("platform", {}).get("architecture") == "amd64"
             and ref["platform"].get("os") == "linux"]
    if len(amd64) != 1 or amd64[0]["digest"] != MANIFEST:
        raise ValueError("Unexpected Linux amd64 manifest in pinned index")
    manifest = json_file(registry_file(layout, "manifests", MANIFEST, rate, amd64[0]["size"]))
    config = manifest["config"]
    if config["digest"] != CONFIG:
        raise ValueError("Unexpected image configuration")
    settings = json_file(registry_file(layout, "blobs", CONFIG, rate, config["size"]))
    if (settings["os"], settings["architecture"]) != ("linux", "amd64"):
        raise ValueError("Unexpected image architecture")
    if settings["config"]["Labels"]["ai.vllm.build.commit"] != IMAGE_COMMIT:
        raise ValueError("Unexpected upstream build commit")

    # umoci expects OCI descriptors. Docker schema 2 uses identical blob bytes.
    def oci_type(descriptor):
        return {**descriptor, "mediaType": MEDIATYPES[descriptor["mediaType"]]}

    normalized = {
        **oci_type(manifest),
        "config": oci_type(config),
        "layers": [oci_type(layer) for layer in manifest["layers"]],
    }
    data = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(data).hexdigest() != OCI_MANIFEST[7:]:
        raise ValueError("Unexpected converted OCI manifest")
    print(f"Verified image manifest, {sum(layer['size'] for layer in manifest['layers']) / 2**30:.2f} GiB compressed")
    for layer in manifest["layers"]:
        registry_file(layout, "blobs", layer["digest"], rate, layer["size"])
    blob(layout, OCI_MANIFEST).write_bytes(data)
    write_json(layout / "oci-layout", {"imageLayoutVersion": "1.0.0"})
    write_json(layout / "index.json", {"schemaVersion": 2, "manifests": [{
        "digest": OCI_MANIFEST, "mediaType": normalized["mediaType"], "size": len(data),
        "platform": {"os": "linux", "architecture": "amd64"},
        "annotations": {"org.opencontainers.image.ref.name": "qwen4"},
    }]})


def verify_bundle(bundle):
    if json_file(bundle / "image-pin.json") != IMAGE_PIN:
        raise ValueError("Installed bundle uses a different image pin")
    for name, (stock, _) in FILES.items():
        require_file(bundle / "rootfs" / PACKAGE / name, stock)


def install_image(cache, rate):
    bundle = cache / "bundle"
    if bundle.exists():
        verify_bundle(bundle)
        return
    layout = cache / "oci"
    prepare_layout(layout, rate)
    umoci = fetch(UMOCI_URL, cache / "umoci", UMOCI_SHA, rate)
    umoci.chmod(0o700)
    with tempfile.TemporaryDirectory(prefix="unpack-", dir=cache) as work:
        subprocess.run([
            "bwrap", "--unshare-user", "--unshare-net", "--unshare-pid", "--unshare-ipc",
            "--disable-userns", "--die-with-parent", "--cap-drop", "ALL", "--clearenv", "--tmpfs", "/",
            "--ro-bind", str(umoci), "/umoci", "--ro-bind", str(layout), "/oci",
            "--bind", work, "/stage", "--dev", "/dev", "--proc", "/proc",
            "--perms", "1777", "--tmpfs", "/tmp", "--setenv", "PATH", "/", "--chdir", "/",
            "/umoci", "unpack", "--rootless", "--image", "/oci:qwen4", "/stage/bundle",
        ], check=True)
        staged = Path(work) / "bundle"
        write_json(staged / "image-pin.json", IMAGE_PIN)
        verify_bundle(staged)
        staged.rename(bundle)


def verify_overlay(overlay):
    for name, (_, patched) in FILES.items():
        require_file(overlay / "vllm" / name, patched)


def install_overlay(cache, rate):
    overlay = cache / "dflash-overlay"
    if overlay.exists():
        verify_overlay(overlay)
        return
    patch = fetch(PATCH_URL, cache / "qwen4_dflash2_taps.diff", PATCH_SHA, rate)
    with tempfile.TemporaryDirectory(prefix="patch-", dir=cache) as work:
        staged = Path(work)
        for name in FILES:
            output = staged / "vllm" / name
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cache / "bundle/rootfs" / PACKAGE / name, output)
        subprocess.run(["patch", "--batch", "--forward", "-p1", "--fuzz=0", "-i", str(patch)],
                       cwd=work, check=True)
        verify_overlay(staged)
        staged.rename(overlay)


def main():
    import platform

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--rate", default="40M", help="Maximum bytes per second in curl units")
    parser.add_argument("--dflash", action="store_true", help="Also prepare the separately mounted publisher patch")
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("This pinned image is for Linux x86_64.")
    import fcntl

    for command in ["curl", "bwrap", *(["patch"] if args.dflash else [])]:
        if shutil.which(command) is None:
            parser.error(f"Missing required command: {command}")
    os.umask(0o077)
    cache = args.cache_dir.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        install_image(cache, args.rate)
        if args.dflash:
            install_overlay(cache, args.rate)
    print(f"Ready: {cache / 'bundle'}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from None
