#!/usr/bin/env python3
"""Stage the pinned PolyStrata Linux CUDA engine and frontend in a user cache."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen


REPO = "https://github.com/simplexai-labs/PolyStrata"
RELEASE = "v0.2.20-poly.10"
COMMIT = "df2c3ff3002cd8af4c914c7fe4ee21379a5210d3"
ARCHIVE = "strata-poly-linux-x64-cuda13-ba2ae79b8a871167.tar.gz"
ARCHIVE_SHA256 = "69a297b4cd44f4220faf582af410f9caf4d2f206c5daefffeb5054bb28362b8b"
ARCHIVE_URL = f"{REPO}/releases/download/{RELEASE}/{ARCHIVE}"
DEFAULT_CACHE = Path.home() / ".cache/qwen4-poly"


def verify_archive(archive, path):
    digest = hashlib.sha256()
    for chunk in iter(lambda: archive.read(1024 * 1024), b""):
        digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}")
    archive.seek(0)


def extract_archive(path, destination):
    with path.open("rb") as release:
        verify_archive(release, path)
        with tarfile.open(fileobj=release, mode="r:gz") as archive:
            members = archive.getmembers()
            for member in members:
                name = PurePosixPath(member.name)
                if (name.is_absolute() or ".." in name.parts or "\\" in member.name
                        or not (member.isfile() or member.isdir())):
                    raise ValueError(f"Unexpected release archive entry {member.name!r}")
                member.mode &= 0o755
                member.uid, member.gid = os.getuid(), os.getgid()
                member.uname = member.gname = ""
            archive.extractall(destination, members=members, numeric_owner=True)


def checkout_source(destination):
    destination.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=destination, check=True)
    subprocess.run(["git", "fetch", "--quiet", "--depth=1", "--no-tags", f"{REPO}.git", COMMIT],
                   cwd=destination, check=True)
    subprocess.run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=destination, check=True)


def validate_runtime(directory):
    source = directory / "source"
    engine = directory / "engine"
    if not (source / "terminal/serve/server.py").is_file() or not (engine / "strata-poly").is_file():
        raise ValueError(f"Incomplete PolyStrata runtime at {directory}")
    if not os.access(engine / "strata-poly", os.X_OK):
        raise ValueError(f"Engine is not executable at {engine / 'strata-poly'}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if commit != COMMIT:
        raise ValueError(f"PolyStrata source at {source} has commit {commit}, expected {COMMIT}")
    metadata = json.loads((engine / "BUILD.json").read_text(encoding="utf-8"))
    if 86 not in {int(arch) for arch in metadata.get("archs", [])}:
        raise ValueError("The staged PolyStrata release must support SM86")


def setup(cache, local_archive=None):
    cache = cache.expanduser().resolve()
    destination = cache / RELEASE
    if destination.exists():
        validate_runtime(destination)
        return destination
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".poly-", dir=cache) as temporary:
        staging = Path(temporary)
        if local_archive is None:
            local_archive = staging / ARCHIVE
            with urlopen(ARCHIVE_URL, timeout=60) as response, local_archive.open("wb") as output:
                shutil.copyfileobj(response, output)
        runtime = staging / "runtime"
        engine = runtime / "engine"
        engine.mkdir(parents=True)
        extract_archive(local_archive, engine)
        checkout_source(runtime / "source")
        validate_runtime(runtime)
        try:
            runtime.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            validate_runtime(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=os.environ.get("POLY_RUNTIME_CACHE", DEFAULT_CACHE))
    parser.add_argument("--archive", type=Path, help="use a local copy of the verified release archive")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("the pinned PolyStrata CUDA release requires x86-64 Linux")
    try:
        print(setup(args.cache_dir, args.archive))
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"PolyStrata setup: {error}\n")


if __name__ == "__main__":
    main()
