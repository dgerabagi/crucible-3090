#!/usr/bin/env bash
set -euo pipefail
umask 077

repository=https://github.com/winjw7/llama.cpp.git
revision=aa17c1ca5b649f70f3671e61bd56ed2a9ec6a3cf

if [[ ${1:-} == --help ]]; then
    echo 'Usage: bash runtime/build_llama.sh BUILD_DIRECTORY CUDA_TOOLKIT_ROOT'
    echo 'Set JOBS to change the number of parallel compile jobs (default 2).'
    exit 0
fi
if [[ $# != 2 ]]; then
    echo 'Pass a dedicated build directory and a CUDA toolkit root. See --help.' >&2
    exit 2
fi

for tool in git cmake ninja flock realpath sha256sum cmp; do
    command -v "$tool" >/dev/null || { echo "Missing required command: $tool" >&2; exit 2; }
done
toolkit=$(realpath -e -- "$2")
[[ -x "$toolkit/bin/nvcc" ]] || { echo 'CUDA toolkit root must contain bin/nvcc.' >&2; exit 2; }
jobs=${JOBS:-2}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo 'JOBS must be a positive integer.' >&2; exit 2; }

root=$(realpath -m -- "$1")
mkdir -p -- "$root"
cd -- "$root"
[[ ! -L .build-lock ]] || { echo 'The build lock must be a local file.' >&2; exit 2; }
exec 9>> .build-lock
flock -n 9
recipe=(--source "$repository" --revision "$revision" --cuda "$toolkit" --architecture 86)
if [[ -e .build-recipe ]]; then
    [[ ! -L .build-recipe && $(cat .build-recipe) == "$(printf '%s\n' "${recipe[@]}")" ]] ||
        { echo 'The directory belongs to a different build recipe.' >&2; exit 2; }
else
    # Leave existing files alone. Configure files only after claiming an empty directory.
    shopt -s dotglob nullglob
    for entry in *; do
        [[ $entry == .build-lock ]] ||
            { echo 'Choose a dedicated empty build directory.' >&2; exit 2; }
    done
    shopt -u dotglob nullglob
    printf '%s\n' "${recipe[@]}" > .build-recipe
fi
if [[ ! -e source ]]; then
    # The fresh temporary checkout is ours. Keep it for diagnosis on failure.
    pending=$(mktemp -d "$root/source-pending.XXXXXX")
    git init --quiet "$pending"
    git -C "$pending" remote add origin "$repository"
    git -C "$pending" fetch --depth 1 origin "$revision"
    git -C "$pending" -c advice.detachedHead=false checkout --detach FETCH_HEAD
    [[ $(git -C "$pending" rev-parse HEAD) == "$revision" ]]
    mv -T -- "$pending" source
fi
if [[ -L source || ! -d source/.git || $(git -C source remote get-url origin) != "$repository" ||
      $(git -C source rev-parse HEAD) != "$revision" || -n $(git -C source status --porcelain) ]]; then
    echo 'Source checkout must match the clean pinned fork. Choose a fresh build directory.' >&2
    exit 2
fi

if [[ -e build ]]; then
    [[ ! -L build && -d build && -f build/.build-recipe ]] ||
        { echo 'Existing build directory lacks this recipe receipt.' >&2; exit 2; }
    cmp -s .build-recipe build/.build-recipe ||
        { echo 'Existing build directory uses a different recipe.' >&2; exit 2; }
else
    mkdir build
    cp .build-recipe build/.build-recipe
fi

cmake -S source -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    "-DCMAKE_CUDA_COMPILER=$toolkit/bin/nvcc" "-DCUDAToolkit_ROOT=$toolkit" \
    -DGGML_CUDA=ON -DGGML_NATIVE=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF -DGGML_CUDA_NCCL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --parallel "$jobs" --target llama-server llama-quantize
sha256sum build/bin/llama-server build/bin/llama-quantize
