#!/usr/bin/env bash
# Run from the repository root. Keep the cross-compiler out of native builds.
set -eo pipefail

toolchain="$PWD/build/web/toolchain"
emsdk="$toolchain/emsdk"
emscripten=5.0.2
dawn=v20260423.175430
port="$toolchain/emdawnwebgpu-$dawn/emdawnwebgpu_pkg/emdawnwebgpu.port.py"

prepare_toolchain() {
    mkdir -p "$toolchain"
    if [[ ! -f "$emsdk/emsdk" ]]; then
        git clone --branch "$emscripten" --depth 1 https://github.com/emscripten-core/emsdk.git "$emsdk"
    fi
    if [[ ! -f "$emsdk/.emscripten" ]] ||
       ! grep -Fxq "\"$emscripten\"" "$emsdk/upstream/emscripten/emscripten-version.txt"; then
        "$emsdk/emsdk" install "$emscripten"
        "$emsdk/emsdk" activate "$emscripten"
    fi

    if [[ ! -f "$port" ]]; then
        local archive="$toolchain/emdawnwebgpu_pkg-$dawn.zip"
        local digest=3ad7ebe95a4a20764df46c5a63b0ad489782aee26804fff8511d9797c10e732f
        if [[ ! -f "$archive" ]]; then
            curl -fL --retry 3 "https://github.com/google/dawn/releases/download/$dawn/${archive##*/}" -o "$archive.part"
            mv "$archive.part" "$archive"
        fi
        if ! cmake -E sha256sum "$archive" | grep -q "^$digest "; then
            echo "SHA-256 mismatch. Remove $archive and retry." >&2
            exit 1
        fi
        unzip -oq "$archive" -d "$toolchain/emdawnwebgpu-$dawn"
    fi
}

if [[ "$1" == setup ]]; then
    prepare_toolchain
    exit 0
fi

revision=fc1018a3745664a1db2b95ce03fb5e91eb585f2e
physx="$PWD/build/web/deps/physx-$revision"
prepare_physx() {
    if [[ -f "$physx/.ready" ]]; then
        return
    fi
    # Export pristine sources without touching the native SDK's working tree.
    local repo="$PHYSX_SDK_DIR/.."
    if ! git -C "$repo" cat-file -e "$revision^{commit}" 2>/dev/null; then
        repo="$PWD/build/web/deps/PhysX"
        git init -q "$repo"
        git -C "$repo" fetch --depth 1 https://github.com/NVIDIA-Omniverse/PhysX.git "$revision"
    fi
    mkdir -p "$physx"
    git -C "$repo" archive "$revision" LICENSE.md physx/include physx/source physx/pvdruntime/include |
        tar -x -C "$physx"
    touch "$physx/.ready"
}

build_viewer() {
    local build="build/web/$1"
    # Ninja tracks the CMake files. Reconfigure explicitly when SDK pins change.
    if [[ ! -f "$build/build.ninja" || "$0" -nt "$build/build.ninja" ]]; then
        emcmake cmake -S web -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
            -DEMDAWNWEBGPU_PORT="$port" -DKANGENGINE_WEB_PHYSX_ROOT="$2" \
            -DGALLERY_DIR="$PWD/build/web/demos/$1"
    fi
    cmake --build "$build" --target "${@:3}" -j 4
}

EMSDK_QUIET=1 source "$emsdk/emsdk_env.sh"
case "$1" in
    build_web)
        build_viewer viewer "" scene_viewer
        ;;
    build_web_physx)
        prepare_physx
        build_viewer physx "$physx" scene_viewer
        ;;
    build_web_demos)
        build_viewer viewer "" gallery_viewer
        prepare_physx
        build_viewer physx "$physx" gallery_viewer
        ;;
    physx_step)
        cmake --build build/web/physx --target physx_step -j 4
        ;;
esac
