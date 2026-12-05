#!/usr/bin/env bash
# 在实验专用目录构建固定 TileXR 依赖及桥接库；不启动 NPU kernel。
set -euo pipefail
root=${1:?experimental dependency root}
proxy=${2:-}
pin=1e2e9f56c201e9f7801a3aaff7453537b577f30c
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$root"
git_args=()
if [[ -n $proxy ]]; then git_args=(-c "http.proxy=$proxy" -c http.sslVerify=false); fi
if [[ ! -d "$root/source/.git" ]]; then
    git "${git_args[@]}" clone --single-branch --branch codex/sleep-until-tick-torch \
        https://github.com/LingquLab/TileXR.git "$root/source"
fi
git -C "$root/source" diff --quiet
git -C "$root/source" diff --cached --quiet
git -C "$root/source" cat-file -e "$pin^{commit}" || \
    git "${git_args[@]}" -C "$root/source" fetch origin "$pin"
git -C "$root/source" checkout --detach "$pin"
git "${git_args[@]}" -C "$root/source" submodule update --init -- 3rdparty/spdlog 3rdparty/picojson
cmake -S "$root/source" -B "$root/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$root/install" -DCMAKE_INSTALL_LIBDIR=lib64 \
    -DTILEXR_BUILD_DIAGNOSTICS=ON -DTILEXR_BUILD_UNITEST=OFF \
    -DBUILD_TESTING=OFF -DTILEXR_BUILD_TESTS=OFF -DTILEXR_BUILD_RDMA=OFF \
    -DTILEXR_DIAGNOSTICS_SOC_TYPE=Ascend950
cmake --build "$root/build" -j8
cmake --install "$root/build"
bash "$scripts/build_tilexr_clock_bridge.sh" "$root/install" "$root/libmegamoe-tilexr-clock.so"
printf '%s\n' "$pin" > "$root/tilexr-source.sha"
sha256sum "$root/install/lib64/libtilexr-diagnostics.so" \
    "$root/install/lib64/tilexr/kernels/tilexr_diagnostics_op.o" \
    "$root/libmegamoe-tilexr-clock.so" > "$root/artifact-sha256.txt"
