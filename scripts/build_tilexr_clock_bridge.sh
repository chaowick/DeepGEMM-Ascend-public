#!/usr/bin/env bash
# 参数：TileXR 安装前缀、桥接 so 输出路径；CANN 环境由调用方加载。
set -euo pipefail
prefix=$1
output=$2
root=$(cd -- "$(dirname -- "$0")" && pwd)
arch=$(uname -m)
cann=${ASCEND_HOME_PATH:?source CANN set_env.sh first}
mkdir -p "$(dirname -- "$output")"
c++ -std=c++14 -O2 -fPIC -shared "$root/tilexr_clock_bridge.cpp" \
    -I"$prefix/include" -I"$cann/$arch-linux/include" \
    -I"$cann/$arch-linux/pkg_inc" \
    -L"$prefix/lib64" -L"$prefix/lib" \
    -Wl,-rpath,"$prefix/lib64:$prefix/lib" \
    -ltilexr-diagnostics -ltile-comm -o "$output"
