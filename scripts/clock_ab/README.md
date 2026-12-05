# dispatch/combine 时钟对齐 A/B 验证

在相同输入、路由及 DeepEP 后端下，对比关闭和开启 PR 的设备时钟对齐。支持每机 8 卡、1/2/4/8 机；包含独立时钟构建、DeepEP Host 兼容补丁、逐 rank 正确性检查、profiler kernel 解析及分布汇总。

这是独立验证入口，不代表 `deep_gemm` 完整包构建或完整 MegaMoE/FFN 已通过。时钟 Host API、Python 和设备 kernel 来自本仓库；独立绑定仅额外提供 `_clock_benchmark_device_cxx17()`，在 benchmark 初始化时把设备 JIT 标准设为 C++17，Host 保持 C++20，不修改生产默认配置。

## 构建

以下命令在 Linux Ascend 950 节点的 Bash 执行。要求已安装 CANN 9.3、兼容的 Torch/torch_npu、GCC 及构建依赖，本仓库子模块已就绪。DeepEP 源码和其 DeepJIT 子模块须分别位于 `f5ea3045ba7f5c181b10f804f1eabd572db7b431`、`b1221a174422116944f8566287786b54e1ed32f6`，并保持干净。构建器在全新目录克隆本地依赖后应用补丁，不修改传入的源码。

替换以下路径。所有构建、运行目录均由参数指定，不依赖验证人员的个人路径。

```bash
PYTHON=/path/to/compatible/python
CANN_ROOT=/path/to/cann-9.3.0
VALIDATION=/path/to/new/clock-ab-validation
DEEPEP_SOURCE=/path/to/DeepEP-Ascend

"$PYTHON" scripts/clock_ab/build.py clock \
  --cann-root "$CANN_ROOT" --output "$VALIDATION/clock"
"$PYTHON" scripts/clock_ab/build.py backend \
  --cann-root "$CANN_ROOT" --backend-source "$DEEPEP_SOURCE" \
  --output "$VALIDATION/backend"
```

若使用本轮同类的 GCC13 Conda 工具链，两个构建命令均追加 `--toolchain-root /path/to/gcc13`；启动时也传入同一参数。默认沿用系统 CC/CXX。构建会导入产物检查入口，不启动 NPU kernel；`manifest.json` 记录提交、来源文件与二进制哈希。失败目录保留证据，下一次使用新目录。

`vendor/hccl_ubmem_host.patch` 属于 DeepEP-Ascend 依赖的 Host 适配，采用专用 HCCL 通信域获取 UB_MEM peer pointers，并随通信域释放资源；只修改 `hcomm.hpp` 和新增 `hccl_ubmem_context.hpp`，设备端源码保持不变。CANN 9.3 构建使用官方 `hcomm/hcomm_channel.h`，不使用旧版本的手写 remote-memory 声明。该补丁保存在本 PR，不表示已经合入 DeepEP 上游。

## 多机运行

先由现有调度器确认主机已分配给本任务、所有参与设备连续空闲，并在每台主机部署同一代码及构建产物。此入口不查询共享集群占用，不会停止其他任务。按四组双机、前后两组四机、最终八机的顺序执行；每一阶段全部通过且本轮进程已退出后再进入下一阶段。多机分组、空闲门禁和统一放行仍由调度器负责。

每个参与节点启动下面命令，`NODE_RANK` 取 `0..NNODES-1`；所有节点的 `RUN_ID`、`MASTER`、端口、配置必须一致。结果目录在每台主机上必须是全新目录。两机和四机短测使用 `--warmup 1 --iterations 2`，八机正式采样使用默认的预热 3 次、正式 20 次。启动器默认关闭 profiler，汇总 kernel 分布时必须显式开启。

```bash
NNODES=8
NODE_RANK=0
MASTER=rank0-host-address
RUN_ID=clock-ab-unique-run

"$PYTHON" scripts/clock_ab/run_node.py \
  --nnodes "$NNODES" --node-rank "$NODE_RANK" --master "$MASTER" \
  --run-id "$RUN_ID" --output "$VALIDATION/results/$RUN_ID" \
  --cann-root "$CANN_ROOT" \
  --clock-site "$VALIDATION/clock/site" --backend-site "$VALIDATION/backend/site" \
  --hccl-npu-socket-port-range 31000-31127 --profile-kernels
```

`--hccl-npu-socket-port-range` 默认不覆盖环境；显式传入时仅设置本轮子进程的标准 `HCCL_NPU_SOCKET_PORT_RANGE`。它与 torchrun 的 `--port` 不同。本轮设备侧默认 16666 端口监听失败后，显式分配上述范围通过；设备监听者未查明，不能断言是某个进程占用。其他并发任务应由调度器分配不同范围。

启动器默认 900 秒超时，只收尾自己创建的进程组。各节点应由同一调度作业管理；一个节点失败后，调度器应取消同轮其余节点。`node-result.json` 的退出成功仅代表 worker 成功；还需检查所有 rank 的正确性、cleanup 和运行后资源归属，不能将其他任务占用判为本轮残留，也不能把未确认空闲写成全卡空闲。

## 分布和极差

把所有节点的原始 `rank-*.json` 复制到独立目录后，每个目录使用一次 `--rank-dir`，例如：

```bash
"$PYTHON" scripts/clock_ab/summarize.py \
  --rank-dir /path/to/node0-results --rank-dir /path/to/node1-results \
  --output /path/to/new-metrics.json
"$PYTHON" -m unittest discover -s scripts/clock_ab -p 'test_*.py'
```

汇总拒绝缺失/重复 rank、缺失轮次、不同轮次 ID、正确性或 cleanup 未通过的记录。分位数使用 `(n-1)*q` 线性插值；分别输出全部 rank×轮次样本、每轮 rank 间极差以及每轮最慢 rank 的分布。`pair` 先在同 rank 同轮将 dispatch+combine 求和，再统计；不能把两个独立最大值相加。kernel 耗时为主体与对应 epilogue 的 duration 之和；event 和完整 API 耗时独立保存。完整 API 包含两次默认 200 ms 放行提前量及校准同步，不能用 kernel 改善推断端到端加速。

固定输入：每 rank 4 token、hidden 5120、BF16、top-k 6、每 rank 6 专家；每 token 输入 10 KiB、每 rank 40 KiB。启用 expand、CPU sync、zero padding、expert alignment 256，不缓存 handle、不执行 FFN。参与卡为每主机 NPU 0–7。实际 AIV、CCU payload、Loop/MS/bank、实际对端/卡对/方向数、单向/双向并发口径均未采集，不能推导每对端带宽；`num_ai_cores` 是后端理论核数。

## 来源与验证边界

迁入来源为 CrossZoneScript 提交 `7c2806c274cd626af5b6fc85ee61b0a4374c3cc8`。A/B worker 仅移除个人后端路径默认值；profiler 解析、聚合、分位数模块及 Host patch 保持来源内容。独立 binding 与历史构建入口一致；构建器和节点启动器已将机器路径、历史回执依赖改为命令行参数，因此迁入后的入口需要在目标环境再次验证，不能将历史实机结果视为新入口已通过。

历史实机使用 CANN 9.3 weekly.20261202.01、Torch 2.13.0+cpu/torch_npu 2.13.0.rc1、每机 8 张 Ascend 950DT。固定时钟源码提交 `1f4270483ebff5553207bbd819223aee625cec85`；四组双机与两组四机通过，正式八机 `dispatch-ab-ep64-weekly93-20261205_121513` 的 64/64 rank 正确性和 cleanup 通过，每模式 1280 个正式样本。原控制器因运行后未确认全部设备空闲保留 FAIL；后续只读复核原始样本与本轮 PID 通过，无本轮残留进程。这里不改写原 FAIL，也不声称完整包或 FFN 已通过。
