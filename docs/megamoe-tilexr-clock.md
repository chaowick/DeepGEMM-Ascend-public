# MegaMoE 的 TileXR 时钟同步对照实验

此实验位于 `codex/megamoe-tilexr-clock-sync`，从 PR #4 的 `c548490` 分出，不改动 PR #4。
融合 kernel、原生 v3 timer、PMU 计时实现不变，不接入 Recorder。

[64p 实测结果与 PR4 对照](megamoe-tilexr-clock-results.md)包含完整分布、开销及恢复记录。

## 后端与接口

- `--clock-align 0`：关闭对齐。
- `--clock-align 1 --clock-backend native`：PR #4 的 mailbox 校准与绝对 cycle 等待。
- `--clock-align 1 --clock-backend tilexr`：真实 `TileXRClockSynchronize`、READY drift 模型与 `tilexr_clock.sleep_until_tick`。

TileXR 依赖固定源码 `LingquLab/TileXR@1e2e9f56c201e9f7801a3aaff7453537b577f30c`，
通过外部安装前缀加载，不复制 SDK 或设备实现到 DeepGEMM 仓库。桥接层仅调用公开 API，
使用独立 memory-domain communicator 和 MTE clock 传输，与 MegaMoE 的 UBMEM communicator 分离。

TileXR 的 tick 接口需要 READY 模型。初始化按标准流程训练约 10 秒，
每次融合 launch 前重新执行校准、查询可用模型。模型保留 TileXR 的 drift 校正；
因此比较的是两条实际对齐路径，不能把差异全部归因于 sleep kernel。

两后端都在 JIT 完成后、融合 kernel 提交前排队等待，默认预留 200000 μs，公共 deadline 对齐到 1 ms 网格。
TileXR tick 在设备端选取：适配层对各 rank 的 READY 模型做相同 epoch 平移，
把公共 deadline 放到较宽 tick 网格的下一个 tick，保持模型斜率不变；guard 为 0。
结果换回原 rank0 epoch 后必须与公共 deadline 完全一致。这样消除 Host 提交差导致的跨 tick，
并与 native 使用相同的实际 deadline；这不是“各 rank 自主选择下一个 1 ms tick”的测试。
所用模型、epoch 平移、选择周期及实际 target 均写入逐轮 JSON，便于审核。

## 运行

在各容器安装相同的固定 TileXR 版本，并把其 `integrations/clock_torch` 加入 Python 路径。
先构建桥接库（加载现有 CANN 环境）：

```bash
bash scripts/build_tilexr_clock_bridge.sh /absolute/tilexr-install /absolute/libmegamoe-tilexr-clock.so
bash scripts/pull_and_run_megamoe_ep64.sh --revision <完整候选SHA> \
  --timer 1 --measure-timer --clock-align 1 --clock-backend tilexr \
  --tilexr-prefix /absolute/tilexr-install \
  --tilexr-bridge /absolute/libmegamoe-tilexr-clock.so \
  --tilexr-endpoint <node0-ip>:<独立端口> \
  --container deepep_test --env-file /absolute/test-env.sh \
  --output-dir /absolute/persistent-results
```

所有路径必须在宿主及八机容器内可访问，日志和结果通过原有 bind mount 持久化。
`--clock-align` 默认关闭，`--clock-backend` 默认 native；不选 TileXR 时不加载其库。

## 统计与验收

EP64，六组 tokens/rank=32/64/128/256/512/1024，H=5120，I=2304，384 专家，top6。
原生 timer 固定开启，外部 fast PMU 只取完整融合 `mega_moe_impl` task，包含 timer 尾部 flush，
不包含校准、Host gather 和 sleep。每组 10 轮采样预热、30 轮正式；对照采用重复交错顺序。

每轮跨 rank 耗时极差为 `max_rank(duration)-min_rank(duration)`；不能把不同轮的最大最小混算。
同时输出每轮最慢 rank 总耗时、全 rank 样本分布，各自的 min/max/P50/P95（μs）。
以相同配置的 native 重跑数据为主要对照，并列 PR #4 历史 `c548490` 数据。
输出总耗时和极差的绝对变化与百分比、校准 Host 开销和 Device 等待时间。

每轮要求 64 rank 同 reference、等待状态成功、入场早于 deadline、放行不早于 deadline；
确认 v3 trace 完整，并分别记录测试主体 exit、运行后设备占用及本任务残留进程。
占用状态未知时不启动测试，不清理其他任务。当前文档不宣称绿区验证已通过。
