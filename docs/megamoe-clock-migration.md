# 原 PR1 的 MegaMoE 时钟对齐迁移

将 [原 PR1](https://gitcode.com/Yancy_/exp/pull/1) 的 DeepEP 设备时钟校准、定时放行、trace 时间映射及 A/B 工具迁入 `megamoe-ep64-timer` 分支。来源提交为 `1f4270483ebff5553207bbd819223aee625cec85` 和 `30a040040691e83af2c2bc10c091c70a174eef93`；迁移基线为 `eb10529`。不包含已暂停的 TileXR 时钟实现。

## 实际入口和开关

`scripts/pull_and_run_megamoe_ep64.sh` → `scripts/run_megamoe_ep64.py` → `tests/test_mega_moe.py`。

| 参数 | 默认值 | 行为 |
| --- | --- | --- |
| `--clock` | `0` | `1` 时独立开启校准和定时放行，与 timer 无关 |
| `--timer` | `0` | 保留原打点：`1` 时十轮预热后导出第十一轮 trace |
| `--clock-lead-us` | `200000` | 各 rank 提交操作的提前量，单位 us |
| `--measure-timer` | 关闭 | 在 `--timer 1` 时额外采集三十轮 timer-on kernel 样本，以比较打点开销 |
| `--output-root` | 当前目录 | 保存主控日志和收集结果；容器测试应指定宿主机映射目录 |
| `--worker-container` | 不使用 Docker | 指定远端 worker 已存在的容器；node 0 应已位于该容器内，构建产物同步、导入、启动、清理和结果收集均走容器路径 |

`--clock 1` 覆盖 correctness 主调用、性能采样、十轮 timer 预热及正式 trace；DeepEP baseline 的 dispatch/combine 也分别包在校准上下文内。干运行编译不执行时钟 collective。每次真实调用前在当前 NPU stream 上校准并等待共同 deadline；调用后通过该 stream 的同步拷贝完成放行记录检查，随后导出 trace。生产 `fp8_fp4_mega_moe` API 不隐式启用该功能。

## 四组对比

仅在用户指定的绿区八机 `deepep_test` 容器环境运行。先确认 SSH、八台容器、空闲卡、CANN 和依赖一致，以及所有参与节点的源码和结果目录均映射到宿主机。源码固定到本 PR 的同一提交，不混用容器外旧包。以下命令在 node 0 的容器内 Bash 执行，路径替换为实际 bind mount：

```bash
for clock in 0 1; do
  bash scripts/pull_and_run_megamoe_ep64.sh --clock "$clock" --timer 0 --worker-container deepep_test \
    --output-root /path/to/host-mapped/results
  bash scripts/pull_and_run_megamoe_ep64.sh --clock "$clock" --timer 1 --measure-timer --worker-container deepep_test \
    --output-root /path/to/host-mapped/results
done
```

四组保持相同 BS32/64/128/256/512/1024、H5120、I2304、384 专家、TopK6、shared1、balanced 路由、low-latency 和每组每 rank 三十轮正式 kernel 样本。保留原始逐 rank CSV、timer JSON、节点日志及配置。容器内生成的源码快照位于仓库 `.megamoe-runs`，该仓库本身也应位于宿主映射下。

`kernel_distributions.json` 分别输出全部 rank×轮次耗时分布、每轮 rank 间 `max-min` 极差，以及每轮最慢 rank 的分布；分位数使用 `(n-1)*q` 线性插值。比较同一 timer 下 clock 开关的变化，以及同一 clock 下 timer 打点的变化。kernel 计时排除校准、提前等待和控制通信，不代表完整 API 端到端开销。clock 关闭时不能直接用未校准的跨卡绝对 cycle 计算放行 skew；耗时极差仍可比较。

timer 开启且 clock 开启时，汇总还检查所有 rank 的共同 reference 和放行元数据。模型校正后的 trace 不构成独立物理精度证明。

## 验证状态

固定提交 `511e661` 的完整原生包在绿区八机容器构建/同步并通过导入；四组实机正式验证均退出 0，每组每档 64×30 样本，前后64卡空闲且无本轮残留进程。本地24项CPU测试通过。完整分布、极差、timer开销和未定位长尾见[四组实测报告](megamoe-clock-results.md)。原 PR1 历史结果与本次实测分别记录。

绿区映射为宿主 `/var/tmp/deepep-test-20261203` → 容器 `/deepep-test`。容器内 SSH 默认落到宿主机，因此容器测试必须显式传入 `--worker-container deepep_test`。
