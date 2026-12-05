"""在一个已分配且已确认空闲的 Linux 节点运行时钟 A/B；每台参与主机各启动一次。"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import sys

from runtime import cann_command, run_owned

HERE = Path(__file__).resolve().parent


def port_range(value):
    if not re.fullmatch(r'[0-9]+-[0-9]+', value):
        raise argparse.ArgumentTypeError('端口范围格式为 31000-31127')
    low, high = map(int, value.split('-'))
    if not 1024 <= low <= high <= 65535:
        raise argparse.ArgumentTypeError('要求 1024 <= 起始端口 <= 结束端口 <= 65535')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nnodes', type=int, required=True, choices=(1, 2, 4, 8), help='主机数量，无默认值')
    parser.add_argument('--node-rank', type=int, required=True, help='从 0 开始的节点序号，无默认值')
    parser.add_argument('--master', required=True, help='rank 0 主机地址，无默认值')
    parser.add_argument('--port', type=int, default=29796, help='torchrun rendezvous 端口，默认 29796')
    parser.add_argument('--run-id', required=True, help='所有节点一致的唯一轮次 ID，无默认值')
    parser.add_argument('--output', type=Path, required=True, help='本节点全新结果目录，无默认值；拒绝覆盖')
    parser.add_argument('--cann-root', type=Path, required=True, help='CANN 9.3 根目录，无默认值')
    parser.add_argument('--clock-site', type=Path, required=True, help='独立时钟包 site 目录，无默认值')
    parser.add_argument('--backend-site', type=Path, required=True, help='DeepEP 兼容后端 site 目录，无默认值')
    parser.add_argument('--toolchain-root', type=Path, help='可选 GCC13 Conda 工具链目录，默认沿用已配置环境')
    parser.add_argument('--hccl-npu-socket-port-range', type=port_range,
                        help='仅覆盖本轮子进程的 HCCL NPU 端口范围；默认不覆盖')
    parser.add_argument('--warmup', type=int, default=3, help='每模式预热次数，默认 3；双机/四机 smoke 可显式设为 1')
    parser.add_argument('--iterations', type=int, default=20, help='每模式正式次数，默认 20；smoke 可显式设为 2')
    parser.add_argument('--lead-us', type=int, default=200000, help='放行提前量 us，默认 200000')
    parser.add_argument('--profile-kernels', action='store_true', help='采集逐任务 profiler CSV，默认关闭；分布汇总要求开启')
    parser.add_argument('--execution-timeout', type=int, default=900, help='本轮 torchrun 上限秒数，默认 900')
    args = parser.parse_args()
    assert 0 <= args.node_rank < args.nnodes and 1024 <= args.port <= 65535
    assert re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id), 'invalid_run_id'
    assert args.iterations > 0 and args.warmup >= 0 and args.execution_timeout > 0
    assert 1_000 <= args.lead_us <= 10_000_000
    output = args.output.resolve()
    assert not output.exists(), 'output_already_exists'
    clock, backend, cann = (p.resolve() for p in (args.clock_site, args.backend_site, args.cann_root))
    assert (clock / 'exp_clock_pr1').is_dir() and (backend / 'deep_ep').is_dir(), 'missing_built_packages'
    overrides = dict(PYTHONPATH=str(backend) + ':' + str(clock),
                     DG_JIT_CACHE_DIR=str(clock.parent / 'jit-cache'),
                     EP_JIT_CACHE_DIR=str(backend.parent / 'jit-cache'))
    if args.toolchain_root:
        tool = args.toolchain_root.resolve()
        overrides['LD_LIBRARY_PATH'] = ':'.join([str(tool / 'lib'), str(Path(sys.prefix) / 'lib'), str(cann / 'lib64'),
            '/usr/lib64', '/usr/local/Ascend/driver/lib64/driver', '/usr/local/Ascend/driver/lib64/common'])
        overrides['CPLUS_INCLUDE_PATH'] = str(tool / 'include')
        overrides['PATH'] = str(tool / 'bin') + ':' + str(Path(sys.executable).parent) + ':' + os.environ['PATH']
    if args.hccl_npu_socket_port_range is not None:
        overrides['HCCL_NPU_SOCKET_PORT_RANGE'] = args.hccl_npu_socket_port_range
    command = [sys.executable, '-B', '-m', 'torch.distributed.run', '--nnodes=' + str(args.nnodes),
               '--nproc-per-node=8', '--node-rank=' + str(args.node_rank), '--master-addr=' + args.master,
               '--master-port=' + str(args.port), '--max-restarts=0', '--rdzv-conf=timeout=60',
               str(HERE / 'dispatch_ab_bench.py'), '--run-id', args.run_id, '--output', str(output),
               '--backend-site', str(backend), '--expected-runtime-root', str(cann),
               '--warmup', str(args.warmup), '--iterations', str(args.iterations), '--lead-us', str(args.lead_us)]
    if args.nnodes == 2:
        command.append('--allow-ep16')
    elif args.nnodes == 4:
        command.append('--allow-ep32')
    if args.profile_kernels:
        command.append('--profile-kernels')
    command = cann_command(command, cann, overrides)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: sys.exit(128 + signum))
    output.mkdir(parents=True)
    report = dict(status='failed', run_id=args.run_id, node_rank=args.node_rank,
                  hccl_npu_socket_port_range=args.hccl_npu_socket_port_range)
    try:
        code = run_owned(command, cwd=HERE, timeout=args.execution_timeout)
        report.update(torchrun_exit_code=code, status='passed' if code == 0 else 'failed')
    finally:
        (output / 'node-result.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    raise SystemExit(code)


if __name__ == '__main__':
    main()
