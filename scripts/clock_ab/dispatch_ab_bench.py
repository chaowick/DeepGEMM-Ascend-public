"""同一后端、输入和路由下比较无时钟对齐与有时钟对齐的 dispatch/combine。"""
import argparse
import ctypes
from contextlib import nullcontext
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import traceback
from dispatch_profile import read_kernel_samples


def loaded_runtime_libraries(expected_root):
    runtime_root = expected_root.resolve()
    libraries = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
        if line.split()[-1].startswith('/') and any(name in line.split()[-1]
            for name in ('libhcomm.so', 'libhccl.so', 'libhccl_fwk.so', 'libascendcl.so', 'libruntime.so', 'libopapi.so'))}
    outside = [name for name in libraries if not Path(name).resolve().is_relative_to(runtime_root)]
    assert libraries and not outside, 'unexpected_runtime_library_path_' + repr(sorted(outside)[:2])
    assert all(any(Path(name).name == required for name in libraries)
               for required in ('libhcomm.so', 'libhccl.so', 'libruntime.so')), 'required_runtime_library_not_loaded'
    return [dict(path=name, sha256=hashlib.sha256(Path(name).read_bytes()).hexdigest()) for name in sorted(libraries)]


def balanced_routes(rank, world):
    assert world in (8, 16, 32, 64) and 0 <= rank < world
    return [[(r % world) * 6 + (r // world) % 6
             for r in range(rank * 24 + token * 6, rank * 24 + token * 6 + 6)] for token in range(4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True, help='唯一轮次 ID，无默认值')
    parser.add_argument('--output', type=Path, required=True, help='本节点结果目录')
    parser.add_argument('--warmup', type=int, default=3, help='每组预热次数，默认 3')
    parser.add_argument('--iterations', type=int, default=20, help='每组正式次数，默认 20')
    parser.add_argument('--lead-us', type=int, default=200000, help='对齐放行提前量，默认 200000 us')
    parser.add_argument('--expert-alignment', type=int, default=256, help='专家输出行对齐，默认 256，与 PR baseline 一致')
    parser.add_argument('--profile-kernels', action='store_true', help='采集逐任务 profiler CSV，默认关闭')
    parser.add_argument('--allow-ep16', action='store_true', help='显式允许两机 16 卡诊断；默认仅允许已有 8/64 卡用例')
    parser.add_argument('--allow-ep32', action='store_true', help='显式允许四机 32 卡诊断；默认仅允许已有 8/64 卡用例')
    parser.add_argument('--backend-site', type=Path, required=True,
                        help='预期的后端安装目录，无默认值')
    parser.add_argument('--expected-runtime-root', type=Path,
                        help='显式校验实际加载的 CANN 运行库目录，默认不做额外路径约束')
    parser.add_argument('--preload-opapi', action='store_true',
                        help='导入原生时钟扩展前加载指定运行库目录的 opapi，默认关闭，要求 --expected-runtime-root')
    args = parser.parse_args()
    assert args.iterations > 0 and args.warmup >= 0 and args.expert_alignment > 0
    assert not args.preload_opapi or args.expected_runtime_root is not None
    rank, local, world = (int(os.environ[name]) for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    assert (world in (8, 64) or (world == 16 and args.allow_ep16) or (world == 32 and args.allow_ep32)) and 0 <= local < 8
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / ('rank-' + str(rank) + '.json')
    assert not path.exists(), 'existing_rank_result_no_replay'
    result = dict(status='failed', rank=rank, pid=os.getpid(), world=world, local_rank=local, run_id=args.run_id,
        stage='import', samples=[], cleanup={}, correctness_passed=False,
        context=dict(total_bs=world * 4, ep=world, tokens_per_rank=4, hidden=5120,
                     experts=world * 6, topk=6, dtype='bfloat16', routing='balanced_distinct_rank',
                     expert_alignment=args.expert_alignment, do_expand=True, do_cpu_sync=True,
                     do_zero_padding=True, cached_handle=False, ffn_executed=False,
                     lead_us=args.lead_us, warmup=args.warmup, iterations=args.iterations,
                     profiler_enabled=args.profile_kernels))
    torch = dist = align = ep = reference_group = None
    initialized = selected = False

    def checkpoint():
        path.write_text(json.dumps(result), encoding='utf-8')

    def interrupted(signum, frame):
        raise InterruptedError('dispatch_benchmark_signal_' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        import torch
        import torch_npu
        if args.profile_kernels:
            import torch_npu.profiler
        import torch.distributed as dist
        import deep_ep
        if args.preload_opapi:
            opapi_handle = ctypes.CDLL(str(args.expected_runtime_root / 'lib64/libopapi.so'), mode=ctypes.RTLD_GLOBAL)
        from exp_clock_pr1 import _C
        from exp_clock_pr1.mega.clock_align import ClockAlign
        assert Path(deep_ep.__file__).resolve().parent.parent == args.backend_site.resolve(), 'unexpected_deepep_install'
        if args.expected_runtime_root is not None:
            result['loaded_runtime_libraries'] = loaded_runtime_libraries(args.expected_runtime_root)
            result['context']['expected_runtime_root'] = str(args.expected_runtime_root.resolve())
            checkpoint()
        torch.npu.set_device(local)
        selected = True
        result['stage'] = 'init_communication_groups'
        checkpoint()
        dist.init_process_group(backend='hccl', timeout=datetime.timedelta(seconds=120),
                                device_id=torch.device('npu', local))
        initialized = True
        group = dist.distributed_c10d._get_default_group()
        reference_group = dist.new_group(backend='hccl', timeout=datetime.timedelta(seconds=120))
        _C._clock_benchmark_device_cxx17()
        align = ClockAlign(group, args.lead_us)
        if args.expected_runtime_root is not None:
            result['loaded_runtime_libraries_before_ep_buffer'] = loaded_runtime_libraries(args.expected_runtime_root)
        result['stage'] = 'construct_ep_buffer'
        checkpoint()
        ep = deep_ep.EPBuffer(reference_group, num_max_tokens_per_rank=4, hidden=5120,
            num_topk=6, use_fp8_dispatch=False, allow_multiple_reduction=True,
            explicitly_destroy=True, use_huge1g_page=False, num_cpu_timeout_secs=60, num_gpu_timeout_secs=20)
        device = torch.device('npu', local)
        token_ids = torch.arange(4, dtype=torch.int32, device=device) + rank * 4
        columns = torch.arange(5120, dtype=torch.int32, device=device)
        x = ((token_ids[:, None] % 16) * 2 + columns[None, :] % 2).to(torch.bfloat16)
        expected = (x.float() * 6).to(torch.bfloat16)
        routes = balanced_routes(rank, world)
        topk = torch.tensor(routes, dtype=torch.int64, device=device)
        result.update(num_ai_cores=ep.get_theoretical_num_sms(world * 6, 6), input_bytes=x.numel() * x.element_size(),
                      backend_module=deep_ep.__file__, physical_domain=list(ep.get_physical_domain_size()))
        if args.expected_runtime_root is not None:
            result['loaded_runtime_libraries_after_init'] = loaded_runtime_libraries(args.expected_runtime_root)

        def invoke(operation, enabled, fn):
            started = time.perf_counter_ns()
            context = align.launch('AB ' + operation) if enabled else nullcontext()
            with context as info:
                begin = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                begin.record()
                output = fn()
                if output[-1].event is not None:
                    output[-1].current_stream_wait(release_handle=True)
                end.record()
            end.synchronize()
            metrics = dict(operator_event_us=float(begin.elapsed_time(end)) * 1000,
                           host_complete_us=(time.perf_counter_ns() - started) / 1000)
            if info is not None:
                metrics['clock_alignment'] = dict(info)
            return output, metrics

        def iteration(enabled, phase, index):
            recv, ds = invoke('dispatch', enabled, lambda: ep.dispatch(x, topk_idx=topk,
                num_experts=world * 6, expert_alignment=args.expert_alignment,
                do_cpu_sync=True, do_expand=True, do_zero_padding=True))
            recv_x, _, _, handle, _ = recv
            combined, cs = invoke('combine', enabled, lambda: ep.combine(recv_x, handle=handle))
            assert torch.equal(combined[0], expected), 'dispatch_combine_identity_mismatch'
            assert handle.num_unaligned_recv_tokens_per_expert.cpu().tolist() == [4] * 6, 'unexpected_expert_token_counts'
            row = dict(mode='aligned' if enabled else 'unaligned', phase=phase, iteration=index,
                       dispatch=ds, combine=cs, correctness_passed=True,
                       pair_operator_event_sum_us=ds['operator_event_us'] + cs['operator_event_us'],
                       pair_host_complete_sum_us=ds['host_complete_us'] + cs['host_complete_us'])
            result['samples'].append(row)

        # 通信与结果正确性先通过，再开始采样。短测参数与正式 EP64 明确区分。
        result['stage'] = 'smoke_dispatch_combine'
        checkpoint()
        for enabled in (False, True):
            iteration(enabled, 'smoke', 0)
        for enabled in (False, True):
            mode = 'aligned' if enabled else 'unaligned'
            result['stage'] = 'warmup_' + mode
            checkpoint()
            for index in range(args.warmup):
                iteration(enabled, 'warmup', index)
            dist.barrier(group)
            torch.npu.synchronize()
            result['stage'] = 'profile_' + mode
            checkpoint()
            if args.profile_kernels:
                profile_dir = args.output / ('profiler-rank' + str(rank) + '-' + mode)
                profile_dir.mkdir()
                old_work = os.environ.get('ASCEND_WORK_PATH')
                os.environ['ASCEND_WORK_PATH'] = str(profile_dir)
                try:
                    with torch_npu.profiler.profile(
                        activities=[torch_npu.profiler.ProfilerActivity.NPU],
                        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
                        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir)),
                        experimental_config=torch_npu.profiler._ExperimentalConfig(
                            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                            l2_cache=False, data_simplification=False)) as profiler:
                        dist.barrier(group)
                        torch.npu.synchronize()
                        for index in range(args.iterations):
                            iteration(enabled, 'measured', index)
                        torch.npu.synchronize()
                        profiler.step()
                    deadline = time.monotonic() + 60
                    while True:
                        files = sorted({p.resolve() for p in profile_dir.rglob('kernel_details.csv')})
                        if files:
                            break
                        assert time.monotonic() < deadline, 'profiler_csv_not_created'
                        time.sleep(0.5)
                    assert len(files) == 1, 'ambiguous_profiler_capture'
                    parsed = read_kernel_samples(files[0], args.iterations)
                    measured = [r for r in result['samples'] if r['mode'] == mode and r['phase'] == 'measured']
                    assert len(measured) == len(parsed)
                    for row, kernels in zip(measured, parsed):
                        assert row['iteration'] == kernels['iteration']
                        row['kernel_profile'] = kernels
                        row['kernel_csv'] = str(files[0])
                finally:
                    if old_work is None:
                        os.environ.pop('ASCEND_WORK_PATH', None)
                    else:
                        os.environ['ASCEND_WORK_PATH'] = old_work
            else:
                for index in range(args.iterations):
                    iteration(enabled, 'measured', index)
            checkpoint()
        assert ep.get_error_status() is None, 'backend_device_error_status_present'
        if args.expected_runtime_root is not None:
            result['loaded_runtime_libraries_after_test'] = loaded_runtime_libraries(args.expected_runtime_root)
        result.update(status='passed', stage='completed', correctness_passed=True, backend_error_status_clear=True)
    except BaseException as exc:
        result.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:600])
        traceback.print_exc()
    finally:
        if torch is not None and selected:
            try:
                torch.npu.synchronize()
                result['cleanup']['device_synchronized'] = True
            except BaseException as exc:
                result['cleanup']['synchronize_error'] = type(exc).__name__
        if ep is not None:
            try:
                ep.destroy()
                ep = None
                result['cleanup']['ep_buffer_destroyed'] = True
            except BaseException as exc:
                result['cleanup']['ep_destroy_error'] = type(exc).__name__
        try:
            align = None
            gc.collect()
            result['cleanup']['clock_lease_released'] = True
        except BaseException as exc:
            result['cleanup']['clock_release_error'] = type(exc).__name__
        if reference_group is not None:
            try:
                dist.destroy_process_group(reference_group)
                result['cleanup']['reference_group_destroyed'] = True
            except BaseException as exc:
                result['cleanup']['reference_group_error'] = type(exc).__name__
        if initialized:
            try:
                dist.destroy_process_group()
                result['cleanup']['default_group_destroyed'] = True
            except BaseException as exc:
                result['cleanup']['default_group_error'] = type(exc).__name__
        required = ('device_synchronized', 'ep_buffer_destroyed', 'clock_lease_released', 'reference_group_destroyed', 'default_group_destroyed')
        result['cleanup_completed'] = all(result['cleanup'].get(name) is True for name in required)
        if not result['cleanup_completed']:
            result['status'] = 'failed'
        checkpoint()
    print('DISPATCH_AB_RESULT ' + json.dumps({k: result[k] for k in ('rank', 'status', 'stage', 'cleanup_completed')}), flush=True)
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
