"""独立实验后端：TileXR 校准、READY drift 模型与真实 Device tick 等待。"""
from contextlib import contextmanager
from dataclasses import replace
import ctypes
import json
import os
from pathlib import Path
import time


def corrected_cycle(model, cycle):
    delta = cycle - model.local_anchor
    return model.reference_anchor + delta + delta * model.rate_correction_q32 // (1 << 32)


class TileXRClockAlign:
    def __init__(self, group, lead_us, *, prefix, bridge, endpoint, output, period_ns):
        import torch
        from tilexr_clock import ClockModel, sleep_until_tick

        if not 1000 <= lead_us <= 10_000_000 or period_ns <= 0:
            raise ValueError('invalid clock lead or tick period')
        self.group, self.rank, self.world = group, group.rank(), group.size()
        self.lead_us, self.period_ns = lead_us, period_ns
        self.ClockModel, self.sleep_until_tick = ClockModel, sleep_until_tick
        self.probe = torch.empty(2, dtype=torch.int64, device='npu')
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        # TileXR 当前以这些环境项配置 native session；对外均由显式 CLI 传入。
        os.environ['TILEXR_COMM_ID'] = endpoint
        os.environ['TILEXR_INSTALL_PREFIX'] = str(prefix)
        diagnostics = next((Path(prefix) / d / 'libtilexr-diagnostics.so'
                            for d in ('lib64', 'lib')
                            if (Path(prefix) / d / 'libtilexr-diagnostics.so').is_file()), None)
        if diagnostics is None:
            raise FileNotFoundError('TileXR diagnostics library missing')
        os.environ['TILEXR_DIAGNOSTICS_LIB'] = str(diagnostics)
        os.environ['TILEXR_CLOCK_TRANSPORT'] = 'mte'
        os.environ['TILEXR_CLOCK_DRIFT_TRACK'] = '1'
        os.environ['TILEXR_CLOCK_DRIFT_WINDOW_US'] = '10000000'
        self.library = ctypes.CDLL(str(bridge))
        void = ctypes.c_void_p
        self.library.MegaMoETileXRCreate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
                                                    ctypes.POINTER(void), ctypes.POINTER(void)]
        self.library.MegaMoETileXRCalibrate.argtypes = [void, void, ctypes.c_int,
                                                       ctypes.POINTER(ctypes.c_uint64)]
        self.library.MegaMoETileXRDestroy.argtypes = [void, void]
        for name in ('Create', 'Calibrate', 'Destroy'):
            getattr(self.library, 'MegaMoETileXR' + name).restype = ctypes.c_int
        self.comm, self.detector = void(), void()
        self._check(self.library.MegaMoETileXRCreate(self.rank, self.world, os.fsencode(self.output),
                                                    ctypes.byref(self.comm), ctypes.byref(self.detector)), 'create')
        start = time.perf_counter()
        try:
            for _ in range(80):
                state, _, _, _ = self._calibrate()
                states = self._gather((state,))
                if all(row[0] == 2 for row in states):
                    break
                if any(row[0] in (3, 4) for row in states):
                    raise RuntimeError(f'TileXR model not READY: {states}')
                time.sleep(.5)
            else:
                raise RuntimeError('TileXR READY training exceeded 80 calibration calls')
            self.training_us = (time.perf_counter() - start) * 1e6
            (self.output / f'training_rank{self.rank}.json').write_text(json.dumps(
                dict(training_us=self.training_us, state=2, backend='tilexr', drift_window_us=10000000)) + '\n')
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _check(status, operation):
        if status:
            raise RuntimeError(f'TileXR {operation} failed: {status}')

    def _gather(self, values):
        import torch
        import torch.distributed as dist
        local = torch.tensor(values, dtype=torch.int64, device='npu')
        peers = torch.empty(self.world * len(values), dtype=local.dtype, device=local.device)
        dist.all_gather_into_tensor(peers, local, group=self.group)
        return peers.view(self.world, len(values)).cpu().tolist()

    def _calibrate(self):
        import torch
        result = (ctypes.c_uint64 * 4)()
        self._check(self.library.MegaMoETileXRCalibrate(self.detector,
                    torch.npu.current_stream().npu_stream, self.rank, result), 'calibrate')
        return list(result)

    @contextmanager
    def launch(self, operation):
        import torch
        import torch.distributed as dist
        from .. import _C
        info, wait, model = {}, None, None
        phase = 0

        def before_launch():
            nonlocal wait, model, phase
            if wait is not None:
                raise RuntimeError('one alignment context requires exactly one fused launch')
            start = time.perf_counter()
            torch.npu.current_stream().synchronize()
            dist.barrier(self.group)
            state, error, generation, frequency = self._calibrate()
            states = self._gather((state,))
            if any(row[0] != 2 for row in states):
                raise RuntimeError(f'{operation}: model not READY: {states}')
            model = self.ClockModel.from_detector(self.detector, self.rank)
            _C._clock_align_sleep_until(0, self.probe)
            local_cycle = int(self.probe[1].item())
            peers = self._gather((corrected_cycle(model, local_cycle),))
            tick_cycles = self.period_ns * frequency // 1_000_000_000
            target = ((peers[0][0] + self.lead_us * frequency // 1_000_000 + tick_cycles - 1)
                      // tick_cycles) * tick_cycles
            # 公共 epoch 平移：把相同绝对 deadline 放到 TileXR tick 网格上。
            # 原始 READY 模型的斜率不变，提交后仍校验实际 target 等于该 deadline。
            # 较宽的选择窗口避免 Host 提交差导致不同 rank 选择相邻 tick。
            selection_ns = (self.lead_us + 1_000_000) * 1000
            selection_cycles = selection_ns * frequency // 1_000_000_000
            phase = ((target + selection_cycles - 1) // selection_cycles) * selection_cycles - target
            wait_model = replace(model, reference_anchor=model.reference_anchor + phase)
            info.update(backend='tilexr', calibration_host_us=(time.perf_counter() - start) * 1e6,
                        error_bound_cycles=error, calibration_generation=generation,
                        tick_cycles=tick_cycles, reference_cycle=target,
                        selection_period_ns=selection_ns, epoch_shift_cycles=phase,
                        cycles_per_second=frequency, model=model.__dict__)
            # 保留在当前 stream 上的 Tensor，直到融合 task 与等待均完成。
            wait = self.sleep_until_tick(wait_model, period_ns=selection_ns, guard_ns=0)

        yield info, before_launch
        if wait is None:
            raise RuntimeError('clock callback was not called')
        status, target, entered, released = wait.cpu().tolist()
        target -= phase
        entry_ref, release_ref = corrected_cycle(model, entered), corrected_cycle(model, released)
        observed = self._gather((status, target, entry_ref, release_ref))
        if any(row[0] != 0 or not row[2] < row[1] <= row[3] for row in observed):
            raise RuntimeError(f'{operation}: invalid TileXR wait or missed deadline')
        if any(row[1] != info['reference_cycle'] for row in observed):
            raise RuntimeError(f'{operation}: TileXR selected a different tick than the shared deadline')
        info.update(reference_cycle=target, release_cycle=release_ref,
                    offset_cycles=release_ref - released,
                    release_skew_cycles=max(row[3] for row in observed) - min(row[3] for row in observed),
                    wait_us=(released - entered) * 1e6 / model.cycles_per_second)

    def close(self):
        if self.comm.value or self.detector.value:
            self._check(self.library.MegaMoETileXRDestroy(self.comm, self.detector), 'destroy')
            self.comm.value = self.detector.value = None
