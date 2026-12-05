import ast
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory


TIMER_MODULE = Path(__file__).resolve().parents[1] / 'deep_gemm' / 'mega' / 'timer.py'
spec = importlib.util.spec_from_file_location('megamoe_timer', TIMER_MODULE)
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


class Raw:
    """Sparse stand-in for the full device tensor."""

    def __init__(self):
        self.data = {}
        for lane in range(timer.N_CORE_COUNT):
            base = lane * timer.COUNTERS_PER_CORE
            self.data.update({
                base: 1000,
                base + 1: 6000,
                base + timer.VERSION_OFFSET: timer.TIMER_PROTOCOL_VERSION,
            })

    def __len__(self):
        return timer.TOTAL_BUFFER_SIZE

    def __getitem__(self, index):
        return self.data.get(index, 0)

    def event(self, lane, family, start, end, count=1):
        event_type = timer.DYNAMIC_NAMES.index(family)
        count_idx = timer.N_TIMING_COUNTER + lane * timer.DYNAMIC_ITER_PER_CORE + event_type
        self.data[count_idx] = count
        offset = lane * timer.COUNTERS_PER_CORE + (len(timer.FIXED_NAMES) + event_type * timer.MAX_DYNAMIC_ITER) * 2
        self.data[offset], self.data[offset + 1] = start, end


class TimerTests(unittest.TestCase):
    def test_aligned_trace_uses_rank_zero_time_and_preserves_raw_csv(self):
        reference = Raw()
        peer = Raw()
        for lane in range(timer.N_CORE_COUNT):
            base = lane * timer.COUNTERS_PER_CORE
            peer.data[base] += 400
            peer.data[base + 1] += 400
        with TemporaryDirectory() as directory:
            for rank, raw, offset in ((0, reference, 0), (1, peer, -400)):
                alignment = dict(reference_cycle=900, offset_cycles=offset)
                timer.export_trace(raw, directory, rank, clock_alignment=alignment)
                stem = Path(directory) / f'rank{rank:04d}_timer'
                trace = json.loads(stem.with_suffix('.json').read_text())
                self.assertEqual(trace['metadata']['clock_alignment'], alignment)
                event = next(event for event in trace['traceEvents'] if event['ph'] == 'X')
                self.assertEqual((event['ts'], event['dur']), (0.1, 5.0))
                with stem.with_suffix('.csv').open(newline='') as stream:
                    self.assertEqual(int(next(csv.DictReader(stream))['start_cycle']), 1000 - offset)

    def test_clock_offset_uses_lowest_round_trip_and_detects_timeout(self):
        source = TIMER_MODULE.with_name('clock_align.py').read_text(encoding='utf-8')
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'estimate_offset')
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'estimate_offset', 'exec'), scope)
        estimate_offset = scope['estimate_offset']
        rows = [(1000, 970, 980, 1060), (1100, 1056, 1060, 1117), (0, 0, 0, 0), (1200, 1177, 1182, 1259)]
        self.assertEqual(estimate_offset(rows), (-50, 7))
        self.assertIsNone(estimate_offset(rows[:3]))
        self.assertIsNone(estimate_offset([rows[2], rows[0], rows[2], rows[1]]))

    def test_flash_ep64_simulation_routes_balance_across_ep8(self):
        # Load just the pure routing function; the benchmark module imports torch_npu.
        source = Path(__file__).with_name('test_mega_moe.py').read_text(encoding='utf-8')
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'balanced_route_ids')
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'balanced_route_ids', 'exec'), scope)
        generate = scope['balanced_route_ids']
        for bs in (32, 64, 94, 128, 256, 512, 1024, 4096):
            with self.subTest(bs=bs):
                counts = Counter()
                for rank in range(8):
                    rows = generate(bs, 6, 48, 8, rank)
                    self.assertEqual(len(rows), bs)
                    self.assertTrue(all(len(set(row)) == len(row) == 6 for row in rows))
                    counts.update(expert for row in rows for expert in row)
                self.assertEqual(counts, Counter({expert: bs for expert in range(48)}))

    def test_export_preserves_lanes_ranges_and_event_kinds(self):
        raw = Raw()
        raw.event(0, 'AIC_SHARED_GMM1_ISSUE', 1500, 2000)
        raw.event(1, 'AIV_GMM1_PROLOGUE_ISSUE', 2000, 3200)
        raw.event(2, 'AIV_SHARED_GMM2_WAIT', 4500, 5000)
        with TemporaryDirectory() as directory:
            self.assertEqual(timer.export_trace(raw, directory, 12), 99)
            stem = Path(directory) / 'rank0012_timer'
            result = json.loads(stem.with_suffix('.json').read_text())
            self.assertEqual(result['metadata']['timer_protocol'], timer.TIMER_PROTOCOL_VERSION)
            by_name = {event['name']: event for event in result['traceEvents'] if event['ph'] == 'X'}
            wait = by_name['AIV_SHARED_GMM2_WAIT_0']
            self.assertEqual((wait['cat'], wait['tid'], wait['ts'], wait['dur']), ('native_wait', 2, 3.5, .5))
            self.assertEqual(by_name['AIC_SHARED_GMM1_ISSUE_0']['cat'], 'issue')
            with stem.with_suffix('.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertIn(('AIV0', '2000', '3200'),
                          {(r['lane'], r['start_cycle'], r['end_cycle']) for r in rows})

    def test_wrong_protocol_or_truncated_capture_is_rejected(self):
        raw = Raw()
        raw.data[timer.VERSION_OFFSET] = 2
        with self.assertRaisesRegex(ValueError, 'timer version'):
            timer.decode(raw)
        raw.data[timer.VERSION_OFFSET] = timer.TIMER_PROTOCOL_VERSION
        raw.event(2, 'AIV_DISPATCH_ISSUE', 1600, 1800, timer.MAX_DYNAMIC_ITER + 1)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            timer.decode(raw)
        with self.assertRaisesRegex(ValueError, 'int64 values'):
            timer.decode([])

    def test_wrong_lane_and_unpaired_events_are_rejected(self):
        raw = Raw()
        raw.event(0, 'AIV_DISPATCH_ISSUE', 1600, 1800)
        with self.assertRaisesRegex(ValueError, 'unexpected event'):
            timer.decode(raw)
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_ISSUE', 1600, 0)
        with self.assertRaisesRegex(ValueError, 'invalid .* range'):
            timer.decode(raw)


if __name__ == '__main__':
    unittest.main()
