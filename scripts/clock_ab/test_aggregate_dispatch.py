"""极值配对和不完整采样的回归检查。"""
import copy
import unittest
from aggregate_dispatch import aggregate_dispatch


def fixture():
    result = []
    for rank in range(2):
        rows = []
        for mode in ('unaligned', 'aligned'):
            for i in range(2):
                ds = [[1, 3], [10, 2]][rank][i]
                cs = [[20, 1], [1, 4]][rank][i]
                rows.append(dict(mode=mode, phase='measured', iteration=i, correctness_passed=True,
                    dispatch=dict(operator_event_us=ds, host_complete_us=ds),
                    combine=dict(operator_event_us=cs, host_complete_us=cs),
                    pair_operator_event_sum_us=ds + cs, pair_host_complete_sum_us=ds + cs,
                    kernel_profile=dict(iteration=i, kernels=[{}] * 4, dispatch_kernel_us=ds,
                                        combine_kernel_us=cs, pair_kernel_sum_us=ds + cs)))
        result.append(dict(rank=rank, world=2, context=dict(ep=2, iterations=2, profiler_enabled=True),
            status='passed', correctness_passed=True, cleanup_completed=True, backend_error_status_clear=True,
            samples=rows, num_ai_cores=24, input_bytes=40960, physical_domain=[2, 1]))
    return result


class AggregationTest(unittest.TestCase):
    def test_extrema_are_paired(self):
        summary = aggregate_dispatch(fixture(), 2, 2)
        pair = summary['metrics']['unaligned']['pair_kernel_sum_us']
        self.assertEqual(pair['all_samples'], dict(min=4, max=21, range=17, median=8.5))
        self.assertEqual(pair['across_rank_range_per_iteration']['max'], 10)

    def test_missing_rank(self):
        with self.assertRaisesRegex(AssertionError, 'rank'):
            aggregate_dispatch(fixture()[:1], 2, 2)

    def test_duplicate_iteration(self):
        rows = copy.deepcopy(fixture())
        rows[1]['samples'][1]['iteration'] = 0
        with self.assertRaisesRegex(AssertionError, 'iteration'):
            aggregate_dispatch(rows, 2, 2)


if __name__ == '__main__':
    unittest.main()
