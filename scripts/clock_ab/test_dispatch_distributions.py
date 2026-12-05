"""分位数插值、全部样本极差和同轮卡间极差的独立验证。"""
import unittest
from aggregate_dispatch import aggregate_dispatch
from dispatch_distributions import distribution, summarize_distributions
from test_aggregate_dispatch import fixture


class DispatchDistributionsTest(unittest.TestCase):
    def test_linear_percentiles_and_full_range(self):
        row = distribution([30, 0, 20, 10])
        self.assertEqual(row['range'], 30)
        self.assertEqual(row['p25'], 7.5)
        self.assertEqual(row['p50'], 15)
        self.assertAlmostEqual(row['p95'], 28.5)

    def test_single_sample_and_invalid_input(self):
        self.assertEqual(distribution([7])['p99'], 7)
        for values in ([], [float('nan')], [-1]):
            with self.assertRaises(AssertionError):
                distribution(values)

    def test_paired_sum_distribution_and_within_iteration_range(self):
        ranks = fixture()
        row = summarize_distributions(ranks, aggregate_dispatch(ranks, 2, 2))['aligned']['pair_kernel_sum_us']
        self.assertEqual(row['all_samples']['range'], 17)
        self.assertEqual(row['all_samples']['p50'], 8.5)
        self.assertEqual(row['across_rank_range_per_iteration']['max'], 10)


if __name__ == '__main__':
    unittest.main()
