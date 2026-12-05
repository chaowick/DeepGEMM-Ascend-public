"""检查逐任务统计保留极值，并拒绝缺失 kernel 的记录。"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from dispatch_profile import FAMILIES, read_kernel_samples


class ProfileTests(unittest.TestCase):
    def write(self, path, rows):
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(('Name', 'Start Time(us)', 'Duration(us)'))
            writer.writerows(rows)

    def rows(self):
        return [(name, i * 100 + k * 10, (k + 1) * (i + 1)) for i in range(2) for k, name in enumerate(FAMILIES)]

    def test_each_iteration_is_preserved(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'kernel_details.csv'
            self.write(path, self.rows())
            result = read_kernel_samples(path, 2)
            self.assertEqual([r['dispatch_kernel_us'] for r in result], [3, 6])
            self.assertEqual([r['combine_kernel_us'] for r in result], [7, 14])
            self.assertEqual([r['pair_kernel_sum_us'] for r in result], [10, 20])

    def test_missing_kernel_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'kernel_details.csv'
            self.write(path, self.rows()[:-1])
            with self.assertRaisesRegex(AssertionError, 'kernel_count_mismatch'):
                read_kernel_samples(path, 2)

    def test_duplicate_kernel_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'kernel_details.csv'
            self.write(path, self.rows() + self.rows()[:1])
            with self.assertRaisesRegex(AssertionError, 'kernel_count_mismatch'):
                read_kernel_samples(path, 2)


if __name__ == '__main__':
    unittest.main()
