"""解析逐任务 kernel 记录，不用均值反推最大值或极差。"""
import csv
import math
from pathlib import Path

FAMILIES = ('dispatch_impl', 'dispatch_copy_epilogue_impl', 'combine_impl', 'combine_reduce_epilogue_impl')


def read_kernel_samples(path, iterations):
    grouped = {name: [] for name in FAMILIES}
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        assert 'Name' in columns and 'Duration(us)' in columns, 'unknown_kernel_csv_columns_' + repr(columns[:16])
        start_field = next((name for name in ('Start Time(us)', 'Start Time(ns)') if name in columns), None)
        assert start_field, 'missing_kernel_start_time_' + repr(columns[:16])
        divisor = 1000 if start_field.endswith('(ns)') else 1
        for row in reader:
            family = next((name for name in FAMILIES if name in row['Name']), None)
            if family is None:
                continue
            duration = float(row['Duration(us)'])
            start = float(row[start_field]) / divisor
            assert math.isfinite(duration) and duration > 0 and math.isfinite(start), 'invalid_kernel_timestamp'
            grouped[family].append(dict(name=row['Name'], start_us=start, duration_us=duration))
    for family, rows in grouped.items():
        rows.sort(key=lambda row: row['start_us'])
        assert len(rows) == iterations, 'kernel_count_mismatch_' + family + '_' + str(len(rows))
    result = []
    for index in range(iterations):
        dispatch = [grouped[name][index] for name in FAMILIES[:2]]
        combine = [grouped[name][index] for name in FAMILIES[2:]]
        assert dispatch[0]['start_us'] <= dispatch[1]['start_us'] < combine[0]['start_us'] <= combine[1]['start_us'], 'unexpected_kernel_order'
        ds, cs = sum(row['duration_us'] for row in dispatch), sum(row['duration_us'] for row in combine)
        result.append(dict(iteration=index, dispatch_kernel_us=ds, combine_kernel_us=cs,
                           pair_kernel_sum_us=ds + cs, kernels=dispatch + combine))
    return result
