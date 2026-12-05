"""全部样本与同轮 rank 极差分开统计；分位数使用线性插值。"""
import math
import statistics


def distribution(values):
    rows = sorted(values)
    assert rows and all(math.isfinite(x) and x >= 0 for x in rows), 'invalid_distribution_samples'
    def percentile(q):
        index = (len(rows) - 1) * q
        low = int(index)
        high = min(low + 1, len(rows) - 1)
        return rows[low] + (rows[high] - rows[low]) * (index - low)
    result = dict(count=len(rows), min=rows[0], max=rows[-1], range=rows[-1]-rows[0],
                  mean=statistics.fmean(rows), std_population=statistics.pstdev(rows))
    result.update({'p' + str(q):percentile(q/100) for q in (5, 25, 50, 75, 90, 95, 99)})
    return result


def summarize_distributions(ranks, reference):
    world, iterations = reference['context']['ep'], reference['context']['iterations']
    assert len(ranks) == world and {r['rank'] for r in ranks} == set(range(world))
    tables = {mode:{} for mode in ('unaligned', 'aligned')}
    for rank in ranks:
        for row in rank['samples']:
            if row['phase'] != 'measured':
                continue
            profile = row['kernel_profile']
            tables[row['mode']][rank['rank'], row['iteration']] = dict(
                dispatch_kernel_us=profile['dispatch_kernel_us'], combine_kernel_us=profile['combine_kernel_us'],
                pair_kernel_sum_us=profile['pair_kernel_sum_us'],
                dispatch_event_us=row['dispatch']['operator_event_us'], combine_event_us=row['combine']['operator_event_us'],
                pair_event_sum_us=row['pair_operator_event_sum_us'],
                dispatch_complete_api_us=row['dispatch']['host_complete_us'], combine_complete_api_us=row['combine']['host_complete_us'],
                pair_complete_api_sum_us=row['pair_host_complete_sum_us'])
    result = {}
    for mode, table in tables.items():
        assert set(table) == {(rank,i) for rank in range(world) for i in range(iterations)}
        result[mode] = {}
        for key in next(iter(table.values())):
            summary = distribution([row[key] for row in table.values()])
            original = reference['metrics'][mode][key]['all_samples']
            assert all(math.isclose(summary[k], original[k], rel_tol=1e-12) for k in ('min','max','range'))
            assert math.isclose(summary['p50'], original['median'], rel_tol=1e-12)
            spreads = [max(table[rank,i][key] for rank in range(world)) - min(table[rank,i][key] for rank in range(world))
                       for i in range(iterations)]
            result[mode][key] = dict(all_samples=summary, across_rank_range_per_iteration=distribution(spreads),
                across_rank_max_per_iteration=distribution([max(table[rank,i][key] for rank in range(world)) for i in range(iterations)]))
    return result
