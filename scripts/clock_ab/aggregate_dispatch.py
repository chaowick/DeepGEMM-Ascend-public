"""严格汇总 A/B 全部正式样本，以及每轮卡间极差；保留逐轮证据。"""
import math
import statistics

MODES = ('unaligned', 'aligned')


def describe(values):
    assert values and all(math.isfinite(v) and v >= 0 for v in values), 'invalid_timing_samples'
    lo, hi = min(values), max(values)
    return dict(min=lo, max=hi, range=hi - lo, median=statistics.median(values))


def aggregate_dispatch(ranks, world=64, iterations=20):
    assert len(ranks) == world and {r['rank'] for r in ranks} == set(range(world)), 'missing_or_duplicate_rank'
    reference = ranks[0]['context']
    assert reference['ep'] == world and reference['iterations'] == iterations and reference['profiler_enabled']
    tables = {mode: {} for mode in MODES}
    for rank in ranks:
        assert rank['world'] == world and rank['context'] == reference, 'rank_context_mismatch'
        assert rank['status'] == 'passed' and rank['correctness_passed'] and rank['cleanup_completed'], 'rank_not_passed'
        assert rank['backend_error_status_clear'], 'backend_error_status_not_clear'
        measured = [s for s in rank['samples'] if s['phase'] == 'measured']
        assert len(measured) == 2 * iterations, 'measured_count_mismatch'
        seen = set()
        for sample in measured:
            mode, index = sample['mode'], sample['iteration']
            assert mode in MODES and 0 <= index < iterations and (mode, index) not in seen, 'duplicate_or_invalid_iteration'
            seen.add((mode, index))
            assert sample['correctness_passed'], 'sample_correctness_failed'
            profile = sample['kernel_profile']
            assert profile['iteration'] == index and len(profile['kernels']) == 4
            ds, cs = profile['dispatch_kernel_us'], profile['combine_kernel_us']
            pair = profile['pair_kernel_sum_us']
            assert math.isclose(pair, ds + cs, rel_tol=1e-12), 'pair_sum_mismatch'
            values = dict(dispatch_kernel_us=ds, combine_kernel_us=cs, pair_kernel_sum_us=pair,
                dispatch_event_us=sample['dispatch']['operator_event_us'],
                combine_event_us=sample['combine']['operator_event_us'],
                pair_event_sum_us=sample['pair_operator_event_sum_us'],
                dispatch_complete_api_us=sample['dispatch']['host_complete_us'],
                combine_complete_api_us=sample['combine']['host_complete_us'],
                pair_complete_api_sum_us=sample['pair_host_complete_sum_us'])
            tables[mode][rank['rank'], index] = values
        assert seen == {(mode, i) for mode in MODES for i in range(iterations)}, 'missing_iteration'
    metrics, per_iteration = {}, {}
    for mode, table in tables.items():
        metrics[mode], per_iteration[mode] = {}, []
        for i in range(iterations):
            per_iteration[mode].append({key: describe([table[r, i][key] for r in range(world)])
                                        for key in next(iter(table.values()))})
        for key in next(iter(table.values())):
            metrics[mode][key] = dict(all_samples=describe([v[key] for v in table.values()]),
                across_rank_range_per_iteration=describe([row[key]['range'] for row in per_iteration[mode]]),
                across_rank_max_per_iteration=describe([row[key]['max'] for row in per_iteration[mode]]))
    return dict(context=reference, measured_pair_samples=world * iterations * 2,
                samples_per_mode=world * iterations, metrics=metrics, per_iteration=per_iteration,
                aggregation='all_rank_iteration_samples_and_per_iteration_rank_spread',
                num_ai_cores=sorted({r['num_ai_cores'] for r in ranks}),
                input_bytes_per_rank=sorted({r['input_bytes'] for r in ranks}),
                physical_domains=sorted({tuple(r['physical_domain']) for r in ranks}))
