"""从同轮各 rank 的原始 PMU 样本比较关闭对齐、native 和 TileXR；输出 μs 与变化比例。"""
import argparse
import csv
import json
from pathlib import Path

from run_megamoe_ep64 import distribution, summarize_rank_samples


def collect(runs, ranks):
    by_shape = {}
    for run in runs:
        config = json.loads((run / 'config.json').read_text())
        if len(config['hosts']) * config['num_processes'] != ranks or config['timer'] != 1:
            raise ValueError(f'Expected EP{ranks} and native timer=1: {run}')
        for case, bs in enumerate(config['num_tokens'], 1):
            item = by_shape.setdefault(bs, dict(rank_samples=[[] for _ in range(ranks)],
                calibration_host_us=[], wait_us=[], release_skew_us=[], error_bound_us=[],
                training_us=[]))
            references = None
            for rank in range(ranks):
                node = run / f'node{rank // config["num_processes"]:02d}'
                directory = node / f'case{case:03d}_bs{bs}_shared1'
                with (directory / f'rank{rank:04d}_msprof.csv').open(newline='') as sample_file:
                    rows = list(csv.DictReader(sample_file))
                if [int(row['iteration']) for row in rows] != list(range(1, 31)):
                    raise ValueError(f'Expected 30 ordered PMU samples: {directory}, rank {rank}')
                item['rank_samples'][rank].extend(float(row['duration_us']) for row in rows)
                clocks = json.loads((directory / f'rank{rank:04d}_clock_samples.json').read_text())
                if clocks['clock_align'] != bool(config['clock_align']) or clocks['timer'] != 1:
                    raise ValueError(f'Clock sample mode mismatch: {directory}, rank {rank}')
                samples = clocks['samples']
                if len(samples) != 30:
                    raise ValueError('Expected 30 clock records per rank')
                if config['clock_align']:
                    local = [s['reference_cycle'] for s in samples]
                    if references is not None and local != references:
                        raise ValueError(f'Cross-rank reference mismatch: {directory}, rank {rank}')
                    references = local
                    for s in samples:
                        frequency = s.get('cycles_per_second', 1_000_000_000)
                        if s['release_cycle'] < s['reference_cycle']:
                            raise ValueError('Early release')
                        item['calibration_host_us'].append(s['calibration_host_us'])
                        item['wait_us'].append(s['wait_us'])
                        item['error_bound_us'].append(s['error_bound_cycles'] * 1e6 / frequency)
                        if rank == 0:
                            item['release_skew_us'].append(s['release_skew_cycles'] * 1e6 / frequency)
                training = node / 'tilexr-calibration' / f'training_rank{rank}.json'
                if training.exists():
                    item['training_us'].append(json.loads(training.read_text())['training_us'])
    result = {}
    for bs, item in by_shape.items():
        summary = summarize_rank_samples(item.pop('rank_samples'))
        summary['all_rank_task_us'] = summary['all_rank_duration_us']
        result[bs] = {key: summary[key] for key in ('slowest_rank_us', 'all_rank_task_us', 'rank_range_us')}
        result[bs]['rounds'] = len(summary['iterations'])
        for key, values in item.items():
            if values:
                result[bs][key] = distribution(values)
    return result


def compare(reference, candidate):
    result = {}
    for metric in ('slowest_rank_us', 'all_rank_task_us', 'rank_range_us'):
        result[metric] = {}
        for statistic in ('min', 'max', 'p50', 'p95'):
            before, after = reference[metric][statistic], candidate[metric][statistic]
            result[metric][statistic] = dict(change_us=after-before,
                change_percent=(after-before)/before*100 if before else None,
                reduction_us=before-after,
                reduction_percent=(before-after)/before*100 if before else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True,
                        help='重复传 mode=/absolute/run，mode 为 off/native/tilexr')
    parser.add_argument('--ranks', type=int, default=64)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--historical', type=Path, help='PR4 c548490 的 native-timer-clock-comparison.json')
    args = parser.parse_args()
    runs = {mode: [] for mode in ('off', 'native', 'tilexr')}
    identities = set()
    for value in args.run:
        mode, path = value.split('=', 1)
        run = Path(path)
        config = json.loads((run / 'config.json').read_text())
        actual = config.get('clock_backend', 'native') if config['clock_align'] else 'off'
        if mode not in runs or mode != actual:
            raise ValueError(f'Run mode does not match config: {value}')
        sync = json.loads((run / 'code_sync.json').read_text())
        identity = (sync['commit'], tuple(config['hosts']), config['num_processes'],
                    tuple(config['num_tokens']), config['routing'], config['clock_align_lead_us'],
                    config.get('clock_tick_period_ns', 1000000))
        identities.add(identity)
        runs[mode].append(run)
    if len(identities) != 1 or any(len(v) != 2 for v in runs.values()):
        raise ValueError('Expected two runs per mode at the same SHA, hosts, shapes and timing settings')
    modes = {mode: collect(paths, args.ranks) for mode, paths in runs.items()}
    historical = None
    if args.historical:
        historical = json.loads(args.historical.read_text())
        if historical['sha'] != 'c5484903db8aba134192c337a76f3b5457337925' or historical['ep'] != args.ranks:
            raise ValueError('Historical comparison must be the fixed PR4 revision at the same EP size')
        historical_rows = {r['tokens_per_rank']: r for r in historical['rows']}
    rows = []
    for bs in modes['off']:
        row = dict(tokens_per_rank=bs, total_bs=bs*args.ranks,
                   **{mode: values[bs] for mode, values in modes.items()})
        if any(row[mode]['rounds'] != 60 for mode in runs):
            raise ValueError('Expected 60 measured rounds per mode')
        row['native_vs_off'] = compare(row['off'], row['native'])
        row['tilexr_vs_off'] = compare(row['off'], row['tilexr'])
        row['tilexr_vs_native'] = compare(row['native'], row['tilexr'])
        if historical is not None:
            old = historical_rows[bs]
            row['historical_native'] = old['clock_on']
            row['native_vs_historical_native'] = compare(old['clock_on'], row['native'])
            row['tilexr_vs_historical_native'] = compare(old['clock_on'], row['tilexr'])
        rows.append(row)
    result = dict(sha=next(iter(identities))[0], ep=args.ranks, unit='us', rows=rows,
                  definition='per-round cross-rank duration range = max(duration)-min(duration)',
                  runs={mode: list(map(str, paths)) for mode, paths in runs.items()})
    if historical is not None:
        result['historical_source'] = str(args.historical)
        result['historical_sha'] = historical['sha']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
