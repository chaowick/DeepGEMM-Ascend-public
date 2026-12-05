"""从所有参与节点保存的 rank JSON 汇总 kernel/API 分布、极差和逐轮最大值。"""
import argparse
import json
from pathlib import Path

from aggregate_dispatch import aggregate_dispatch
from dispatch_distributions import summarize_distributions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank-dir', type=Path, action='append', required=True,
                        help='本轮节点结果目录，可重复指定；无默认值')
    parser.add_argument('--output', type=Path, required=True, help='全新汇总 JSON 文件，无默认值；拒绝覆盖')
    args = parser.parse_args()
    ranks = [json.loads(path.read_text(encoding='utf-8'))
             for folder in args.rank_dir for path in sorted(folder.glob('rank-*.json'))]
    assert ranks, 'no_rank_results'
    assert len({row['run_id'] for row in ranks}) == 1, 'mixed_run_ids'
    context = ranks[0]['context']
    result = aggregate_dispatch(ranks, context['ep'], context['iterations'])
    result.update(run_id=ranks[0]['run_id'], distribution=summarize_distributions(ranks, result),
                  quantile_method='linear_interpolation_at_(n-1)*q',
                  performance_scope=dict(input_bytes_per_token=10240, input_bytes_per_rank=40960,
                    ranks=context['ep'], npu_ids_per_host=list(range(8)),
                    actual_aiv_per_rank=None, ccu_payload_bytes=None, loop_ms_bank=None,
                    actual_peers_card_pairs_directions=None, concurrent_direction_mode=None,
                    per_peer_bandwidth=None, api_timing_includes_alignment_lead=True))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)


if __name__ == '__main__':
    main()
