import argparse
import csv
import os
import random
import re
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np

root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(root)

from data_loaders.generated.multivar import MyMultivarData
from utils.causal_simplex import PCM_simplex


def determine_condition(output, score_type, threshold):
    ratio_index = {'err': 2, 'corr': 5, 'r2': 8}[score_type]
    ratio = output[ratio_index]
    if 0.95 < ratio < 1.05:
        return 0
    if score_type == 'err':
        return int(ratio >= threshold)
    return int(ratio <= threshold)


def judge_pcm_direction(output, score_type, threshold):
    result_idx = determine_condition(output, score_type, threshold)
    conclusion = (
        '指定した条件変数は条件' if result_idx else '指定した条件変数は条件ではない'
    )
    return result_idx, conclusion


def find_target_files(data_folder, prefix):
    if not os.path.isdir(data_folder):
        raise FileNotFoundError(f'データディレクトリが見つかりません: {data_folder}')

    pattern = re.compile(rf'^{re.escape(prefix)}_(\d+)\.csv$')
    numbered_files = []

    for entry in os.listdir(data_folder):
        match = pattern.match(entry)
        if match:
            numbered_files.append((int(match.group(1)), os.path.splitext(entry)[0]))

    if numbered_files:
        numbered_files.sort(key=lambda item: item[0])
        return [name for _, name in numbered_files]

    single_csv = os.path.join(data_folder, f'{prefix}.csv')
    if os.path.isfile(single_csv):
        return [prefix]

    raise FileNotFoundError(
        f'{data_folder} 内に {prefix}_<番号>.csv または {prefix}.csv が見つかりません'
    )


parser = argparse.ArgumentParser(
    "Run PCM for specified or all variable pairs over numbered datasets and compute mean/std"
)
parser.add_argument('--data_dir', type=str, default='data_files/data/gen')
parser.add_argument('--causality_type', type=str, default='4V_Chain_CMC')
parser.add_argument('--seed', type=int, default=97, help='seed used to choose window start indices')
parser.add_argument('--L', type=int, default=1000, help='length of each input time-series window')
parser.add_argument('--repeats', type=int, default=5, help='number of random windows per dataset')
parser.add_argument('--noiseType', type=str, default='None')
parser.add_argument('--noiseInjectType', type=str, default='add')
parser.add_argument('--noiseLevel', type=float, default=1e-2)
parser.add_argument('--tau', type=int, default=1)
parser.add_argument('--emd', type=int, default=16)
parser.add_argument('--knn', type=int, default=10)
parser.add_argument('--score_type', choices=('err', 'corr', 'r2'), default='corr')
parser.add_argument('--pcm_thres', type=float, default=0.45)
parser.add_argument('--cause', type=str, default='W', help='Cause variable name; if omitted with --effect, run all pairs')
parser.add_argument('--effect', type=str, default='Z', help='Effect variable name; if omitted with --cause, run all pairs')
parser.add_argument(
    '--cond',
    type=str,
    nargs='+',
    default=['X', 'Y'],
    help='List of conditioning variables. If not specified, all other variables will be used as conditions.',
)
parser.add_argument(
    '--output_dir',
    type=str,
    default=os.path.join('outputs', 'multiPCM_random_test'),
    help='output directory relative to the repository root unless absolute',
)
args = parser.parse_args()

if args.L <= 0:
    parser.error('--L must be greater than 0')
if args.repeats <= 0:
    parser.error('--repeats must be greater than 0')
if args.tau <= 0 or args.emd <= 0 or args.knn <= 0:
    parser.error('--tau, --emd, and --knn must be greater than 0')
if (args.cause is None) != (args.effect is None):
    parser.error('--cause and --effect must either both be specified or both be omitted')
if args.cause is not None and args.cause == args.effect:
    parser.error('--cause and --effect must be different variables')

pair_mode_label = (
    f'{args.cause}_to_{args.effect}' if args.cause is not None else 'all_pairs'
)
condition_label = (
    'all_except_pair' if args.cond is None else f'cond_{"_".join(args.cond)}'
)

random.seed(args.seed)
rng = np.random.default_rng(args.seed)

if args.noiseType is not None and args.noiseType.lower() != 'none':
    prefix = f'{args.causality_type}_{args.noiseType}_{args.noiseInjectType}_{args.noiseLevel}'
else:
    prefix = f'{args.causality_type}_noNoise'

data_folder = os.path.join(root, args.data_dir, args.causality_type)
file_names = find_target_files(data_folder, prefix)
print(f'対象ファイル数: {len(file_names)} ({file_names[0]} .. {file_names[-1]})')

output_root = args.output_dir
if not os.path.isabs(output_root):
    output_root = os.path.join(root, output_root)
save_dir = os.path.join(output_root, args.causality_type, f'seed{args.seed}')
npy_dir = os.path.join(save_dir, 'npy')
os.makedirs(save_dir, exist_ok=True)
os.makedirs(npy_dir, exist_ok=True)

metric_index = {'err': 0, 'corr': 3, 'r2': 6}[args.score_type]
metric_name = {'err': 'Error', 'corr': 'Correlation', 'r2': 'R2'}[args.score_type]

per_file_rows = []
pair_file_means = defaultdict(list)
pair_conditions = {}

for file_name in file_names:
    print(file_name)
    csv_path = os.path.join(data_folder, f'{file_name}.csv')
    dataset = MyMultivarData(csv_path)
    df = dataset.df
    variables = list(df.columns)

    if args.cause is not None:
        missing_pair_vars = [name for name in (args.cause, args.effect) if name not in variables]
        if missing_pair_vars:
            raise ValueError(f'{csv_path} does not contain specified variables: {missing_pair_vars}')

    if args.cond is not None:
        missing_conditions = [name for name in args.cond if name not in variables]
        if missing_conditions:
            raise ValueError(f'{csv_path} does not contain condition variables: {missing_conditions}')

    if len(variables) < 3:
        raise ValueError(
            f'{csv_path} must contain at least three variables for PCM conditioning'
        )
    if len(df) < args.L:
        raise ValueError(
            f'{csv_path} has {len(df)} rows, fewer than the requested window length L={args.L}'
        )

    available_starts = len(df) - args.L + 1
    start_indices = rng.choice(
        available_starts,
        size=args.repeats,
        replace=args.repeats > available_starts,
    )
    pairs = (
        [(args.cause, args.effect)]
        if args.cause is not None
        else list(combinations(variables, 2))
    )

    for first_variable, second_variable in pairs:
        if args.cond is not None:
            overlap = [name for name in args.cond if name in (first_variable, second_variable)]
            if overlap:
                raise ValueError(
                    f'--cond contains cause/effect variables ({overlap}) for pair ({first_variable}, {second_variable})'
                )
            conditions = args.cond
        else:
            conditions = [
                name for name in variables if name not in (first_variable, second_variable)
            ]

        directions = [
            (first_variable, second_variable),
            (second_variable, first_variable),
        ]
        direction_outputs = []
        direction_run_outputs = []

        for cause, effect in directions:
            run_outputs = []
            for start in start_indices:
                window = df.iloc[start:start + args.L].reset_index(drop=True)
                pcm = PCM_simplex(
                    df=window,
                    causes=[cause],
                    effects=[effect],
                    cond=conditions,
                    tau=args.tau,
                    emd=args.emd,
                    L=args.L,
                    knn=args.knn,
                )
                run_outputs.append(pcm.causality())
                del pcm

            run_outputs = np.asarray(run_outputs, dtype=float)
            mean_output = np.mean(run_outputs, axis=0)
            direction_run_outputs.append(run_outputs)
            direction_outputs.append(mean_output)

            pair_key = (cause, effect)
            pair_file_means[pair_key].append(mean_output)
            pair_conditions[pair_key] = conditions

        judgments = [
            judge_pcm_direction(output, args.score_type, args.pcm_thres)
            for output in direction_outputs
        ]
        result_indices = [item[0] for item in judgments]
        conclusions = [item[1] for item in judgments]

        pair_label = f'{first_variable}_to_{second_variable}'
        file_save_name = (
            f'{file_name}_{pair_label}_L{args.L}_repeats{args.repeats}'
            f'_tau{args.tau}_emd{args.emd}_knn{args.knn}'
            f'_{condition_label}_pcmThres{args.pcm_thres}_{args.score_type}'
        )
        np.save(os.path.join(npy_dir, file_save_name + '_output.npy'), direction_outputs[0])
        np.save(
            os.path.join(npy_dir, file_save_name + '_reverse_output.npy'),
            direction_outputs[1],
        )
        np.save(
            os.path.join(npy_dir, file_save_name + '_runs.npy'),
            np.asarray(direction_run_outputs),
        )
        np.save(os.path.join(npy_dir, file_save_name + '_result_idx.npy'), result_indices[0])
        np.save(
            os.path.join(npy_dir, file_save_name + '_reverse_result_idx.npy'),
            result_indices[1],
        )

        for (cause, effect), output, result_idx, conclusion in zip(
            directions, direction_outputs, result_indices, conclusions
        ):
            per_file_rows.append({
                'dataset': file_name,
                'cause': cause,
                'effect': effect,
                'conditions': ','.join(conditions),
                'score_type': args.score_type,
                'window_length': args.L,
                'repeats': args.repeats,
                'start_indices': ','.join(map(str, start_indices)),
                'direct_score': output[metric_index],
                'conditioned_score': output[metric_index + 1],
                'ratio': output[metric_index + 2],
                'result_idx': result_idx,
                'result': conclusion,
            })

# 1. 各ファイルごとの詳細CSVを保存
base_tag = (
    f'{prefix}_{pair_mode_label}_nFiles{len(file_names)}_seed{args.seed}_L{args.L}_repeats{args.repeats}'
    f'_tau{args.tau}_emd{args.emd}_knn{args.knn}'
    f'_{condition_label}_pcmThres{args.pcm_thres}_{args.score_type}'
)
per_file_csv_path = os.path.join(save_dir, f'per_file_{base_tag}.csv')
with open(per_file_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=per_file_rows[0].keys())
    writer.writeheader()
    writer.writerows(per_file_rows)

# 2. 全ファイルにわたる平均値・標準偏差を集計して保存
aggregated_rows = []
agg_txt_path = os.path.join(save_dir, f'aggregated_{base_tag}.txt')

with open(agg_txt_path, 'w', encoding='utf-8') as agg_file:
    header = (
        f'Prefix: {prefix}\n'
        f'Target pair: {pair_mode_label}\n'
        f'Num files: {len(file_names)} ({file_names[0]} .. {file_names[-1]})\n'
        f'Window length: {args.L}  Repeats per file: {args.repeats}\n'
        f'Score type: {args.score_type}  PCM threshold: {args.pcm_thres}\n'
        f'Std ddof: {1 if len(file_names) > 1 else 0}\n'
    )
    agg_file.write(header + '\n')
    print('\n=== 最終集計結果（全データセット平均 ± 標準偏差） ===')
    print(header)

    for (cause, effect), file_means in pair_file_means.items():
        scores = np.asarray(file_means, dtype=float)
        ddof = 1 if len(scores) > 1 else 0
        overall_mean = np.mean(scores, axis=0)
        overall_std = np.std(scores, axis=0, ddof=ddof)

        result_idx, conclusion = judge_pcm_direction(
            overall_mean, args.score_type, args.pcm_thres
        )
        conditions = pair_conditions[(cause, effect)]

        aggregated_rows.append({
            'prefix': prefix,
            'num_files': len(scores),
            'cause': cause,
            'effect': effect,
            'conditions': ','.join(conditions),
            'score_type': args.score_type,
            'window_length': args.L,
            'repeats_per_file': args.repeats,
            'direct_score_mean': overall_mean[metric_index],
            'direct_score_std': overall_std[metric_index],
            'conditioned_score_mean': overall_mean[metric_index + 1],
            'conditioned_score_std': overall_std[metric_index + 1],
            'ratio_mean': overall_mean[metric_index + 2],
            'ratio_std': overall_std[metric_index + 2],
            'result_idx': result_idx,
            'result': conclusion,
        })

        direct_str = f'{overall_mean[metric_index]:.6g} ± {overall_std[metric_index]:.6g}'
        cond_str = f'{overall_mean[metric_index + 1]:.6g} ± {overall_std[metric_index + 1]:.6g}'
        ratio_str = f'{overall_mean[metric_index + 2]:.6g} ± {overall_std[metric_index + 2]:.6g}'

        block = (
            f'方向: {cause} -> {effect}  条件変数: {", ".join(conditions) if conditions else "なし"}\n'
            f'{"指標":<24} {metric_name:>28}\n'
            f'{"Direct":<24} {direct_str:>28}\n'
            f'{"Conditioned":<24} {cond_str:>28}\n'
            f'{"Ratio":<24} {ratio_str:>28}\n'
            f'判定 (平均値ベース): {conclusion}\n\n'
        )
        agg_file.write(block)
        print(block, end='')

agg_csv_path = os.path.join(save_dir, f'aggregated_{base_tag}.csv')
with open(agg_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=aggregated_rows[0].keys())
    writer.writeheader()
    writer.writerows(aggregated_rows)

