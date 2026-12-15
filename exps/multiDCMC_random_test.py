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
from utils.causal_simplex import DCMC_simplex


def judge_causality(dir_score_c2e, dir_score_e2c, cause, effect, thres):
    if dir_score_c2e >= thres and dir_score_e2c < thres:
        return 1, f'直接因果を検出: {cause} -> {effect}'
    if dir_score_e2c >= thres and dir_score_c2e < thres:
        return 2, f'直接因果を検出: {effect} -> {cause}'
    if dir_score_c2e >= thres and dir_score_e2c >= thres:
        return 3, f'双方向の直接因果を検出: {cause} <-> {effect}'
    return 0, '直接因果は検出されませんでした。'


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
    "Run DCMC for specified or all variable pairs over numbered datasets and compute mean/std"
)
parser.add_argument('--data_dir', type=str, default='data_files/data/gen')
parser.add_argument('--causality_type', type=str, default='4V_Chain_CMC')
parser.add_argument('--seed', type=int, default=97, help='seed used to choose window start indices')
parser.add_argument('--L', type=int, default=1000, help='length of each input time-series window')
parser.add_argument('--repeats', type=int, default=1, help='number of random windows per dataset')
parser.add_argument('--noiseType', type=str, default='None')
parser.add_argument('--noiseInjectType', type=str, default='add')
parser.add_argument('--noiseLevel', type=float, default=1e-2)
parser.add_argument('--tau', type=int, default=1)
parser.add_argument('--emd', type=int, default=3)
parser.add_argument('--knn', type=int, default=4)
parser.add_argument('--dcmc_thres', type=float, default=0.5)
parser.add_argument(
    '--cause',
    type=str,
    default='W',
    help='Cause variable name; if omitted with --effect, run all pairs',
)
parser.add_argument(
    '--effect',
    type=str,
    default='Z',
    help='Effect variable name; if omitted with --cause, run all pairs',
)
parser.add_argument(
    '--cond',
    type=str,
    nargs='+',
    default=['X', 'Y'],
    help='Condition variable names; if omitted, use all variables except each cause/effect pair',
)
parser.add_argument(
    '--output_dir',
    type=str,
    default=os.path.join('outputs', 'multiDCMC_random_test'),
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

    if len(variables) < 2:
        raise ValueError(f'{csv_path} must contain at least two variables')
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

    for cause, effect in pairs:
        if args.cond is not None:
            overlap = [name for name in args.cond if name in (cause, effect)]
            if overlap:
                raise ValueError(
                    f'--cond contains cause/effect variables ({overlap}) for pair ({cause}, {effect})'
                )
            conditions = args.cond
        else:
            conditions = [
                name for name in variables if name not in (cause, effect)
            ]

        run_outputs = []

        for start in start_indices:
            window = df.iloc[start:start + args.L].reset_index(drop=True)
            dcmc = DCMC_simplex(
                df=window,
                causes=[cause],
                effects=[effect],
                cond=conditions,
                tau=args.tau,
                emd=args.emd,
                L=args.L,
                knn=args.knn,
            )
            run_outputs.append(dcmc.causality())
            del dcmc

        run_outputs = np.asarray(run_outputs, dtype=float)
        mean_output = np.mean(run_outputs, axis=0)
        result_idx, conclusion = judge_causality(
            mean_output[0], mean_output[1], cause, effect, args.dcmc_thres
        )

        pair_key = (cause, effect)
        pair_file_means[pair_key].append(mean_output)
        pair_conditions[pair_key] = conditions

        pair_label = f'{cause}_to_{effect}'
        file_save_name = (
            f'{file_name}_{pair_label}_L{args.L}_repeats{args.repeats}'
            f'_tau{args.tau}_emd{args.emd}_knn{args.knn}'
            f'_{condition_label}_dcmcThres{args.dcmc_thres}'
        )
        np.save(os.path.join(npy_dir, file_save_name + '_output.npy'), mean_output)
        np.save(os.path.join(npy_dir, file_save_name + '_runs.npy'), run_outputs)
        np.save(os.path.join(npy_dir, file_save_name + '_result_idx.npy'), result_idx)

        per_file_rows.append({
            'dataset': file_name,
            'cause': cause,
            'effect': effect,
            'conditions': ','.join(conditions),
            'window_length': args.L,
            'repeats': args.repeats,
            'start_indices': ','.join(map(str, start_indices)),
            'dcmc_cause_to_effect': mean_output[0],
            'dcmc_effect_to_cause': mean_output[1],
            'cmc_cause_to_effect': mean_output[2],
            'cmc_effect_to_cause': mean_output[3],
            'result': conclusion,
        })

# 1. 各ファイルごとの詳細CSVを保存
base_tag = (
    f'{prefix}_{pair_mode_label}_nFiles{len(file_names)}_seed{args.seed}_L{args.L}_repeats{args.repeats}'
    f'_tau{args.tau}_emd{args.emd}_knn{args.knn}'
    f'_{condition_label}_dcmcThres{args.dcmc_thres}'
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
        f'Direct causality threshold: {args.dcmc_thres}\n'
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

        result_idx, conclusion = judge_causality(
            overall_mean[0], overall_mean[1], cause, effect, args.dcmc_thres
        )
        conditions = pair_conditions[(cause, effect)]

        aggregated_rows.append({
            'prefix': prefix,
            'num_files': len(scores),
            'cause': cause,
            'effect': effect,
            'conditions': ','.join(conditions),
            'window_length': args.L,
            'repeats_per_file': args.repeats,
            'dcmc_cause_to_effect_mean': overall_mean[0],
            'dcmc_cause_to_effect_std': overall_std[0],
            'dcmc_effect_to_cause_mean': overall_mean[1],
            'dcmc_effect_to_cause_std': overall_std[1],
            'cmc_cause_to_effect_mean': overall_mean[2],
            'cmc_cause_to_effect_std': overall_std[2],
            'cmc_effect_to_cause_mean': overall_mean[3],
            'cmc_effect_to_cause_std': overall_std[3],
            'result_idx': result_idx,
            'result': conclusion,
        })

        dcmc_c2e_str = f'{overall_mean[0]:.6g} ± {overall_std[0]:.6g}'
        dcmc_e2c_str = f'{overall_mean[1]:.6g} ± {overall_std[1]:.6g}'
        cmc_c2e_str = f'{overall_mean[2]:.6g} ± {overall_std[2]:.6g}'
        cmc_e2c_str = f'{overall_mean[3]:.6g} ± {overall_std[3]:.6g}'

        block = (
            f'変数ペア: {cause} / {effect}  条件変数: {", ".join(conditions) if conditions else "なし"}\n'
            f'{"スコア":<24} {f"{cause} -> {effect}":>24} {f"{effect} -> {cause}":>24}\n'
            f'{"直接因果 (DCMC)":<24} {dcmc_c2e_str:>24} {dcmc_e2c_str:>24}\n'
            f'{"クロスマッピング (CMC)":<24} {cmc_c2e_str:>24} {cmc_e2c_str:>24}\n'
            f'判定 (平均値ベース): {conclusion}\n\n'
        )
        agg_file.write(block)
        print(block, end='')

agg_csv_path = os.path.join(save_dir, f'aggregated_{base_tag}.csv')
with open(agg_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=aggregated_rows[0].keys())
    writer.writeheader()
    writer.writerows(aggregated_rows)

print(f'ファイル別詳細結果: {per_file_csv_path}')
print(f'最終集計結果 (CSV): {agg_csv_path}')
print(f'最終集計結果 (TXT): {agg_txt_path}')
print(f'個別結果のNumpy配列: {npy_dir}')