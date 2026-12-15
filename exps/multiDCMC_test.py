import argparse
import csv
import os
import random
import re
import sys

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


parser = argparse.ArgumentParser("Run DCMC for a single pair over numbered datasets and compute mean/std")
parser.add_argument('--data_dir', type=str, default='data_files/data/gen')
parser.add_argument(
    '--causality_type',
    type=str,
    default='4V_Chain_CMC',
    help='Options: 3V_direct, 3V_indirect, 3V_both_Cycle, 3V_both_noCycle, 4V_direct, 4V_indirect, 4V_both_Cycle, 4V_both_noCycle',
)
parser.add_argument('--seed', type=int, default=97, help='random seed, for sampling a random start point for input time series')
parser.add_argument('--L', type=int, default=1000, help='length of input time series')

parser.add_argument('--noiseType', type=str, default='None', help='type of noise. Options: gNoise, lpNoise, or None')
parser.add_argument('--noiseInjectType', type=str, default='add', help='type of noise injection. Options: add, mult, both')
parser.add_argument('--noiseLevel', type=float, default=1e-2, help='noise level')

parser.add_argument('--tau', type=int, default=1, help='Cross mapping tau-lag')
parser.add_argument('--emd', type=int, default=3, help='Cross mapping embedding dimension')
parser.add_argument('--knn', type=int, default=4, help='Number of nearest neighbors for DCMC')
parser.add_argument('--dcmc_thres', type=float, default=0.5, help='Threshold for direct causality score')

parser.add_argument('--cause', type=str, default='W')
parser.add_argument('--effect', type=str, default='Z')
parser.add_argument('--cond', type=str, nargs='+', default=['Y'], help='List of conditioning variables. If not specified, all other variables will be used as conditions.')

args = parser.parse_args()

# set seeds
seed = args.seed
random.seed(seed)
np.random.seed(seed)

# folders to store outputs
save_dir = os.path.join(root, 'outputs', 'DCMC_test', args.causality_type, f'seed{seed}')
npy_dir = os.path.join(save_dir, 'npy')
os.makedirs(save_dir, exist_ok=True)
os.makedirs(npy_dir, exist_ok=True)

if args.noiseType is not None and args.noiseType.lower() != 'none':
    prefix = f'{args.causality_type}_{args.noiseType}_{args.noiseInjectType}_{args.noiseLevel}'
else:
    prefix = f'{args.causality_type}_noNoise'

data_folder = os.path.join(root, args.data_dir, args.causality_type)
file_names = find_target_files(data_folder, prefix)
print(f'対象ファイル数: {len(file_names)} ({file_names[0]} .. {file_names[-1]})')

cause_to_effect = f'{args.cause} -> {args.effect}'
effect_to_cause = f'{args.effect} -> {args.cause}'
pair_label = f'{args.cause}_to_{args.effect}'
condition_label = 'all_except_pair' if args.cond is None else f'cond_{"_".join(args.cond)}'

per_file_rows = []
file_outputs = []
resolved_conditions = []

for file_name in file_names:
    print(file_name)
    csv_path = os.path.join(data_folder, f'{file_name}.csv')
    dataset = MyMultivarData(csv_path)
    df = dataset.df

    var_list = list(df.columns)
    list_cause = [args.cause]
    list_effect = [args.effect]
    list_conditions = args.cond if args.cond is not None else [
        var for var in var_list if var != args.cause and var != args.effect
    ]
    resolved_conditions = list_conditions

    dcmc = DCMC_simplex(
        df=df,
        causes=list_cause,
        effects=list_effect,
        cond=list_conditions,
        tau=args.tau,
        emd=args.emd,
        L=args.L,
        knn=args.knn,
    )
    output = np.asarray(dcmc.causality(), dtype=float)
    del dcmc

    result_idx, conclusion = judge_causality(
        output[0], output[1], args.cause, args.effect, args.dcmc_thres
    )
    file_outputs.append(output)

    file_save_name = (
        f'{file_name}_{pair_label}_L{args.L}_tau{args.tau}_emd{args.emd}'
        f'_knn{args.knn}_{condition_label}_dcmcThres{args.dcmc_thres}'
    )
    np.save(os.path.join(npy_dir, file_save_name + '_output.npy'), output)
    np.save(os.path.join(npy_dir, file_save_name + '_result_idx.npy'), result_idx)

    per_file_rows.append({
        'dataset': file_name,
        'cause': args.cause,
        'effect': args.effect,
        'conditions': ','.join(list_conditions),
        'L': args.L,
        'dcmc_cause_to_effect': output[0],
        'dcmc_effect_to_cause': output[1],
        'cmc_cause_to_effect': output[2],
        'cmc_effect_to_cause': output[3],
        'result_idx': result_idx,
        'result': conclusion,
    })

# 1. ファイル別詳細CSVを保存
base_tag = (
    f'{prefix}_{pair_label}_nFiles{len(file_names)}_seed{seed}_L{args.L}'
    f'_tau{args.tau}_emd{args.emd}_knn{args.knn}_{condition_label}_dcmcThres{args.dcmc_thres}'
)
per_file_csv_path = os.path.join(save_dir, f'per_file_{base_tag}.csv')
with open(per_file_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=per_file_rows[0].keys())
    writer.writeheader()
    writer.writerows(per_file_rows)

# 2. 全ファイルにわたる平均値・標準偏差を集計して保存
scores = np.asarray(file_outputs, dtype=float)
ddof = 1 if len(scores) > 1 else 0
overall_mean = np.mean(scores, axis=0)
overall_std = np.std(scores, axis=0, ddof=ddof)
agg_result_idx, agg_conclusion = judge_causality(
    overall_mean[0], overall_mean[1], args.cause, args.effect, args.dcmc_thres
)

aggregated_row = {
    'prefix': prefix,
    'num_files': len(scores),
    'cause': args.cause,
    'effect': args.effect,
    'conditions': ','.join(resolved_conditions),
    'L': args.L,
    'dcmc_cause_to_effect_mean': overall_mean[0],
    'dcmc_cause_to_effect_std': overall_std[0],
    'dcmc_effect_to_cause_mean': overall_mean[1],
    'dcmc_effect_to_cause_std': overall_std[1],
    'cmc_cause_to_effect_mean': overall_mean[2],
    'cmc_cause_to_effect_std': overall_std[2],
    'cmc_effect_to_cause_mean': overall_mean[3],
    'cmc_effect_to_cause_std': overall_std[3],
    'result_idx': agg_result_idx,
    'result': agg_conclusion,
}

agg_csv_path = os.path.join(save_dir, f'aggregated_{base_tag}.csv')
with open(agg_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=aggregated_row.keys())
    writer.writeheader()
    writer.writerow(aggregated_row)

dcmc_c2e_str = f'{overall_mean[0]:.6g} ± {overall_std[0]:.6g}'
dcmc_e2c_str = f'{overall_mean[1]:.6g} ± {overall_std[1]:.6g}'
cmc_c2e_str = f'{overall_mean[2]:.6g} ± {overall_std[2]:.6g}'
cmc_e2c_str = f'{overall_mean[3]:.6g} ± {overall_std[3]:.6g}'

summary_text = (
    f'Prefix: {prefix}\n'
    f'Num files: {len(file_names)} ({file_names[0]} .. {file_names[-1]})\n'
    f'Cause: {args.cause}  Effect: {args.effect}\n'
    f'Conditions: {", ".join(resolved_conditions) if resolved_conditions else "なし"}\n'
    f'Length L: {args.L}  Direct causality threshold: {args.dcmc_thres}\n'
    f'Std ddof: {ddof}\n\n'
    f'{"スコア":<24} {cause_to_effect:>24} {effect_to_cause:>24}\n'
    f'{"直接因果 (DCMC)":<24} {dcmc_c2e_str:>24} {dcmc_e2c_str:>24}\n'
    f'{"クロスマッピング (CMC)":<24} {cmc_c2e_str:>24} {cmc_e2c_str:>24}\n'
    f'判定 (平均値ベース): {agg_conclusion}\n'
)

agg_txt_path = os.path.join(save_dir, f'aggregated_{base_tag}.txt')
with open(agg_txt_path, 'w', encoding='utf-8') as f:
    f.write(summary_text)

print('\n=== 最終集計結果（全データセット平均 ± 標準偏差） ===')
print(summary_text)
