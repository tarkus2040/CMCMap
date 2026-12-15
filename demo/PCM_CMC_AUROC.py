import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

base_dir = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(base_dir, 'multiDCMC_multiPCM_4V.xlsx')
df = pd.read_excel(excel_path, sheet_name='Sheet1')

methods = [
    ('PCM', 'multiPCM'),
    ('CMC', 'multiDCMC'),
]

structures = [
    ('Chain', 'chain', 'chain_both'),
    ('Diamond', 'diamond', 'diamond_both'),
]

def calc_cohens_d(x_direct, x_indirect):
    """プールされた標準偏差を用いた Cohen's d を計算"""
    n1, n2 = len(x_direct), len(x_indirect)
    s1, s2 = x_direct.std(ddof=1), x_indirect.std(ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    return (x_direct.mean() - x_indirect.mean()) / pooled_sd

rows = []
for prefix, method_label in methods:
    for struct_label, ind_suffix, dir_suffix in structures:
        ind_vals = df[f'{prefix}_{ind_suffix}'].dropna().values
        dir_vals = df[f'{prefix}_{dir_suffix}'].dropna().values

        # Mean ± SD（不偏標準偏差 ddof=1）
        ind_str = f"{ind_vals.mean():.3f} ± {ind_vals.std(ddof=1):.3f}"
        dir_str = f"{dir_vals.mean():.3f} ± {dir_vals.std(ddof=1):.3f}"

        # 厳密な AUROC（indirect=0, direct=1 として計算）
        y_true = np.concatenate([np.zeros(len(ind_vals)), np.ones(len(dir_vals))])
        y_score = np.concatenate([ind_vals, dir_vals])
        auroc = roc_auc_score(y_true, y_score)
        mean_diff = dir_vals.mean() - ind_vals.mean()
        # Cohen's d
        cohens_d = calc_cohens_d(dir_vals, ind_vals)

        rows.append({
            'Method': method_label,
            'Structure': struct_label,
            'indirect (Mean ± SD)': ind_str,
            'direct (Mean ± SD)': dir_str,
            'AUROC': f"{auroc:.3f}",
            "Cohen's d": f"{cohens_d:.2f}",
            "Mean Difference": f"{mean_diff:.3f}"
        })

result_df = pd.DataFrame(rows)

# Markdown表として出力（tabulate が入っていない環境でも動くように手動整形）
headers = list(result_df.columns)
print('| ' + ' | '.join(headers) + ' |')
print('| ' + ' | '.join([':---', ':---', ':---:', ':---:', ':---:', ':---:']) + ' |')
for _, r in result_df.iterrows():
    print('| ' + ' | '.join(str(r[h]) for h in headers) + ' |')

# CSVとしても保存
csv_path = os.path.join(base_dir, 'summary_table_4V.csv')
result_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
print(f"\nSaved {csv_path}")