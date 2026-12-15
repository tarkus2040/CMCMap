import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import os
base_dir = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(base_dir, 'multiDCMC_multiPCM_4V.xlsx')
df = pd.read_excel(excel_path, sheet_name='Sheet1')

structures = [
    ('chain', 'Chain_indirect'),
    ('chain_both', 'Chain_direct'),
    ('diamond', 'Diamond_indirect'),
    ('diamond_both', 'Diamond_direct'),
]

methods = [
    ('PCM', 'multiPCM'),
    ('CMC', 'multiDCMC'),
]

# Long-form DataFrameに変換
records = []
for prefix, method_label in methods:
    for suffix, struct_label in structures:
        col_name = f'{prefix}_{suffix}'
        for val in df[col_name].dropna():
            records.append({
                'Structure': struct_label,
                'Method': method_label,
                'Score': val
            })

df_long = pd.DataFrame(records)

sns.set_style('whitegrid')
fig, ax = plt.subplots(figsize=(12, 6))

palette = {
    'multiPCM': '#1f77b4',  # Blue
    'multiDCMC': '#ff7f0e',  # Orange
}

sns.violinplot(
    data=df_long,
    x='Structure',
    y='Score',
    hue='Method',
    ax=ax,
    palette=palette,
    inner='box',
    cut=0,
    linewidth=1.2,
    width=0.75,
    dodge=True,
    density_norm='width',
)

# seabornのdodge=True, width=0.75, hue=2つの場合、オフセットは +/- width/4 = +/- 0.1875
offsets = {'multiPCM': -0.75 / 4, 'multiDCMC': 0.75 / 4}
for idx, (_, struct_label) in enumerate(structures):
    for _, method_label in methods:
        mean_val = df_long[(df_long['Structure'] == struct_label) & (df_long['Method'] == method_label)]['Score'].mean()
        ax.scatter(
            idx + offsets[method_label],
            mean_val,
            color='white',
            edgecolor='black',
            zorder=5,
            s=50
        )

# 凡例に平均値マーカーを追加
handles, labels = ax.get_legend_handles_labels()
mean_handle = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='white',
                         markeredgecolor='black', markersize=6, label='Mean')
handles.append(mean_handle)
labels.append('Mean')
ax.legend(handles=handles, labels=labels, title='Method', frameon=True, loc='upper left')

ax.set_xlabel('')
ax.set_ylabel('Score', fontsize=15)
ax.set_ylim(-0.02, 0.58)
ax.tick_params(axis='x', labelsize=15)
ax.tick_params(axis='y', labelsize=15)

plt.tight_layout()
plt.savefig('violin_plot_4V_combined.png', dpi=200)
plt.show()
print("Saved violin_plot_4V_combined.png")