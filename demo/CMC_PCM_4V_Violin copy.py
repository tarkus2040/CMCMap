import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

base_dir = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(base_dir, 'multiDCMC_multiPCM_4V.xlsx')
df = pd.read_excel(excel_path, sheet_name='Sheet1')

# (Excelの列名サフィックス, 構造カテゴリ, タイプ)
conditions = [
    ('chain', 'Chain', 'indirect'),
    ('chain_both', 'Chain', 'direct'),
    ('diamond', 'Diamond', 'indirect'),
    ('diamond_both', 'Diamond', 'direct'),
]

methods = [
    ('PCM', 'multiPCM'),
    ('CMC', 'multiDCMC'),
]

# Long-form DataFrameに変換
records = []
for prefix, method_label in methods:
    for suffix, struct_label, type_label in conditions:
        col_name = f'{prefix}_{suffix}'
        for val in df[col_name].dropna():
            records.append({
                'Method': method_label,
                'Structure': struct_label,
                'Type': type_label,
                'Score': val
            })

df_long = pd.DataFrame(records)

sns.set_style('whitegrid')
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=False)

# indirectを控えめな色、directを強調色にして分離を際立たせる
palette = {
    'indirect': '#1f77b4',  # Blue
    'direct': '#ff7f0e',  # Orange
}

for ax, (_, method_label) in zip(axes, methods):
    sub_df = df_long[df_long['Method'] == method_label]

    sns.violinplot(
        data=sub_df,
        x='Structure',
        y='Score',
        hue='Type',
        hue_order=['indirect', 'direct'],
        split=True,
        gap=0.05,            # 左右の半分の間にわずかな隙間を入れて見やすくする（seaborn >= 0.13）
        inner='quart',       # 四分位線（中央値・Q1・Q3）を表示
        cut=0,
        linewidth=1.2,
        width=0.7,
        density_norm='width',
        palette=palette,
        ax=ax,
        legend=False,        # 個別の凡例は消し、図全体で1つにまとめる
    )

    # 平均値マーカーを左右それぞれの内側にプロット
    offsets = {'indirect': -0.08, 'direct': 0.08}
    for idx, struct_label in enumerate(['Chain', 'Diamond']):
        for type_label in ['indirect', 'direct']:
            mean_val = sub_df[
                (sub_df['Structure'] == struct_label) &
                (sub_df['Type'] == type_label)
            ]['Score'].mean()
            ax.scatter(
                idx + offsets[type_label],
                mean_val,
                color='white',
                edgecolor='black',
                zorder=5,
                s=45
            )

    ax.set_title(method_label, fontsize=15, fontweight='bold', pad=10)
    ax.set_xlabel('')
    ax.set_ylabel(f'{method_label} Score', fontsize=13)
    ax.tick_params(axis='x', labelsize=13)
    ax.tick_params(axis='y', labelsize=12)

# 図全体で共通の凡例を上部に配置
legend_handles = [
    plt.Rectangle((0, 0), 1, 1, facecolor=palette['indirect'], edgecolor='black', label='indirect'),
    plt.Rectangle((0, 0), 1, 1, facecolor=palette['direct'], edgecolor='black', label='direct'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='white',
               markeredgecolor='black', markersize=7, label='Mean'),
]
fig.legend(
    handles=legend_handles,
    loc='upper center',
    bbox_to_anchor=(0.5, 0.96),
    ncol=3,
    frameon=True,
    fontsize=12
)


plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig('violin_plot_4V_split_comparison.png', dpi=200, bbox_inches='tight')
plt.show()
print("Saved violin_plot_4V_split_comparison.png")