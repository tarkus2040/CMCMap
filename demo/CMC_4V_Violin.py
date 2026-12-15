import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

base_dir = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(base_dir, 'multiDCMC_multiPCM_4V.xlsx')
df = pd.read_excel(excel_path, sheet_name='Sheet1')

structures = [
    ('chain', 'Chain_indirect'),
    ('chain_both', 'Chain_direct'),
    ('diamond', 'Diamond_indirect'),
    ('diamond_both', 'Diamond_direct'),
]

# Long-form DataFrameに変換（CMCのみ）
records = []
for suffix, struct_label in structures:
    col_name = f'CMC_{suffix}'
    for val in df[col_name].dropna():
        records.append({
            'Structure': struct_label,
            'Score': val
        })

df_long = pd.DataFrame(records)

sns.set_style('whitegrid')
fig, ax = plt.subplots(figsize=(10, 6))

sns.violinplot(
    data=df_long,
    x='Structure',
    y='Score',
    ax=ax,
    color='#ff7f0e',  # Orange
    inner='box',
    cut=0,
    linewidth=1.2,
    width=0.6,
    density_norm='width',
)


ax.set_title('multiDCMC across 4-Variable Causal Structures (N=100)', fontsize=15, pad=12)
ax.set_xlabel('')
ax.set_ylabel('Score', fontsize=15)
ax.set_ylim(-0.02, 0.58)
ax.tick_params(axis='x', labelsize=15)
ax.tick_params(axis='y', labelsize=15)

plt.tight_layout()
plt.savefig('violin_plot_4V_multiDCMC.png', dpi=200)
plt.show()
print("Saved violin_plot_4V_multiDCMC.png")