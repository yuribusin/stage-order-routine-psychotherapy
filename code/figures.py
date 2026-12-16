#!/usr/bin/env python3
"""Gera as figuras a partir dos resultados agregados. Uso: python figuras.py PASTA_RESULTADOS PASTA_FIGURAS"""
import sys, csv, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
ABBR = ['CON', 'FA', 'ER', 'CF', 'IN', 'PL', 'DE', 'EN', 'AC', 'RE', 'MA', 'WB']
INK, MUTED, ACC, FILL = '#1f2933', '#6b7780', '#b3402a', '#9fb3c8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'savefig.dpi': 300, 'figure.dpi': 100})
J = json.loads((R / 'resultados_agregados.json').read_text()); C = json.loads((R / 'resultados_complementares.json').read_text())
rows = list(csv.DictReader(open(R / 'permutacoes_rotulos.csv')))
cost = np.array([float(r['transition_cost']) for r in rows]); rd = np.array([float(r['matched_difference']) for r in rows]) * 100
def save(fig, name): fig.tight_layout(); fig.savefig(O / name); plt.close(fig)
# Figure 1
fig, ax = plt.subplots(figsize=(6.5, 3.4)); ax.hist(cost, bins=45, color=FILL, edgecolor='white', linewidth=.3)
c0, c1 = J['order_cost']['observed'], J['seriation']['cost']
ax.axvline(c0, color=ACC, lw=1.6); ax.axvline(c1, color=INK, lw=1.2, ls=':')
ymax = ax.get_ylim()[1]
ax.text(c0 + .03, ymax * .93, f'Canonical order\n{c0:.3f}', color=ACC, va='top', fontsize=8.5); ax.text(c1 - .03, ymax * .62, f'Empirical\nminimum\n{c1:.3f}', color=INK, va='top', ha='right', fontsize=8.5)
ax.set_xlim(2.6, 5.5); ax.set_xlabel('Mean ordinal distance of new activations (transition cost)'); ax.set_ylabel('Sampled label orders (of 10,000)'); save(fig, 'Figure_1_order_cost.png')
# Figure 2
fig, ax = plt.subplots(figsize=(6.5, 3.0)); j, b = J['protocol_primary'], J['strict_block_null']
for y, (lab, d) in enumerate([('Non-identical pairs\n(strict run-preserving null)', b), ('All consecutive pairs\n(within-case permutation)', j)]):
    ax.plot(d['null_ci95'], [y, y], color=MUTED, lw=5, solid_capstyle='butt', alpha=.55); ax.plot(d['null_mean'], y, 'o', color=MUTED, ms=6); ax.plot(d['observed'], y, 'D', color=ACC, ms=7)
    ax.text(d['observed'], y + .22, f"{d['observed']:.3f}", color=ACC, ha='center', fontsize=8.5); ax.text(d['null_mean'], y - .32, f"{d['null_mean']:.3f}", color=MUTED, ha='center', fontsize=8.5)
ax.set_yticks([0, 1]); ax.set_yticklabels(['Non-identical pairs\n(strict run-preserving null)', 'All consecutive pairs\n(within-case permutation)']); ax.set_ylim(-.7, 1.6); ax.set_xlim(0, .46); ax.set_xlabel('Mean Jaccard similarity')
ax.plot([], [], 'D', color=ACC, label='Observed'); ax.plot([], [], 'o', color=MUTED, label='Null mean and 95% null interval'); ax.legend(frameon=False, loc='lower right', fontsize=8.5); save(fig, 'Figure_2_continuity.png')
# Figure 3
M = np.full((12, 12), np.nan); mask = np.zeros((12, 12), bool); zero = np.zeros((12, 12), bool)
names = ['Connection', 'Functional analysis', 'Emotional regulation', 'Confidence', 'Intention', 'Planning', 'Decision', 'Encouragement', 'Action', 'Reassessment', 'Maintenance', 'Well-being']
for r in csv.DictReader(open(R / 'matriz_ativacoes_normalizada.csv')):
    i, k = names.index(r['origin']), names.index(r['target'])
    if i == k: continue
    if r['display_mask'] == '1':
        if int(r['observed_count']) == 0: zero[i, k] = True; M[i, k] = -3
        else: M[i, k] = np.log2(float(r['conditional_ratio']))
    else: mask[i, k] = True
fig, ax = plt.subplots(figsize=(6.5, 5.2)); cm = plt.get_cmap('RdBu_r').copy(); cm.set_bad('white')
im = ax.imshow(np.ma.masked_invalid(M), vmin=-3, vmax=3, cmap=cm)
for i in range(12):
    for k in range(12):
        if mask[i, k]: ax.add_patch(plt.Rectangle((k - .5, i - .5), 1, 1, facecolor='#e3e6e8', edgecolor='white', hatch='////', lw=0))
        if i == k: ax.add_patch(plt.Rectangle((k - .5, i - .5), 1, 1, facecolor='#3a4750', edgecolor='white', lw=0))
        if zero[i, k]: ax.text(k, i, '0', ha='center', va='center', color='white', fontsize=7)
ax.set_xticks(range(12)); ax.set_xticklabels(ABBR); ax.set_yticks(range(12)); ax.set_yticklabels(ABBR); ax.set_xlabel('Newly activated stage'); ax.set_ylabel('Origin stage (active at previous session)')
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=.8); cb.set_label('log2 (observed / expected share of new activations)'); cb.outline.set_visible(False); save(fig, 'Figure_3_activation_enrichment.png')
# Figure 4
fig, ax = plt.subplots(figsize=(6.5, 3.4)); ax.hist(rd, bins=40, color=FILL, edgecolor='white', linewidth=.3); d0 = J['matched_direction']['observed'] * 100
ax.axvline(d0, color=ACC, lw=1.6); ax.axvline(0, color=MUTED, lw=.8); ax.text(d0 + .15, ax.get_ylim()[1] * .93, f'Canonical order\n{d0:.2f} pp', color=ACC, va='top', fontsize=8.5)
ax.set_xlabel('Matched successor minus predecessor activation rate (percentage points)'); ax.set_ylabel('Sampled label orders (of 10,000)'); save(fig, 'Figure_4_directionality.png')
# Figure S1
bo = np.array([[int(x) for x in r['order'].split('-')] for r in csv.DictReader(open(R / 'bootstrap_seriacao.csv'))]); pos = np.argsort(bo, axis=1) + 1
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.boxplot(pos, tick_labels=ABBR, showfliers=False, patch_artist=True, boxprops=dict(facecolor=FILL, edgecolor=MUTED), medianprops=dict(color=ACC, lw=1.6), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
ax.plot(range(1, 13), range(1, 13), ls='--', color=INK, lw=1, label='Canonical position'); ax.set_yticks(range(1, 13)); ax.set_ylabel('Position in empirical minimum-cost order'); ax.set_xlabel('Stage'); ax.legend(frameon=False, loc='upper left', fontsize=8.5); save(fig, 'Figure_S1_seriation_stability.png')
print('ok')
