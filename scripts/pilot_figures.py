"""A3: pilot figures (PDF + PNG, 3.5 in wide) from paper/pilot/ tables. All values derived from measured pilot files.

Colours (validated with the dataviz validator, light mode): A0 input aqua, A1 random orange, A2 LLM blue; arms are
also named on axes or in legends, so identity never rests on colour alone.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLOR = {'A0': '#1baf7a', 'A1': '#eb6834', 'A2': '#2a78d6'}
# Kept A2 changes as summarised in ../side_studies/dvsgesture_wsp/FINAL-SUMMARY.md (measured)
KEPT_LABEL = {0: 'start', 2: 'input ×1.5', 5: 'τm 10 ms', 6: 'τm 7.5 ms', 7: 'τm 6 ms'}
NAME = {'A0': 'A0 input only', 'A1': 'A1 random search', 'A2': 'A2 LLM'}
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6,
                     'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e',
                     'ytick.color': '#52514e', 'grid.color': '#e4e3df', 'grid.linewidth': .5, 'legend.frameon': False})


def rows(p):
    return list(csv.DictReader(open(p)))


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{ext}', dpi=300)
    plt.close(fig)


def trajectory(src, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for arm in ('A1', 'A2'):
        r = rows(src / f'trajectory_{arm}.csv'); t = [int(x['trial']) for x in r]
        acc = np.array([100 * float(x['selection_accuracy']) for x in r])
        ax.plot(t, np.maximum.accumulate(acc), color=COLOR[arm], lw=2, drawstyle='steps-post', label=NAME[arm] + ' (best so far)')
        ax.scatter(t, acc, s=14, color=COLOR[arm], edgecolor='white', linewidth=.8, zorder=3)
        if arm == 'A2':
            for x in r:
                k = int(x['trial'])
                if x['kept'] == 'True' and k in KEPT_LABEL:
                    ax.annotate(KEPT_LABEL[k], (k, 100 * float(x['selection_accuracy'])), xytext=(0, 6 + 7 * (k % 2)),
                                textcoords='offset points', fontsize=5.5, color='#52514e', ha='center')
    ax.set_xlabel('evaluation (trial)'); ax.set_ylabel('selection accuracy (%)'); ax.grid(axis='y'); ax.set_ylim(top=75)
    ax.legend(loc='lower right', fontsize=6)
    save(fig, out, 'trajectory')


def confirmation(src, out):
    arms = {r['arm']: r for r in rows(src / 'arms.csv')}; subj = rows(src / 'per_subject.csv')
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for i, a in enumerate(('A0', 'A1', 'A2')):
        r = arms[a]; acc = 100 * float(r['confirmation_accuracy'])
        lo, hi = 100 * float(r['wilson_lo']), 100 * float(r['wilson_hi'])
        ax.errorbar(i, acc, yerr=[[acc - lo], [hi - acc]], fmt='o', color=COLOR[a], ms=6, capsize=3, lw=1.2, zorder=3)
        s = [100 * float(x['accuracy']) for x in subj if x['arm'] == a]
        ax.scatter(i + np.linspace(-.18, .18, len(s)) + .28, s, s=10, color=COLOR[a], alpha=.55, edgecolor='none')
        ax.text(i - .12, acc, f'{r["confirmation_correct"]}/{r["confirmation_total"]}', ha='right', va='center', fontsize=6)
    ax.set_xticks(range(3), [NAME[a] for a in ('A0', 'A1', 'A2')]); ax.set_xlim(-.6, 2.6)
    ax.set_ylabel('confirmation accuracy (%)'); ax.grid(axis='y')
    ax.set_title('dot: arm with Wilson 95 % interval; right: each confirmation subject', fontsize=6, color='#52514e')
    save(fig, out, 'confirmation')


def probes(src, out):
    rep = {(r['probe'], r['features']): r for r in json.load(open(src / 'representation.json'))['rows']}
    fig, all_axes = plt.subplots(3, 2, figsize=(3.5, 4.7))
    axs = all_axes[:2]
    liquids = tuple(k for k in ('A1', 'A2') if ('P2', k) in rep)
    ax = axs[0, 0]
    base = rep['P1', 'A0+A1']['input_only']
    vals = [base] + [rep['P1', f'A0+{k}']['ridge'] for k in liquids]
    ax.bar(range(len(vals)), vals, color=[COLOR[k] for k in ('A0', *liquids)], width=.6)
    ax.set_xticks(range(len(vals)), ['input'] + [f'input\n+{k}' for k in liquids])
    ax.set(ylim=(40, 75), title='P1 ridge (%)')
    ax = axs[0, 1]
    r2 = [rep['P2', k]['r2_to_input_scores'] for k in liquids]
    ax.bar(range(len(liquids)), [np.nan if value is None else value for value in r2],
           color=[COLOR[k] for k in liquids], width=.5)
    ax.set_xticks(range(len(liquids)), liquids)
    ax.set_title('P2 R² to input scores')
    ax = axs[1, 0]
    for j, m in enumerate(('ridge', 'knn', 'rbf')):
        ax.bar(np.arange(1 + len(liquids)) + (j - 1) * .27, [rep['P3', k][m] for k in ('A0', *liquids)], width=.25,
               color=[COLOR[k] for k in ('A0', *liquids)], alpha=(1, .55, .3)[j], label=m)
    ax.set_xticks(range(1 + len(liquids)), ('A0', *liquids)); ax.set_ylim(40, 75); ax.set_title('P3 ridge / kNN / RBF (%)')
    ax.legend(fontsize=5, loc='upper left', ncol=3)
    ax = axs[1, 1]
    for k in liquids:
        p = rep[('P4-pca', k)]; w = sorted(int(c[1:]) for c in p if c.startswith('k'))
        ax.plot(w, [p[f'k{x}'] for x in w], color=COLOR[k], lw=2, marker='o', ms=3, label=k)
    ax.set_xscale('log', base=2); ax.set_xlabel('PCA width'); ax.set_title('P4 ridge on PCA (%)'); ax.legend(fontsize=6)
    ax = all_axes[2, 0]
    for k in liquids:
        row = rep['P4-subjects', k]
        sizes = sorted(int(c.removeprefix('subjects')) for c in row if c.startswith('subjects'))
        ax.plot(sizes, [row[f'subjects{n}'] for n in sizes], color=COLOR[k], marker='o', ms=3)
    ax.set(xlabel='Training subjects', ylabel='Accuracy (%)')
    all_axes[2, 1].set_axis_off()
    for a in all_axes.flat:
        a.grid(axis='y')
    fig.tight_layout()
    save(fig, out, 'probes')


def spectrum(src, out):
    z = np.load(src / 'spectra.npz')
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for k in z.files:
        v = z[k][z[k] > 1e-10 * z[k].max()]   # drop the zero mode left by centring
        ax.plot(np.arange(1, len(v) + 1), v / v.sum(), color=COLOR[k], lw=2, label=NAME[k])
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('component rank'); ax.set_ylabel('variance fraction')
    ax.legend(fontsize=6); ax.grid()
    save(fig, out, 'spectrum')


def main(src='paper/pilot', out='paper/pilot/figures'):
    src, out = Path(src), Path(out)
    for f in (trajectory, confirmation, probes, spectrum):
        f(src, out)


if __name__ == '__main__':
    main(*sys.argv[1:])
