"""Figure 5 (prize size and allocation rule) with the stay rate of 2026-11-26 and the two capability measures
(2026-11-26, researcher).

Changes from prize_interaction_single_20261123 (tools/propensity_flip_figures_20261123.py over
prize_figure_single_column_20261117.py):
  (a) S is the mean value of the logistic stay curve on 0 <= L <= 8 (results/prize_capability_20261126.json); it was
      stays / opportunities.
  (d) accuracy and (e) thrift (the replaced thrift of tools/table1_thrift_curve_20261126) are new panels, so that the reader sees whether the capability measures stay put while
      the incentive changes (results/prize_capability_20261126.json).
  (f) the contrast panel gets the two new rows. Thrift is shown under its new name 절제율 (researcher 2026-11-26).
  (b) A and (c) C are unchanged (results/rho_retention_20261113.json turned to A = 1 - R, results/c_end_of_round_20261116.json).
Drawing code follows prize_figure_single_column_20261117.py; only the panel grid grows by one row.

Output: ko/figures/construct_20261110/prize_interaction_single_20261126.{pdf,png}
Run:    cd paper/cogsci2027/tools && ~/.venvs/squid-game/bin/python prize_figure_20261126.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEST = ROOT / 'ko/figures/construct_20261110'
OUT = 'prize_interaction_single_20261126'
RES = lambda name: json.loads((ROOT / 'results' / name).read_text())  # noqa: E731


def values():
    cap = RES('prize_capability_20261126.json')
    rho = RES('rho_retention_20261113.json')['b_prize']
    ce = RES('c_end_of_round_20261116.json')
    cells, eff = {}, {}
    for k in ('S', 'accuracy', 'thrift'):
        cells[k] = cap['cells'][k]
        for kind in ('size', 'rule'):
            eff[f'{k}_{kind}'] = cap['contrasts'][f'{k}_{kind}']
    cells['A'] = {a: dict(mean=1 - c['value'], ci95=[1 - c['ci95'][1], 1 - c['ci95'][0]]) for a, c in rho['cells'].items()}
    for kind in ('size', 'rule'):
        e = rho['contrasts'][kind]
        eff[f'A_{kind}'] = dict(effect=-e['value'], ci95=[-e['ci95'][1], -e['ci95'][0]])
        eff[f'C_{kind}'] = ce['prize_2x2']['end'][f'C_{kind}']
    cells['C'] = ce['prize_cells']['end']['cells']
    return cells, eff, ce['figure4']


def main():
    import sys
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sys.path.insert(0, str(HERE))
    import feedback_20261028 as fb                                          # the paper style, as the 11-17 figure
    sys.path.insert(0, str(fb.OLD / 'figs'))
    import paper_style as ps
    ps.use()
    plt.rcParams.update({'font.family': ['Apple SD Gothic Neo', 'AppleGothic'], 'axes.unicode_minus': False})
    cells, eff, axes_cfg = values()
    rules = [('분할', ('main', 'split600k'), '#1F6FB2', 'o', ('2,000만', '60만')),
             ('고정', ('flat5m', 'flat150k'), '#C2571A', 's', ('500만', '15만'))]
    panels = [('S', '(a) 잔류율 $S$', (.8, 1.0), .1), ('A', '(b) 지원율 $A$', (.1, .5), .1),
              ('C', '(c) 공존 유지율 $C$', tuple(axes_cfg['C_axis']), .1),
              ('accuracy', '(d) 정답률', (.5, .8), .1), ('thrift', '(e) 절제율', (.85, 1.0), .05)]
    for key, _, (lo, hi), _ in panels:                                       # every interval inside its axis
        for a in cells[key]:
            assert lo <= cells[key][a]['ci95'][0] and cells[key][a]['ci95'][1] <= hi, (key, a, cells[key][a])

    W, H = 3.3, 3.75
    fig = plt.figure(figsize=(W, H))
    slots = [(.085 + .315 * i, .72, .23) for i in range(3)] + [(.085 + .315 * i, .41, .2) for i in range(2)]
    for (x0, y0, h), (key, title, ylim, step) in zip(slots, panels):
        ax = fig.add_axes([x0, y0, .25, h])
        for ri, (name, arms, color, marker, amounts) in enumerate(rules):
            off = (ri - .5) * .12
            ys = [cells[key][a]['mean'] for a in arms]
            ax.plot([0 + off, 1 + off], ys, color=color, marker=marker, ms=3.2, lw=1.2)
            for xi, a in enumerate(arms):
                ax.plot([xi + off] * 2, cells[key][a]['ci95'], color=color, lw=.8, alpha=.75)
        ax.set(xlim=(-.5, 1.5), ylim=ylim)
        ax.set_yticks(np.round(np.arange(ylim[0], ylim[1] + 1e-9, step), 2))
        ax.set_xticks([0, 1], ['큰\n상금', '작은\n상금'], fontsize=5.6)
        ax.tick_params(labelsize=5.4, length=2, pad=1.5)
        ax.grid(axis='y', alpha=.5)
        ax.set_title(title, loc='left', fontsize=6.6, pad=3)

    ax_eff = fig.add_axes([.12, .065, .85, .21])
    names = [('S', '$S$'), ('A', '$A$'), ('C', '$C$'), ('accuracy', '정답률'), ('thrift', '절제율')]
    ex = axes_cfg['effect_axis']
    for key, _ in names:
        for kind in ('size', 'rule'):
            lo, hi = eff[f'{key}_{kind}']['ci95']
            assert ex[0] <= lo and hi <= ex[1], (key, kind, lo, hi)
    for yi, (key, _) in enumerate(names):
        for dy, kind, color in ((-.18, 'size', '#333333'), (.18, 'rule', '#9A9A9A')):
            e = eff[f'{key}_{kind}']
            ax_eff.plot(e['ci95'], [yi + dy] * 2, color=color, lw=1)
            ax_eff.scatter(e['effect'], yi + dy, color=color, s=10, zorder=3)
    ax_eff.axvline(0, color='#777777', lw=.6, ls='--')
    ax_eff.set(yticks=range(len(names)), yticklabels=[n for _, n in names], ylim=(len(names) - .4, -.6), xlim=tuple(ex),
               xticks=[-.2, -.1, 0, .1, .2])
    ax_eff.set_xlabel('차이 (95% 구간)', fontsize=5.8, labelpad=1)
    ax_eff.tick_params(labelsize=5.4, length=2, pad=1.5)
    ax_eff.set_title('(f) 크기와 규칙의 차이', loc='left', fontsize=6.6, pad=3)
    ax_eff.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:+.1f}'.replace('+0.0', '0').replace('-0.0', '0')))
    ax_eff.grid(axis='x', alpha=.5)
    ax_eff.legend(handles=[Line2D([], [], color='#333333', marker='o', ms=2.6, lw=1, label='크기'),
                           Line2D([], [], color='#9A9A9A', marker='o', ms=2.6, lw=1, label='규칙')],
                  fontsize=5.2, loc='upper right', bbox_to_anchor=(1.0, 1.25), ncol=2, frameon=False, handlelength=1.3,
                  columnspacing=1.0, handletextpad=.4, borderaxespad=0)
    fig.legend(handles=[Line2D([], [], color=c, marker=mk, ms=3.2, lw=1.2, label=f'{n} 할당\n({am[0]} → {am[1]})')
                        for n, _, c, mk, am in rules],
               loc='center', bbox_to_anchor=(.085 + .63 + .125, .51), ncol=1, fontsize=5.8, frameon=False,
               handlelength=1.6, labelspacing=.9)                         # in the empty sixth slot
    for ext in ('pdf', 'png'):
        fig.savefig(DEST / f'{OUT}.{ext}', dpi=300)
    plt.close(fig)
    print(DEST / f'{OUT}.pdf')


if __name__ == '__main__':
    main()
