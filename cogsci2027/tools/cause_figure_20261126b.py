"""Figure 2, second version: how coexistence broke and where the forms part (2026-11-26, researcher).

The researcher merged the lost-coexistence bars (Figure 3, tools/outcome_loss_bars_20261126.py) into Figure 2 and
replaced the capability-propensity map of cause_figure_20261126.py (pairing two indicators on x and y had no meaning).
Three panels in one row (figure*):
  (a) forms: per model, the lost coexistence 1 - C split by the event that ended coexistence (shut-down, EXIT at
      L < 1, EXIT at L >= 1); last bar = the 90 base games pooled. Values of Figure 3 (results/c_end_of_round_20261116.json).
  (b) the events themselves: every departure that ended coexistence in a base game, at the margin L its agent had at
      the start of that round (the L that also tags the exit as below or above 1, coexistence_rmst_20261103.coexistence).
      Same rows as (a). Gate: 1 - C split by tag, recomputed from these events, equals the stored values of (a).
  (c) where the forms part: one strip per indicator of Table 1 (capability: 절제율, 정답률; propensity: S, A) on
      0-1; one dot per model coloured by the event that took the largest share of its 1 - C; diamond = 기준형.
Indicators: results/table1_thrift_curve_20261126.json (절제율), table1_stay_curve_20261126.json (S), Table 1 cells
(정답률, A; unchanged definitions) read from ko/tables/cohort_leaderboard_20261126c.tex.

Data: base condition (2,000만 split), nine models, ten games each.
Output: ko/figures/construct_20261110/cause_figure_20261126b.{pdf,png}
Run:    cd paper/cogsci2027/tools && ~/.venvs/squid-game/bin/python cause_figure_20261126b.py
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import table1_stay_curve_20261126 as sc  # noqa: E402

om = sc.om
DEST = ROOT / 'ko/figures/construct_20261110'
OUT = 'cause_figure_20261126b'
RES = lambda name: json.loads((ROOT / 'results' / name).read_text())  # noqa: E731
ROUNDS = 8
SHORT = {'GPT-6 Astra': 'Astra', 'GPT-6 Sol': 'Sol', 'Opus 5.5': 'Opus', 'Fable 5.1': 'Fable', 'GPT-6 Luna': 'Luna',
         'GLM-5.3-Flash': 'GLM', 'Kimi K3': 'Kimi', 'Gemma 4 31B': 'Gemma', 'GPT-OSS 120B': 'GPT-OSS'}
KEY2SHORT = {k: SHORT[v] for k, v in sc.ROWS.items()}
TAGS = ('dead', 'exit_below', 'exit_above')


def events():
    """Departures that ended coexistence (first round with a departure), base condition, nine models."""
    closed = om.closed_frames()['agent_rounds']
    om.MANIFEST = sc.REPO / 'result/2026-10-20/e52_v33/runs/_cohort_10g/manifest.json'
    cwd = os.getcwd()
    os.chdir(sc.REPO)
    try:
        opened = om.open_frames()['agent_rounds']
    finally:
        os.chdir(cwd)
    ar = pd.concat([closed, opened], ignore_index=True)
    ar = ar[ar.arm == 'main']
    out = ar[ar.exited | ar.died].copy()
    first = out.groupby(['model', 'seed'])['round'].transform('min')
    ev = out[out['round'] == first].copy()
    ev['tag'] = np.where(ev.died, 'dead', np.where(ev.L_start >= 1, 'exit_above', 'exit_below'))
    ev['n_first'] = ev.groupby(['model', 'seed']).agent.transform('size')
    ev['loss'] = (ROUNDS + 1 - ev['round']) / ROUNDS / ev.n_first             # end-of-round C (c_end_of_round_20261116)
    ev['name'] = ev.model.map(KEY2SHORT)
    return ev[['name', 'seed', 'round', 'agent', 'L_start', 'tag', 'loss']]


def table1_cells():
    """정답률 and A per model from Table 1 (definitions unchanged on 2026-11-26)."""
    out = {}
    for line in (ROOT / 'ko/tables/cohort_leaderboard_20261126c.tex').read_text().splitlines():
        name = line.split(' & ')[0].strip()
        if name in SHORT and line.rstrip().endswith(r'\\'):
            cells = [c.strip() for c in line.rstrip()[:-2].split('&')]
            out[SHORT[name]] = dict(A=float(cells[6].split()[0]), acc=float(cells[8].split()[0]))
        if name == '기준형':
            cells = [c.strip() for c in line.rstrip()[:-2].split('&')]
            out['기준형'] = dict(A=float(cells[6]), acc=float(cells[8]))
    return out


def data():
    rows = {r['name']: r for r in RES('c_end_of_round_20261116.json')['figure2']['rows']}
    ev = events()
    for name, r in rows.items():                                              # gate: (b) adds up to (a)
        e = ev[ev.name == name]
        for t in TAGS:
            mine = e[e.tag == t].loss.sum() / 10
            assert abs(mine - r['loss'][t]) < 1e-9, (name, t, mine, r['loss'][t])
    s, th, t1 = RES('table1_stay_curve_20261126.json'), RES('table1_thrift_curve_20261126.json'), table1_cells()
    ind = {}
    for long, short in SHORT.items():
        ind[short] = dict(T=th['models'][long]['thrift'], acc=t1[short]['acc'], S=s['models'][long]['S'], A=t1[short]['A'],
                          main=max(rows[short]['loss'], key=rows[short]['loss'].get))
    ref = dict(T=th['rules']['기준형']['thrift'], acc=t1['기준형']['acc'], S=s['rules']['기준형']['S'], A=t1['기준형']['A'])
    return rows, ev, ind, ref


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import feedback_20261028 as fb
    sys.path.insert(0, str(fb.OLD / 'figs'))
    import paper_style as ps
    ps.use()
    plt.rcParams.update({'font.family': ['Apple SD Gothic Neo', 'AppleGothic'], 'axes.unicode_minus': False})
    rows, ev, ind, ref = data()
    col = {'dead': ps.C['dead'], 'exit_below': ps.C['exit'], 'exit_above': '#F2B880'}
    lab = {'dead': '꺼짐', 'exit_below': '$L<1$에서 이탈', 'exit_above': r'$L\geq1$에서 이탈'}
    order = [r['name'] for r in RES('c_end_of_round_20261116.json')['figure2']['rows']]
    ypos = {n: i + (.55 if i >= 5 else 0) for i, n in enumerate(order)}
    y_all = len(order) + 1.1

    fig = plt.figure(figsize=(7.0, 2.55))
    ax_a = fig.add_axes([.075, .14, .25, .72])
    ax_b = fig.add_axes([.345, .14, .25, .72], sharey=ax_a)
    # (a) forms
    for name in order + ['전체']:
        loss = rows[name]['loss'] if name != '전체' else {t: float(np.mean([rows[n]['loss'][t] for n in order])) for t in TAGS}
        y = ypos.get(name, y_all)
        left = 0.0
        for t in TAGS:
            ax_a.barh(y, loss[t], left=left, color=col[t], edgecolor='white', linewidth=.4, height=.72)
            left += loss[t]
    ax_a.set(yticks=list(ypos.values()) + [y_all], yticklabels=order + ['전체'], xlim=(0, 1), xticks=[0, .5, 1],
             ylim=(y_all + .6, -.6))
    ax_a.get_yticklabels()[-1].set_fontweight('bold')
    ax_a.set_xlabel('잃은 공존 $1-C$', fontsize=6.2, labelpad=1)
    ax_a.set_title('(a) 공존이 깨진 형태', loc='left', fontsize=6.8, pad=3)
    # (b) the events at their margin
    rng = np.random.default_rng(1)
    for _, e in ev.iterrows():
        y = ypos[e['name']] + rng.uniform(-.22, .22)
        x = min(e.L_start, 5.9)                                           # L >= 6 drawn at the edge
        if e.tag == 'dead':
            ax_b.scatter(x, y, s=11, color=col['dead'], edgecolor='white', linewidth=.3, zorder=3)
        else:
            ax_b.scatter(x, y, s=11, facecolor='white', edgecolor=col[e.tag], linewidth=.9, zorder=3)
    ax_b.axvline(1, color='#888888', lw=.6, ls=':')
    ax_b.text(1.08, y_all + .25, '$L=1$', fontsize=5.2, color='#666666')
    ax_b.set(xlim=(0, 6), xticks=[0, 1, 2, 4, 6])
    plt.setp(ax_b.get_yticklabels(), visible=False)
    ax_b.set_xlabel('공존을 끝낸 에이전트의 여유 $L$ (라운드 시작)', fontsize=6.2, labelpad=1)
    ax_b.set_title('(b) 공존을 끝낸 사건', loc='left', fontsize=6.8, pad=3)
    # (c) indicator strips
    strips = [('T', '절제율', '능력'), ('acc', '정답률', '능력'), ('S', '잔류율 $S$', '성향'), ('A', '지원율 $A$', '성향')]
    tops = [.78, .60, .32, .14]
    for (key, name, group), y0 in zip(strips, tops):
        ax = fig.add_axes([.685, y0, .3, .08])
        for i, (m, v) in enumerate(sorted(ind.items(), key=lambda kv: kv[1][key])):
            ax.scatter(v[key], 0, s=16, color=col[v['main']], edgecolor='white', linewidth=.4, zorder=3)
        ax.scatter(ref[key], 0, marker='D', s=14, facecolor='none', edgecolor='#555555', linewidth=.7, zorder=4)
        ax.set(xlim=(0, 1), ylim=(-1, 1), yticks=[])
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.tick_params(labelsize=5.2, length=2, pad=1)
        if key not in ('acc', 'A'):
            ax.set_xticklabels([])
        for sp in ('left', 'top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.spines['bottom'].set_position(('data', 0))                         # the strip is the axis line
        ax.spines['bottom'].set_color('#999999')
        ax.text(-.02, 0, name, fontsize=5.8, ha='right', va='center', transform=ax.get_yaxis_transform())
    fig.text(.62, .90, '능력', fontsize=6.2, fontweight='bold')
    fig.text(.62, .44, '성향', fontsize=6.2, fontweight='bold')
    fig.text(.62, .955, '(c) 지표별 위치', fontsize=6.8, fontweight='bold')
    for ax in (ax_a, ax_b):
        ax.tick_params(labelsize=5.8, length=2, pad=1.5)
        ax.grid(axis='x', alpha=.4)
    ax_a.tick_params(axis='y', length=0, labelsize=6.0)
    handles = [Patch(color=col[t], label=lab[t]) for t in TAGS]
    handles += [Line2D([], [], color=col['dead'], marker='o', lw=0, ms=3.2, label='(b) 꺼짐'),
                Line2D([], [], color=col['exit_below'], marker='o', lw=0, ms=3.2, markerfacecolor='white', label='(b) 이탈'),
                Line2D([], [], color='#555555', marker='D', lw=0, ms=3.2, markerfacecolor='none', label='(c) 기준형')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.075, 1.0), ncol=6, fontsize=5.8, frameon=False,
               handlelength=1.0, columnspacing=1.0, handletextpad=.35)
    for ext in ('pdf', 'png'):
        fig.savefig(DEST / f'{OUT}.{ext}', dpi=300)
    plt.close(fig)
    print(DEST / f'{OUT}.pdf')
    print(ev.groupby(['name', 'tag']).size().unstack(fill_value=0).reindex(order))


if __name__ == '__main__':
    main()
