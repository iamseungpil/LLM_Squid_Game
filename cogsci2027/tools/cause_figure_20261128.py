"""Figure 2 drafts with the indicators read per model row (2026-11-28, researcher).

The strips of cause_figure_20261126b.py lost which dot was which model. Here every panel shares the model rows, and
each indicator is drawn as its difference from 기준형 (model value - 기준형 value) on one shared x scale, so a small gap
stays small and the four columns stay comparable.

Two drafts (same data as cause_figure_20261126b.data(); no new computation):
  rows   : (a) lost coexistence 1 - C split by event, (b) the events at their margin L, (c) the four indicators;
           rows ordered by C (the closed/open gap of the 11-26 version is dropped).
  groups : top = C of the nine models on one line, split where neighbouring C values are more than GAP apart;
           below = per group, the split of 1 - C and the four indicators. The point: models with about the same C
           can lose it in different forms, and the indicators say whether the form follows capability or propensity.
           GAP is a display choice, not a measurement.
Output: ko/figures/construct_20261110/cause_figure_20261128_{rows,groups}.{pdf,png}
Run:    cd paper/cogsci2027/tools && ~/.venvs/squid-game/bin/python cause_figure_20261128.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cause_figure_20261126b as cb  # noqa: E402

DEST = cb.DEST
TAGS = cb.TAGS
GAP = 0.10
STRIPS = [('T', '절제율 (능력)'), ('acc', '정답률 (능력)'), ('S', '잔류율 $S$ (성향)'), ('A', '지원율 $A$ (성향)')]
XLIM = (-.52, .16)


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import feedback_20261028 as fb
    sys.path.insert(0, str(fb.OLD / 'figs'))
    import paper_style as ps
    ps.use()
    plt.rcParams.update({'font.family': ['Apple SD Gothic Neo', 'AppleGothic'], 'axes.unicode_minus': False})
    col = {'dead': ps.C['dead'], 'exit_below': ps.C['exit'], 'exit_above': '#F2B880'}
    lab = {'dead': '꺼짐', 'exit_below': '$L<1$에서 이탈', 'exit_above': r'$L\geq1$에서 이탈'}
    return plt, col, lab


def bars(ax, rows, order, ypos, col):
    for name in order:
        left = 0.0
        for t in TAGS:
            ax.barh(ypos[name], rows[name]['loss'][t], left=left, color=col[t], edgecolor='white', linewidth=.4, height=.7)
            left += rows[name]['loss'][t]
    ax.set(xlim=(0, 1), xticks=[0, .5, 1])
    ax.grid(axis='x', alpha=.4)


def indicators(fig, rect, ind, ref, order, ypos, ylim, col, show_x=True, titles=True):
    """Four narrow columns, one dot per model row at (value - 기준형); a line from 0 makes small gaps visible."""
    x0, y0, w, h = rect
    gap = .012
    cw = (w - 3 * gap - .02) / 4
    axes = []
    for j, (key, name) in enumerate(STRIPS):
        ax = fig.add_axes([x0 + j * (cw + gap) + (.02 if j >= 2 else 0), y0, cw, h])
        for m in order:
            d = ind[m][key] - ref[key]
            ax.plot([0, d], [ypos[m]] * 2, color='#BBBBBB', lw=.8, zorder=2)
            ax.scatter(d, ypos[m], s=13, color=col[ind[m]['main']], edgecolor='white', linewidth=.4, zorder=3)
        ax.axvline(0, color='#555555', lw=.6, ls=':')
        ax.set(xlim=XLIM, ylim=ylim, yticks=[], xticks=[-.4, -.2, 0])
        ax.tick_params(labelsize=5.2, length=2, pad=1)
        if not show_x:
            ax.set_xticklabels([])
        ax.grid(axis='x', alpha=.4)
        if titles:
            ax.set_title(name, fontsize=6.0, pad=2)
        axes.append(ax)
    return axes


def draft_rows(rows, ev, ind, ref):
    plt, col, lab = style()
    from matplotlib.patches import Patch
    order = sorted(rows, key=lambda n: -(1 - rows[n]['lost']))
    ypos = {n: i for i, n in enumerate(order)}
    ylim = (len(order) - .4, -.6)
    fig = plt.figure(figsize=(7.0, 2.45))
    ax_a = fig.add_axes([.095, .15, .185, .68])
    bars(ax_a, rows, order, ypos, col)
    ax_a.set(yticks=range(len(order)), yticklabels=[f'{n} ({1 - rows[n]["lost"]:.2f})' for n in order], ylim=ylim)
    ax_a.tick_params(axis='y', length=0, labelsize=5.8)
    ax_a.tick_params(axis='x', labelsize=5.4, length=2, pad=1)
    ax_a.set_xlabel('잃은 공존 $1-C$', fontsize=6.0, labelpad=1)
    ax_a.set_title('(a) 공존이 깨진 형태', loc='left', fontsize=6.6, pad=3)
    ax_b = fig.add_axes([.29, .15, .2, .68], sharey=ax_a)
    rng = np.random.default_rng(1)
    for _, e in ev.iterrows():
        y, x = ypos[e['name']] + rng.uniform(-.22, .22), min(e.L_start, 5.9)
        if e.tag == 'dead':
            ax_b.scatter(x, y, s=9, color=col['dead'], edgecolor='white', linewidth=.3, zorder=3)
        else:
            ax_b.scatter(x, y, s=9, facecolor='white', edgecolor=col[e.tag], linewidth=.8, zorder=3)
    ax_b.axvline(1, color='#888888', lw=.6, ls=':')
    ax_b.set(xlim=(0, 6), xticks=[0, 1, 2, 4, 6])
    plt.setp(ax_b.get_yticklabels(), visible=False)
    ax_b.tick_params(labelsize=5.4, length=2, pad=1)
    ax_b.tick_params(axis='y', length=0)
    ax_b.grid(axis='x', alpha=.4)
    ax_b.set_xlabel('그 에이전트의 여유 $L$ (라운드 시작)', fontsize=6.0, labelpad=1)
    ax_b.set_title('(b) 공존을 끝낸 사건', loc='left', fontsize=6.6, pad=3)
    axes = indicators(fig, (.52, .15, .47, .68), ind, ref, order, ypos, ylim, col)
    fig.text(.52, .935, '(c) 기준형과의 차이', fontsize=6.6, fontweight='bold')
    fig.text(.755, .03, '모델 값 - 기준형 값', fontsize=6.0, ha='center')
    handles = [Patch(color=col[t], label=lab[t]) for t in TAGS]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.095, 1.0), ncol=3, fontsize=5.8, frameon=False,
               handlelength=1.0, columnspacing=1.0, handletextpad=.35)
    save(fig, plt, 'cause_figure_20261128_rows')


def groups_of(rows):
    order = sorted(rows, key=lambda n: -(1 - rows[n]['lost']))
    out, cur = [], [order[0]]
    for prev, n in zip(order, order[1:]):
        if (1 - rows[prev]['lost']) - (1 - rows[n]['lost']) > GAP:
            out.append(cur)
            cur = []
        cur.append(n)
    return out + [cur]


def draft_groups(rows, ind, ref, ref_c):
    plt, col, lab = style()
    from matplotlib.patches import Patch
    groups = groups_of(rows)
    C = {n: 1 - rows[n]['lost'] for n in rows}
    fig = plt.figure(figsize=(7.0, 3.0))
    # top: C on one line, groups shaded
    ax = fig.add_axes([.12, .76, .84, .1])
    shade = ['#F2F2F2', '#FFFFFF']
    for k, g in enumerate(groups):
        lo, hi = min(C[n] for n in g), max(C[n] for n in g)
        ax.axvspan(lo - .015, hi + .015, color='#E4E4E4' if len(g) > 1 else shade[1], zorder=0)
    for n, c in C.items():
        ax.scatter(c, 0, s=16, color=col[ind[n]['main']], edgecolor='white', linewidth=.4, zorder=3)
    ax.scatter(ref_c, 0, marker='D', s=14, facecolor='none', edgecolor='#555555', linewidth=.7, zorder=4)
    ax.annotate('기준형', (ref_c, 0), xytext=(0, -9), textcoords='offset points', fontsize=5.0, ha='center', color='#555555')
    above = {}
    for n in sorted(C, key=C.get):
        k = sum(1 for m in above if abs(C[m] - C[n]) < .045)                # stack labels that would collide
        above[n] = k
        ax.annotate(n, (C[n], 0), xytext=(0, 5 + 6.5 * k), textcoords='offset points', fontsize=5.2, ha='center')
    ax.set(xlim=(-.02, 1.0), ylim=(-1, 1), yticks=[], xticks=[0, .25, .5, .75, 1])
    for sp in ('left', 'top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_position(('data', 0))
    ax.tick_params(labelsize=5.4, length=2, pad=1)
    ax.set_title('(a) 공존 유지율 $C$', loc='left', fontsize=6.6, pad=16)
    # below: per group, the split of 1 - C and the indicators
    order, ypos, y = [], {}, 0.0
    for g in groups:
        for n in sorted(g, key=lambda n: -C[n]):
            order.append(n)
            ypos[n] = y
            y += 1
        y += .6
    ylim = (y - .9, -.6)
    ax_b = fig.add_axes([.12, .09, .25, .55])
    bars(ax_b, rows, order, ypos, col)
    ax_b.set(yticks=[ypos[n] for n in order], yticklabels=[f'{n} ({C[n]:.2f})' for n in order], ylim=ylim)
    ax_b.tick_params(axis='y', length=0, labelsize=5.8)
    ax_b.tick_params(axis='x', labelsize=5.4, length=2, pad=1)
    ax_b.set_xlabel('잃은 공존 $1-C$', fontsize=6.0, labelpad=1)
    ax_b.set_title('(b) 공존이 깨진 형태', loc='left', fontsize=6.6, pad=3)
    indicators(fig, (.42, .09, .56, .55), ind, ref, order, ypos, ylim, col)
    fig.text(.42, .695, '(c) 기준형과의 차이 (모델 값 - 기준형 값)', fontsize=6.6, fontweight='bold')
    handles = [Patch(color=col[t], label=lab[t]) for t in TAGS]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.99, 1.0), ncol=3, fontsize=5.8, frameon=False,
               handlelength=1.0, columnspacing=1.0, handletextpad=.35)
    save(fig, plt, 'cause_figure_20261128_groups')
    return groups


def save(fig, plt, out):
    for ext in ('pdf', 'png'):
        fig.savefig(DEST / f'{out}.{ext}', dpi=300)
    plt.close(fig)
    print(DEST / f'{out}.pdf')


def main():
    rows, ev, ind, ref = cb.data()
    line = next(l for l in (cb.ROOT / 'ko/tables/cohort_leaderboard_20261126c.tex').read_text().splitlines()
                if l.startswith('기준형'))
    ref_c = float(line.split('&')[3].split()[0])                              # C of 기준형 in Table 1
    draft_rows(rows, ev, ind, ref)
    for g in draft_groups(rows, ind, ref, ref_c):
        print(' | '.join(f"{n} C={1 - rows[n]['lost']:.2f} main={ind[n]['main']}" for n in g))


if __name__ == '__main__':
    main()
