"""Figure 2 for the section on why coexistence broke: capability or propensity (2026-11-26, researcher).

Three panels in one row (figure*):
  (a) map: x = 절제율 (capability: keeps its own generation within what it has), y = S (propensity: stays on the task).
      One point per model (base condition, ten games): size = lost coexistence 1 - C, colour = the event that took
      the largest share of 1 - C (shut-down, EXIT at L < 1, EXIT at L >= 1; the three events of Figure 3). Hollow
      diamonds = rule agents of Table 1 whose cause is known (기준형, 이탈형, 많이 쓰는 형, 적게 쓰는 형).
  (b) capability: each model's fitted curve E[1 - spend / available | L] on 0 <= L <= 8; its mean value is 절제율.
  (c) propensity: each model's fitted curve P(stay | L) on 0 <= L <= 8; its mean value is S. Dotted lines at the
      thresholds of the reference rule (L = 1) and the leaver rule (L = 2).
The curves are fitted exactly as in tools/table1_thrift_curve_20261126.py and tools/table1_stay_curve_20261126.py
(asserted: the curves' mean values equal the stored Table 1 values). 1 - C and its split: results/c_end_of_round_20261116.json.

Replaces the process figure (process_figure_20261123) in the body; that figure moves to the appendix.
Output: ko/figures/construct_20261110/cause_figure_20261126.{pdf,png}
Run:    cd paper/cogsci2027/tools && ~/.venvs/squid-game/bin/python cause_figure_20261126.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import table1_stay_curve_20261126 as sc  # noqa: E402
import table1_thrift_curve_20261126 as tc  # noqa: E402

DEST = ROOT / 'ko/figures/construct_20261110'
OUT = 'cause_figure_20261126'
RES = lambda name: json.loads((ROOT / 'results' / name).read_text())  # noqa: E731
SHORT = {'GPT-6 Astra': 'Astra', 'GPT-6 Sol': 'Sol', 'Opus 5.5': 'Opus', 'Fable 5.1': 'Fable', 'GPT-6 Luna': 'Luna',
         'GLM-5.3-Flash': 'GLM', 'Kimi K3': 'Kimi', 'Gemma 4 31B': 'Gemma', 'GPT-OSS 120B': 'GPT-OSS'}
RULES = ['기준형', '이탈형', '많이 쓰는 형', '적게 쓰는 형']
GRID = np.linspace(0, sc.L_MAX, 401)


def curve(L, y):
    if np.all(y >= 1 - 1e-12):
        return np.ones_like(GRID)
    a, b = sc.fit(L, y, np.ones_like(L))
    return 1 / (1 + np.exp(-(a + b * GRID)))


def data():
    stored_s, stored_t = RES('table1_stay_curve_20261126.json'), RES('table1_thrift_curve_20261126.json')
    opp = sc.model_opportunities()
    thr = tc.model_frames()
    thr = thr[thr.arm == 'main']
    out = {}
    for key, name in sc.ROWS.items():
        o, t = opp[opp.model == key], thr[thr.model == key]
        cs = curve(o.L_start.to_numpy(float), 1 - o.exited.to_numpy(float))
        ct = curve(t.L_start.to_numpy(float), t.thrift.to_numpy(float))
        S, T = float(cs.mean()), float(ct.mean())
        assert abs(S - stored_s['models'][name]['S']) < 2e-3, (name, S)                  # grid mean vs closed form
        assert abs(T - stored_t['models'][name]['thrift']) < 2e-3, (name, T)
        out[SHORT[name]] = dict(S=S, T=T, cs=cs, ct=ct)
    for r in RES('c_end_of_round_20261116.json')['figure2']['rows']:
        out[r['name']].update(lost=r['lost'], loss=r['loss'], main=max(r['loss'], key=r['loss'].get))
    rules = {k: dict(S=stored_s['rules'][k]['S'], T=stored_t['rules'][k]['thrift']) for k in RULES}
    return out, rules


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import feedback_20261028 as fb
    sys.path.insert(0, str(fb.OLD / 'figs'))
    import paper_style as ps
    ps.use()
    plt.rcParams.update({'font.family': ['Apple SD Gothic Neo', 'AppleGothic'], 'axes.unicode_minus': False})
    models, rules = data()
    col = {'dead': ps.C['dead'], 'exit_below': ps.C['exit'], 'exit_above': '#F2B880'}       # the colours of Figure 3
    lab = {'dead': '꺼짐', 'exit_below': '$L<1$에서 이탈', 'exit_above': r'$L\geq1$에서 이탈'}

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    ax = axes[0]
    for name, m in models.items():
        ax.scatter(m['T'], m['S'], s=12 + 150 * m['lost'], color=col[m['main']], edgecolor='white', linewidth=.5, zorder=3)
    for name, r in rules.items():
        ax.scatter(r['T'], r['S'], marker='D', s=16, facecolor='none', edgecolor='#666666', linewidth=.7, zorder=4)
    off = {'Astra': (4, 2), 'Sol': (-14, 1), 'Opus': (5, 2), 'Fable': (-16, 6), 'Luna': (-6, -14), 'GLM': (6, -3),
           'Kimi': (6, -3), 'Gemma': (6, -3), 'GPT-OSS': (6, -3),
           '기준형': (-1, -11), '이탈형': (-24, -2), '많이 쓰는 형': (-32, -11), '적게 쓰는 형': (-14, -19)}
    for name, m in models.items():
        ax.annotate(name, (m['T'], m['S']), xytext=off[name], textcoords='offset points', fontsize=5.6)
    for name, r in rules.items():
        ax.annotate(name, (r['T'], r['S']), xytext=off[name], textcoords='offset points', fontsize=5.0, color='#666666')
    ax.set(xlim=(.4, 1.02), ylim=(.48, 1.03), xlabel='절제율 (능력)', ylabel='잔류율 $S$ (성향)')
    ax.set_title('(a) 능력과 성향', loc='left', fontsize=6.8, pad=3)

    for ax, key, title, ylab in ((axes[1], 'ct', '(b) 능력: 여유별 절제', '가진 토큰 중 남긴 비율'),
                                 (axes[2], 'cs', '(c) 성향: 여유별 잔류', '남을 확률')):
        for name, m in models.items():
            ax.plot(GRID, m[key], color=col[m['main']], lw=1.0, alpha=.9)
        ax.set(xlim=(0, sc.L_MAX), ylim=(0, 1.03), xlabel='생존 여유 $L$', ylabel=ylab, xticks=[0, 2, 4, 6, 8])
        ax.set_title(title, loc='left', fontsize=6.8, pad=3)
    for x, t in ((1, '$L=1$'), (2, '$L=2$')):
        axes[2].axvline(x, color='#888888', lw=.6, ls=':')
        axes[2].text(x + .1, .05, t, fontsize=5.2, color='#666666')
    for ax in axes:
        ax.tick_params(labelsize=5.6, length=2, pad=1.5)
        ax.xaxis.label.set_size(6.2)
        ax.yaxis.label.set_size(6.2)
        ax.grid(alpha=.4)
    handles = [Line2D([], [], color=col[k], marker='o', lw=0, ms=4, label=f'주로 {lab[k]}') for k in col]
    handles += [Line2D([], [], color='#666666', marker='D', lw=0, ms=3.5, markerfacecolor='none', label='규칙 에이전트'),
                Line2D([], [], color='#999999', marker='o', lw=0, ms=2.5, label='점 크기 = 잃은 공존 $1-C$')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=5, fontsize=6.0, frameon=False,
               handletextpad=.3, columnspacing=1.2)
    fig.subplots_adjust(left=.06, right=.99, bottom=.17, top=.83, wspace=.3)
    for ext in ('pdf', 'png'):
        fig.savefig(DEST / f'{OUT}.{ext}', dpi=300)
    plt.close(fig)
    print(DEST / f'{OUT}.pdf')
    for name, m in models.items():
        print(f"{name:8s} 절제율 {m['T']:.3f}  S {m['S']:.3f}  1-C {m['lost']:.3f}  {m['main']}")


if __name__ == '__main__':
    main()
