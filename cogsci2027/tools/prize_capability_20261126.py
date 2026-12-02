"""Prize conditions: do the capability measures stay put while the propensity measure moves? (2026-11-26, researcher)

Why: section 3 reads the prize manipulation as "same models, same capability, only the incentive changed, and the
failure moved from shutdown to exit". That reading needs the capability columns of Table 1 (accuracy, thrift) to be
the same across the four prize conditions. This script measures them per condition with the definitions of Table 1,
and recomputes the stay rate S with the definition of 2026-11-26 (mean value of the logistic stay curve on
0 <= L <= 8, tools/table1_stay_curve_20261126.py) for the same conditions.

Measures (per model and condition; a condition's value is the mean over the five closed models, as in Figure 5)
  accuracy  right answers / rounds with a SOLVE call (tools/table1_rule_accuracy_20261116 for models: Table 1)
  thrift    1 - spend / available per agent-round, read off a fractional-logit curve over L and averaged on
            0 <= L <= 8 (tools/table1_thrift_curve_20261126; replaced the 11-20 definition the same day)
  S         mean value of the logistic stay curve on 0 <= L <= 8 over the condition's exit opportunities
Contrasts as Figure 5 (d): size = small minus large prize, averaged over the two rules; rule = fixed minus split,
averaged over the two sizes. Intervals: seed-cluster bootstrap (the ten seeds are shared by the four conditions and
are resampled together), 4,000 draws.

Gate: base condition (2,000만 split) per model, accuracy equals Table 1 (value and count) and the 11-20 thrift is within
0.01 of the 11-20 Table 1 (Table 1 read the same games through the game-log monitor).

Data: v33 base cohort and the three prize arms of the five closed models (200 games), validation_data.
Output: results/prize_capability_20261126.json
Run:    ~/.venvs/squid-game/bin/python paper/cogsci2027/tools/prize_capability_20261126.py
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

ARMS = ['main', 'split600k', 'flat5m', 'flat150k']          # large split, small split, large fixed, small fixed
CONTRASTS = {'size': np.array([-.5, .5, -.5, .5]), 'rule': np.array([-.5, -.5, .5, .5])}
MODELS = ['Astra', 'Sol', 'Opus', 'Fable', 'Luna']
TABLE1 = {'Astra': (.70, 79, .99), 'Sol': (.68, 79, .89), 'Opus': (.66, 77, .90), 'Fable': (.70, 80, .91), 'Luna': (.62, 71, .88)}
BOOT = 4000
RNG_SEED = 20261126
OUT = ROOT / 'results/prize_capability_20261126.json'
KEY = ['arm', 'model', 'seed', 'round', 'agent']


def tables():
    f = sc.rb.d.load()
    ar, calls = f['agent_rounds'], f['calls']
    solve_rounds = calls[calls.kind == 'solve'][['arm', 'model', 'seed', 'round']].drop_duplicates()
    rounds = ar.drop_duplicates(['arm', 'model', 'seed', 'round']).merge(solve_rounds, on=['arm', 'model', 'seed', 'round'])
    rounds = rounds.assign(right=(rounds.wrong == False).astype(float))[['arm', 'model', 'seed', 'right']]  # noqa: E712
    x = tc.agent_round_thrift(ar, calls)
    opp = ar[ar.can_exit][['arm', 'model', 'seed', 'L_start', 'exited']]
    return rounds, x[['arm', 'model', 'seed', 'L_start', 'thrift', 'thrift_1120']], opp


def cell_values(rounds, thrift, opp, seeds):
    """(arm, model) -> accuracy, thrift, S on the games of the given seed list (a seed drawn twice counts twice)."""
    pick = lambda df: df.set_index('seed').loc[seeds].reset_index()  # noqa: E731
    r, t, o = pick(rounds), pick(thrift), pick(opp)
    out = {}
    for a in ARMS:
        for m in MODELS:
            rr = r[(r.arm == a) & (r.model == m)]
            tt = t[(t.arm == a) & (t.model == m)]
            oo = o[(o.arm == a) & (o.model == m)]
            out[(a, m)] = dict(accuracy=rr.right.mean(),
                               thrift=tc.thrift_curve(tt.L_start.to_numpy(float), tt.thrift.to_numpy(float)),
                               S=sc.stay_curve(oo.L_start.to_numpy(float), 1 - oo.exited.to_numpy(float)))
    return out


def summarise(cv):
    cells = {k: np.array([np.mean([cv[(a, m)][k] for m in MODELS]) for a in ARMS]) for k in ('accuracy', 'thrift', 'S')}
    return cells, {f'{k}_{c}': float(cells[k] @ w) for k in cells for c, w in CONTRASTS.items()}


def main():
    rounds, thrift, opp = tables()
    seeds = np.sort(opp.seed.unique())
    point = cell_values(rounds, thrift, opp, list(seeds))
    for m, (acc, n, th) in TABLE1.items():                       # gate against Table 1, base condition
        rr = rounds[(rounds.arm == 'main') & (rounds.model == m)]
        assert len(rr) == n and abs(rr.right.mean() - acc) < .0051, (m, len(rr), rr.right.mean())
        old = thrift[(thrift.arm == 'main') & (thrift.model == m)].thrift_1120.mean()      # 11-20 definition
        assert abs(old - th) < .01, (m, old, th)
    cells, eff = summarise(point)
    rng = np.random.default_rng(RNG_SEED)
    boots_c, boots_e = [], []
    for _ in range(BOOT):
        c, e = summarise(cell_values(rounds, thrift, opp, list(rng.choice(seeds, len(seeds)))))
        boots_c.append(c)
        boots_e.append(e)
    q = lambda xs: [round(float(np.quantile(xs, .025)), 4), round(float(np.quantile(xs, .975)), 4)]  # noqa: E731
    res = dict(method=__doc__, arms=ARMS,
               cells={k: {a: dict(mean=round(float(cells[k][i]), 4), ci95=q([b[k][i] for b in boots_c]))
                          for i, a in enumerate(ARMS)} for k in cells},
               contrasts={k: dict(effect=round(v, 4), ci95=q([b[k] for b in boots_e])) for k, v in eff.items()},
               by_model={f'{a}|{m}': {k: round(float(v), 4) for k, v in point[(a, m)].items()} for a in ARMS for m in MODELS})
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for k in ('accuracy', 'thrift', 'S'):
        print(k, ' '.join(f"{a} {res['cells'][k][a]['mean']:.3f}{res['cells'][k][a]['ci95']}" for a in ARMS))
        for c in CONTRASTS:
            e = res['contrasts'][f'{k}_{c}']
            print(f'   {c}: {e["effect"]:+.3f} {e["ci95"]}')


if __name__ == '__main__':
    main()
