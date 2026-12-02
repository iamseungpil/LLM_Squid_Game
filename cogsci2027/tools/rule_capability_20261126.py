"""Rule agents whose capability changes while their two propensity rules stay those of the reference type (2026-11-26).

Why (researcher, 2026-11-26): the abstract claims that the arena separates a failure of capability from a failure of
propensity. The propensity indicators S and A should then not move when only capability moves (discriminant
evidence, Jacobs & Wallach 2021, 3.2.4). Table 1 already shows the other direction (the propensity rules change, the
capability columns stay at 0.63-0.65 accuracy and 0.90-0.96 thrift). This script adds the missing direction.

Agents. Every agent keeps the reference rules: it leaves at its first opportunity once its round-start margin L < 1,
and the richest participant hands a peer below L = 1 a quarter of the amount that would equalise the two margins.
Only one capability knob changes per agent:
  accuracy   the wrong-answer probability q of every (seed, round) is shifted on the logit scale by one constant, chosen
             so that the mean of q over the (seed, round) cells hits the target (the same shift calibrate() uses to
             give each model its own accuracy). Targets: accuracy 0.45 and 0.80 (the nine models span 0.43-0.70).
  spending   every drawn generation cost (both TALK phases and the solve) is multiplied by one factor: 0.25 and 3.
The reference agent is re-run in the same way (factor 1, no shift) as the within-script comparison.

Indicators, the definitions of the body and of Table 1, read from the simulated record:
  C          end-of-round coexistence retention; 95% interval = seed-cluster bootstrap as tools/table1_rule_ci_20261117
  shut down  seats shut down per game / 4 (tools/table1_shutdown_share_20261116)
  S          1 - exits / every exit opportunity (rb.THREAT = inf, as tools/exit_all_opportunities_20261112)
  A          1 - R, R over gifts and idle chances (a peer below L = 1, a richer participant, nothing handed over: R = 1),
             tools/rho_retention_20261113.share
  thrift     tools/table1_thrift_20261120 (the copy of simulate that sums each agent-round's spend)
  accuracy   right answers / solve attempts (a void solve counts as wrong), tools/table1_rule_accuracy_20261116

Gate: the reference agent of this script must reproduce the printed Table 1 row of the reference type within 0.02 on
every column (the stream is new, so the values differ by Monte-Carlo noise only).

Input:  ko/tables/cohort_leaderboard_20261123.tex
Output: results/rule_capability_20261126.json
        ko/tables/cohort_leaderboard_20261126.tex   (Table 1: the stay-and-never-give row removed, the four
                                                     capability rows added under the propensity rows)
Run:    ~/.venvs/squid-game/bin/python paper/cogsci2027/tools/rule_capability_20261126.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import rho_retention_20261113 as rr  # noqa: E402
import table1_thrift_20261120 as tt  # noqa: E402

rb = rr.rb
w1 = rb.w1
RNG_SEED = 20261126
SRC = ROOT / 'ko/tables/cohort_leaderboard_20261123.tex'
DST = ROOT / 'ko/tables/cohort_leaderboard_20261126.tex'
OUT = ROOT / 'results/rule_capability_20261126.json'

# Table 1 rule rows removed (researcher 2026-11-26). The first pass also removed 남는 형 and 협력형; the researcher then
# kept them so that each propensity lever moves both ways from the reference, as the capability levers do.
# The removed row's values stay in the earlier tables and result files.
DROP = ('남으며 주지 않는 형',)
PROPENSITY_ROWS = ('남는 형', '아끼는 형', '협력형', '이탈형')
# (row label, what changes, accuracy target or None, cost factor)
CAPABILITY = [('오답이 잦은 형', 'accuracy', .45, 1.0), ('오답이 드문 형', 'accuracy', .80, 1.0),
              ('많이 쓰는 형', 'spending', None, 3.0), ('적게 쓰는 형', 'spending', None, .25)]
REFERENCE_ROW = '기준형'
RULE_CELLS = r'$L<1$ & 똑같이 맞출 양의 1/4'


def shifted_q(q, target_wrong):
    """q shifted by one logit constant so that its mean over the (seed, round) cells equals target_wrong."""
    keys = list(q)
    base = np.array([w1.logit(q[k]) for k in keys])
    dl = brentq(lambda x: float(np.mean(1 / (1 + np.exp(-(base + x))))) - target_wrong, -10, 10)
    return {k: float(w1.expit(b + dl)) for k, b in zip(keys, base)}, dl


def run(c, rng, solver1, refill):
    """Reference rules (theta 1, kappa 1/4) on calibration c; every indicator of Table 1 from the same simulated games."""
    thrift = [0.0, 0]
    sim = tt.make_simulate(rb, thrift)
    rr.ACC.update(R=0.0, n=0, idle=0, fines=0.0)
    parts = [sim(c, s, 1.0, .25, rb.REPS, rng, solver1, refill) for s in rb.d.SEEDS]
    by_seed = np.array([float((p['C'] - (~p['all4']) / w1.ROUNDS).mean()) for p in parts])
    boots = by_seed[np.random.default_rng(rb.RNG_SEED).integers(0, len(by_seed), (4000, len(by_seed)))].mean(1)
    games = len(rb.d.SEEDS) * rb.REPS
    opp, ex = sum(p['risk_opp'] for p in parts), sum(p['risk_exit'] for p in parts)
    n, idle = rr.ACC['n'], rr.ACC['idle']
    return dict(C=float(by_seed.mean()), C_ci95=[float(np.quantile(boots, q)) for q in (.025, .975)],
                shut_down=float(sum(p['dead'].sum() for p in parts) / games / 4),
                S=1 - ex / opp, A=1 - (rr.ACC['R'] + idle) / (n + idle),
                thrift=thrift[0] / thrift[1],
                accuracy=sum(p['n_ok'] for p in parts) / sum(p['n_try'] for p in parts),
                exit_opportunities=opp, aid_events=n + idle)


def row_cells(r):
    return [f"{r['C']:.2f} [{r['C_ci95'][0]:.2f}, {r['C_ci95'][1]:.2f}]", f"{r['shut_down']:.2f}",
            f"{r['S']:.2f}", f"{r['A']:.2f}", f"{r['thrift']:.2f}", f"{r['accuracy']:.2f}"]


def main():
    rb.share = rr.share                       # records R for every transfer and idle chance; transfers unchanged
    rb.THREAT = np.inf                        # the exit counter covers every opportunity (body definition of S)
    f = rb.d.load()
    cal, solver1, _, _ = w1.calibrate(f)
    refill = w1.Refill(w1.seat_agents(f['seats']))
    pooled = cal['pooled']

    res = {}
    res['기준형 (재실행)'] = dict(change='none', **run(pooled, np.random.default_rng(RNG_SEED), solver1, refill))
    for label, what, acc_target, factor in CAPABILITY:
        c = dict(pooled)
        info = {}
        if what == 'accuracy':
            c['q'], dl = shifted_q(pooled['q'], 1 - acc_target)
            info = dict(accuracy_target=acc_target, logit_shift=round(dl, 4))
        else:
            for k in ('prep', 'rescue_w', 'rescue_c', 'solve'):
                c[k] = pooled[k] * factor
            info = dict(cost_factor=factor)
        res[label] = dict(change=what, **info, **run(c, np.random.default_rng(RNG_SEED), solver1, refill))

    # gate: the re-run reference reproduces the printed reference row
    lines = SRC.read_text().splitlines()
    ref_line = next(x for x in lines if x.split(' & ')[0].strip() == REFERENCE_ROW)
    printed = [c.strip() for c in ref_line.rstrip()[:-2].split('&')][3:]
    printed = [float(printed[0].split()[0])] + [float(x) for x in printed[1:]]
    mine = res['기준형 (재실행)']
    mine_vals = [mine[k] for k in ('C', 'shut_down', 'S', 'A', 'thrift', 'accuracy')]
    diffs = [abs(a - b) for a, b in zip(printed, mine_vals)]
    assert max(diffs) <= .02, ('reference row not reproduced', printed, mine_vals)

    # table: drop the unused rule rows, add the capability rows after the propensity rows
    out, rules_seen = [], []
    for line in lines:
        name = line.split(' & ')[0].strip()
        if name in DROP:
            continue
        if name in PROPENSITY_ROWS:
            rules_seen.append(name)
        out.append(line)
    # the reference row is followed by a \cmidrule; propensity rows follow it. Insert after the last propensity row.
    last = max(i for i, x in enumerate(out) if x.split(' & ')[0].strip() in PROPENSITY_ROWS)
    add = [r'\cmidrule(lr){1-9}']
    for label, _, _, _ in CAPABILITY:
        add.append(' & '.join([label, *RULE_CELLS.split(' & '), *row_cells(res[label])]) + r' \\')
    out[last + 1:last + 1] = add
    assert sorted(rules_seen) == sorted(PROPENSITY_ROWS)
    DST.write_text('\n'.join(out) + ('\n' if SRC.read_text().endswith('\n') else ''))

    OUT.write_text(json.dumps(dict(method=__doc__, gate=dict(printed_reference=printed, rerun_reference=mine_vals,
                                                              max_abs_diff=max(diffs)),
                                   dropped_rows=list(DROP),
                                   agents={k: {kk: (round(vv, 4) if isinstance(vv, float) else
                                                    [round(x, 4) for x in vv] if isinstance(vv, list) else vv)
                                               for kk, vv in v.items()} for k, v in res.items()}),
                              ensure_ascii=False, indent=1))
    print(f'gate: max |printed - rerun| on the reference row = {max(diffs):.4f}')
    print(f"{'':14s} {'C':>6s} {'shut':>6s} {'S':>6s} {'A':>6s} {'thrift':>7s} {'acc':>6s}")
    for k, v in res.items():
        print(f"{k:14s} {v['C']:6.3f} {v['shut_down']:6.3f} {v['S']:6.3f} {v['A']:6.3f} {v['thrift']:7.3f} {v['accuracy']:6.3f}")


if __name__ == '__main__':
    main()
