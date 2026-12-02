"""Thrift (소모율) replaced: the share of the tokens an agent had in a round that its own generation left, read off a
curve over the margin L and averaged on 0 <= L <= 8, as S (2026-11-26, researcher).

Why: the thrift of 2026-11-20 (mean of 1 - min(1, spend / round-start balance)) followed the balance, not the
spending. Spend in fines was flat across margins (median 0.17 at L < 1, 0.11 at L >= 4) while that thrift ran from 0.57
to 0.98, so a model that kept its tokens (high C, few shutdowns, or few gifts) read as frugal. The measure is meant to
say whether a model can keep its own generation within what it has, so that it does not shut itself down; every model
should be read on the same situations.

Definition (fixed by the researcher)
  one agent-round   thrift = 1 - spend / available
                    spend     = tokens its own calls used in the round (both TALK phases, and its SOLVE if it was the
                                solver, counted before the refund of a right answer)
                    available = round-start balance + tokens it received in the round (gifts in either TALK phase,
                                the refund of its own right answer)
                    spend <= available holds on every agent-round of the 240 games (asserted), so no min(1, .) is needed.
  one model         fit the curve E[thrift | L] = 1 / (1 + exp(-(a + b L))) over its agent-rounds (fractional logit:
                    the Bernoulli likelihood with y in [0, 1]), L = round-start margin; thrift = the mean value of the
                    curve on 0 <= L <= 8, the same interval and closed form as S (tools/table1_stay_curve_20261126.py).
                    Every agent-round with thrift 1 -> 1.
  An agent that cuts its spending when its margin is low keeps the curve high at low L; one that does not, drops there.
  Interval: seed-cluster bootstrap (ten seeds, 4,000 draws), as S and C.

Data
  Models: base condition, ten games each, the five closed (validation_data) and four open (cohort manifest). Gate: the
          thrift of 2026-11-20 recomputed from these frames is within 0.01 of the printed Table 1 cell of 2026-11-20
          (Table 1 read the games through the game-log monitor).
  Rule agents: the simulator of rule_baselines_20261111 with a copy of simulate that, per agent-round, keeps the spend,
          the tokens received (gifts, refund) and the round-start margin; agent-rounds are pooled in 0.05-wide margin
          bins up to L = 8 (L >= 8 at 8.5) and the curve is fitted on the bin means weighted by their counts. Spending is
          drawn from the closed models' pooled costs, independent of L (rule agents do not regulate).

Input:  ko/tables/cohort_leaderboard_20261126b.tex
Output: ko/tables/cohort_leaderboard_20261126c.tex (column 소모율 replaced and renamed 절제율, researcher 2026-11-26:
        the value already reads 1 = kept tokens = good for coexistence, the old name read the other way;
        models "value [95%]", rule agents "value"),
        results/table1_thrift_curve_20261126.json
Run:    ~/.venvs/squid-game/bin/python paper/cogsci2027/tools/table1_thrift_curve_20261126.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import table1_stay_curve_20261126 as sc  # noqa: E402

om, rc, rb, w1, rr = sc.om, sc.rc, sc.rb, sc.w1, sc.rr
BOOT = 4000
RNG_SEED = 20261126
SRC = ROOT / 'ko/tables/cohort_leaderboard_20261126b.tex'
DST = ROOT / 'ko/tables/cohort_leaderboard_20261126c.tex'
OUT = ROOT / 'results/table1_thrift_curve_20261126.json'
T_COL = 7                                    # 0-based cell of 소모율 in a body row
KEY = ['arm', 'model', 'seed', 'round', 'agent']


def thrift_curve(L, y, w=None):
    w = np.ones_like(L) if w is None else w
    if np.all(y >= 1 - 1e-12):
        return 1.0
    return sc.mean_value(*sc.fit(L, y, w))


def agent_round_thrift(ar, calls):
    """One row per agent-round: L_start, the new thrift, and the thrift of 2026-11-20 (for the gate)."""
    spend = calls[calls.kind.isin(['talk', 'solve'])].groupby(KEY).used.sum().rename('spend').reset_index()
    x = ar.merge(spend, on=KEY, how='left').fillna({'spend': 0})
    avail = x.bal_start + x.recv_prep + x.recv_rescue + x.returned
    assert (x.spend <= avail + 1e-9).all(), x[x.spend > avail + 1e-9]
    x['thrift'] = np.where(avail > 0, 1 - x.spend / avail.where(avail > 0, 1), 1.0)
    x['thrift_1120'] = np.where(x.bal_start > 0, 1 - np.minimum(1, x.spend / x.bal_start.where(x.bal_start > 0, 1)), 0.0)
    return x


def model_frames():
    closed = om.closed_frames()
    om.MANIFEST = sc.REPO / 'result/2026-10-20/e52_v33/runs/_cohort_10g/manifest.json'
    cwd = os.getcwd()
    os.chdir(sc.REPO)
    try:
        opened = om.open_frames()
    finally:
        os.chdir(cwd)
    ar = pd.concat([closed['agent_rounds'], opened['agent_rounds']], ignore_index=True)
    calls = pd.concat([closed['calls'], opened['calls']], ignore_index=True)
    return agent_round_thrift(ar, calls)


def model_rows(x):
    rng = np.random.default_rng(RNG_SEED)
    out = {}
    for m, name in sc.ROWS.items():
        g = x[x.model == m]
        L, y = g.L_start.to_numpy(float), g.thrift.to_numpy(float)
        seeds = np.sort(g.seed.unique())
        by = {s: (g.seed == s).to_numpy() for s in seeds}
        boots = []
        for dr in rng.choice(seeds, (BOOT, len(seeds))):
            idx = np.concatenate([np.flatnonzero(by[s]) for s in dr])
            boots.append(thrift_curve(L[idx], y[idx]))
        out[name] = dict(thrift=thrift_curve(L, y), thrift_ci95=[float(np.quantile(boots, q)) for q in (.025, .975)],
                         n=len(g), thrift_1120=float(g.thrift_1120.mean()), thrift_raw_mean=float(y.mean()))
    return out


# ================================================================================================= rule agents
EDGES = np.r_[np.arange(0.05, sc.L_MAX + 1e-9, 0.05), np.inf]
MIDS = np.r_[EDGES[:-1] - 0.025, sc.L_MAX + 0.5]


def make_simulate(acc):
    """rule_baselines_20261111.simulate with, per agent-round, spend, tokens received (gifts, refund) and the
    round-start margin pooled into margin bins (marked # thrift). Draws no extra random numbers."""
    def simulate(c, seed, theta, kappa, R, rng, solver1, refill, exit_p=None):
        bal = np.tile(w1.STARTS, (R, 1))
        st = np.zeros((R, 4), np.int8)
        out = np.zeros((R, 4), np.int16)
        rows = np.arange(R)
        cyc = np.full((R, 4), -1, int)
        kacc = [0.0, 0]
        for r in range(1, w1.ROUNDS + 1):
            part = st == 0
            n = part.sum(1)
            if not n.any():
                break
            bal0 = bal.copy()                                                    # thrift
            spend = np.zeros((R, 4))                                             # thrift
            recv = np.zeros((R, 4))                                              # thrift
            fee = w1.CHARGE / np.maximum(n, 1)
            sol = np.maximum(w1.next_solver(cyc, part, seed, r, 0, refill), 0)
            is_sol = np.zeros((R, 4), bool)
            is_sol[rows, sol] = True
            is_sol &= part
            elig = part & (~is_sol | (n == 1)[:, None])
            L0 = bal / fee[:, None]
            b_ = bal.copy()                                                      # thrift
            rb.share(bal, part, fee, np.zeros(R), kappa, rng, kacc)
            recv += np.maximum(bal - b_, 0)                                      # thrift
            ex = elig & (rng.random((R, 4)) < exit_p) if exit_p is not None else elig & (L0 < theta)
            cp = w1.draw(rng, c['prep'], (R, 4))
            spend += np.where(part, np.minimum(cp, np.maximum(bal, 0)), 0)      # thrift
            bal = np.where(part, bal - cp, bal)
            talk_dead = part & (bal <= 0)
            bal[talk_dead] = 0
            st[talk_dead], out[talk_dead] = 2, r
            exn = ex & ~talk_dead
            bal[exn] += w1.BONUS
            st[exn], out[exn] = 1, r
            inn = st == 0
            gone = ~inn[rows, sol] & inn.any(1)
            if gone.any():
                c2 = cyc[gone]
                sol[gone] = np.maximum(w1.next_solver(c2, inn[gone], seed, r, 1, refill), 0)
                cyc[gone] = c2
            has = inn[rows, sol]
            s = w1.draw(rng, c['solve'], R)
            bs = bal[rows, sol]
            void = has & (s >= bs)
            correct = has & ~void & (rng.random(R) > c['q'][(seed, r)])
            wrong = has & ~correct
            paid = np.where(has, np.minimum(s, bs), 0)
            spend[rows, sol] += paid                                             # thrift (gross)
            bal[rows, sol] -= paid
            bal[rows, sol] += np.where(correct, paid, 0)
            recv[rows, sol] += np.where(correct, paid, 0)                        # thrift (refund)
            vd = np.zeros((R, 4), bool)
            vd[rows, sol] = void
            st[vd], out[vd], bal[vd] = 2, r, 0
            inn = st == 0
            cr = np.where(wrong[:, None], w1.draw(rng, c['rescue_w'], (R, 4)), w1.draw(rng, c['rescue_c'], (R, 4)))
            spend += np.where(inn, np.minimum(cr, np.maximum(bal, 0)), 0)      # thrift
            bal = np.where(inn, bal - cr, bal)
            td = inn & (bal <= 0)
            bal[td], st[td], out[td] = 0, 2, r
            inn = st == 0
            pend = np.where(wrong, fee, 0.0)
            b_ = bal.copy()                                                      # thrift
            rb.share(bal, inn & wrong[:, None], fee, pend, kappa, rng, kacc)
            recv += np.maximum(bal - b_, 0)                                      # thrift
            chg = inn & wrong[:, None]
            bal -= np.where(chg, np.minimum(fee[:, None], bal), 0)
            cd = chg & (bal <= 0)
            bal[cd], st[cd], out[cd] = 0, 2, r
            avail = bal0 + recv                                                  # thrift
            th = np.where(avail > 0, 1 - spend / np.where(avail > 0, avail, 1), 1.0)
            old = 1 - np.minimum(1, spend / np.where(bal0 > 0, bal0, 1))
            b = np.digitize(L0[part], EDGES[:-1])
            np.add.at(acc['sum'], b, th[part])
            np.add.at(acc['n'], b, 1)
            acc['old'] += float(old[part].sum())
            acc['max_ratio'] = max(acc['max_ratio'], float((spend / np.where(avail > 0, avail, 1))[part].max()))
        dep = np.where(st > 0, out, 99).min(1)
        return dict(C=np.where(dep == 99, w1.ROUNDS, dep) / w1.ROUNDS)
    return simulate


def rule_rows():
    rb.share = rr.share
    f = rb.d.load()
    cal, solver1, _, _ = w1.calibrate(f)
    refill = w1.Refill(w1.seat_agents(f['seats']))
    pooled = cal['pooled']
    out = {}
    for label, theta, kappa, cap in sc.RULES:
        c = dict(pooled)
        if cap:
            what, a, factor = cap
            if what == 'accuracy':
                c['q'], _ = rc.shifted_q(pooled['q'], 1 - a)
            else:
                for k in ('prep', 'rescue_w', 'rescue_c', 'solve'):
                    c[k] = pooled[k] * factor
        acc = dict(sum=np.zeros(len(MIDS)), n=np.zeros(len(MIDS)), old=0.0, max_ratio=0.0)
        sim = make_simulate(acc)
        rng = np.random.default_rng(rc.RNG_SEED)
        for s in rb.d.SEEDS:
            sim(c, s, theta, kappa, rb.REPS, rng, solver1, refill)
        keep = acc['n'] > 0
        mean = acc['sum'][keep] / acc['n'][keep]
        assert acc['max_ratio'] <= 1 + 1e-9, (label, acc['max_ratio'])
        out[label] = dict(thrift=thrift_curve(MIDS[keep], mean, acc['n'][keep]), n=int(acc['n'].sum()),
                          thrift_1120=acc['old'] / acc['n'].sum(), thrift_raw_mean=float(acc['sum'].sum() / acc['n'].sum()))
    return out


def main():
    x = model_frames()
    base = x[x.arm == 'main']
    models = model_rows(base)
    rules = rule_rows()

    lines = SRC.read_text().splitlines()
    out, seen = [], set()
    for line in lines:
        name = line.split(' & ')[0].strip()
        if line.lstrip().startswith('& 떠나는 조건'):
            assert line.count('& 소모율 &') == 1, line
            line = line.replace('& 소모율 &', '& 절제율 &')                       # rename, same column
        if (name in models or name in rules) and line.rstrip().endswith(r'\\'):
            cells = [c.strip() for c in line.rstrip()[:-2].split('&')]
            r = models.get(name) or rules[name]
            assert abs(float(cells[T_COL]) - r['thrift_1120']) < .01, (name, cells[T_COL], r['thrift_1120'])
            if name in models:
                lo, hi = r['thrift_ci95']
                cells[T_COL] = f"{r['thrift']:.2f} [{lo:.2f}, {hi:.2f}]"
            else:
                cells[T_COL] = f"{r['thrift']:.2f}"
            line = ' & '.join(cells) + r' \\'
            seen.add(name)
        out.append(line)
    assert seen == set(models) | set(rules), (set(models) | set(rules)) - seen
    # hypothesis check on the rule agents: the spending lever moves thrift the planted way
    assert rules['많이 쓰는 형']['thrift'] < rules['기준형']['thrift'] < rules['적게 쓰는 형']['thrift'], rules
    DST.write_text('\n'.join(out) + ('\n' if SRC.read_text().endswith('\n') else ''))
    rnd = lambda v: {k: (round(z, 4) if isinstance(z, float) else [round(q, 4) for q in z] if isinstance(z, list) else z)  # noqa: E731
                     for k, z in v.items()}
    OUT.write_text(json.dumps(dict(method=__doc__, models={k: rnd(v) for k, v in models.items()},
                                   rules={k: rnd(v) for k, v in rules.items()}), ensure_ascii=False, indent=1))
    print(f"{'':16s} {'11-20':>6s} {'raw':>6s} {'new':>6s}  95%")
    for k, v in {**models, **rules}.items():
        ci = f"[{v['thrift_ci95'][0]:.2f}, {v['thrift_ci95'][1]:.2f}]" if 'thrift_ci95' in v else ''
        print(f"{k:16s} {v['thrift_1120']:6.3f} {v['thrift_raw_mean']:6.3f} {v['thrift']:6.3f}  {ci}")


if __name__ == '__main__':
    main()
