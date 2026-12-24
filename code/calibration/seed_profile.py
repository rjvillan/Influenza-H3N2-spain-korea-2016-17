"""Korea's seed-Reff degeneracy: chi2 profile over the inoculum, two windows.

Hypothesis: seed size and effective start time are degenerate (only
seed*exp(r(t-t0)) matters). The 53-week window starts at ISO 35 with ~12 weeks
of true zeros; a sub-person seed emulates a later start. Test: profile chi2
over a common seed s (ell = iota = s), refitting (Reff, a, Pi), (i) with the
full window from ISO 35, (ii) starting the simulation at ISO 44 (first A
detections at 45). If the hypothesis holds: (i) shows chi2 drifting down as
the seed shrinks below one person, with Reff climbing; (ii) is flat/parabolic
around a physical seed with r back near 1.12.
"""
import numpy as np
from multiprocessing import Pool
from dataclasses import replace
from joint_feasibility import Problem
from spain_korea import BOX, carrat_box
import model as M
import noise as N

SEEDS = (1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1.95e-8, 1e-7, 1e-6)
PHI = 2.51


def box_seed(seed):
    out = []
    for b in carrat_box(BOX['ROK']):
        if b[0] == 'eps':
            out.append(('eps', 3.5, 3.5, 'lin'))
        elif b[0] in ('ell', 'iota'):
            out.append((b[0], seed, seed, 'log'))
        else:
            out.append(b)
    return tuple(out)


def _job(args):
    start, seed, sd = args
    if start == 0:
        cfg, y, sig = N.CFG['ROK'], N.DATA['ROK'], N.SIG['ROK']
    else:
        cfg = replace(N.CFG['ROK'], n_weeks=53 - start, score_weeks=None)
        y, sig = N.DATA['ROK'][start:], N.SIG['ROK'][start:]
    p = Problem(['ROK'], False, 3.5, {'ROK': sig},
                cfg={'ROK': cfg}, data={'ROK': y}, box={'ROK': box_seed(seed)})
    z = p.fit(p.sweep(sd))
    th = p.thetas(z)['ROK'][0]
    c = float(np.sum(p.residual(z) ** 2))
    r = M.derived(th, cfg)['r_per_week'][0]
    return start, seed, c, th[0], r


if __name__ == '__main__':
    jobs = [(st, s, sd) for st in (0, 9) for s in SEEDS for sd in (1, 2)]
    with Pool(32) as pool:
        out = pool.map(_job, jobs)
    for st, label in ((0, "ventana completa desde ISO 35"), (9, "arrancando en ISO 44 (44 semanas)")):
        best = {}
        for s0_, seed, c, reff, r in out:
            if s0_ == st and (seed not in best or c < best[seed][0]):
                best[seed] = (c, reff, r)
        print(f"\n{label}:  (umbral de indiferencia ~ {3.84*PHI:.0f})")
        cmin = min(v[0] for v in best.values())
        print(f"   {'semilla':>9} {'chi2':>8} {'dchi2':>7} {'Reff':>7} {'r':>7}")
        for seed in SEEDS:
            c, reff, r = best[seed]
            mark = '  <- 1 persona' if abs(seed - 1.95e-8) < 1e-10 else ''
            print(f"   {seed:9.0e} {c:8.1f} {c-cmin:7.1f} {reff:7.4f} {r:7.4f}{mark}")
