"""The three checks behind the Spain-Korea vs CVA-Korea decision:
Spain's national growth rate r against CVA's 0.60, on the raw ILI and on the
influenza-A-weighted series, for all three series (ESP, CVA, ROK).

Each fit: constant baseline, Carrat box, independent multi-start (sweep +
trust-region refinement), 8 starts. Weighting: ILI x FluNet influenza-A
positivity (sentinel for Spain; national Spanish sentinel as the CVA proxy;
FluNet KOR for Korea).
"""
import time
from multiprocessing import Pool

import numpy as np

import model as M
from joint_feasibility import Problem

CASES = {}
for w in ('none', 'fluA'):
    CASES[f'ESP_{w}'] = M.Config(region='ESP', weighting=w)
    CASES[f'CVA_{w}'] = M.Config(region='CVA', weighting=w)
    CASES[f'ROK_{w}'] = M.Config(region='ROK', n_weeks=M.ROK_CUT_INDEX, weighting=w)

BOXES = {}
for name, cfg in CASES.items():
    a_hi = 10.0 if cfg.region == 'ROK' else 30.0
    pi_lo = 1e1 if cfg.region == 'ROK' else 1e2
    BOXES[name] = (('Reff0', 0.5, 5.0, 'lin'), ('eps', *M.EPS_BOUNDS, 'lin'),
                   ('gam', *M.GAM_BOUNDS, 'lin'), ('ell', 1e-9, 1e-3, 'log'),
                   ('iota', 1e-9, 1e-3, 'log'), ('a', 0.0, a_hi, 'lin'),
                   ('Pi', pi_lo, 1e5, 'log'))


def _job(args):
    name, seed = args
    cfg = CASES[name]
    p = Problem([name], False, None, None,
                cfg={name: cfg}, data={name: M.observed(cfg)}, box={name: BOXES[name]})
    return name, p.report(p.fit(p.sweep(seed)))


if __name__ == '__main__':
    print("\nnational_check.py -- r y ajuste, series crudas y ponderadas por positividad A\n" + "-" * 96)
    jobs = [(n, s) for n in CASES for s in range(2000, 2008)]
    t0 = time.perf_counter()
    with Pool(48) as pool:
        out = pool.map(_job, jobs)
    print(f"  {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s\n")
    best = {}
    for name, rep in out:
        if name not in best or rep['chi2_per_point'] < best[name]['chi2_per_point']:
            best[name] = rep
    print(f"  {'serie':10} {'n':>3} {'pico dato':>9} {'pico mod':>8} {'RMSE':>8} {'rmse/pico':>9} "
          f"{'r /sem':>7} {'T2 dias':>8} {'Reff':>7} {'eps':>6} {'gam':>6} {'a':>7} {'Pi':>8}")
    print("  " + "-" * 118)
    for name in CASES:
        cfg = CASES[name]; d = M.observed(cfg); b = best[name]; t = b[f'theta_{name}']
        wk, yr, _ = (M.load_cva() if cfg.region == 'CVA' else M.load_esp() if cfg.region == 'ESP' else M.load_rok())
        pk = int(d.argmax()); pm = b[f'peak_week_{name}']
        r = b[f'r_{name}']
        flag = ' *' if (abs(t[1]-M.EPS_BOUNDS[0])<1e-4 or abs(t[1]-M.EPS_BOUNDS[1])<1e-4 or abs(t[2]-M.GAM_BOUNDS[1])<1e-4) else ''
        print(f"  {name:10} {cfg.n_weeks:3d} {f'{wk[pk]}/{yr[pk]%100:02d}':>9} {f'{wk[pm]}/{yr[pm]%100:02d}':>8} "
              f"{b[f'rmse_{name}']:8.3f} {b[f'rmse_{name}']/d.max():9.3f} {r:7.3f} {7*np.log(2)/r:8.2f} "
              f"{t[0]:7.3f} {t[1]:6.2f} {t[2]:6.2f} {t[5]:7.2f} {t[6]:8.0f}{flag}")
    print("\n  (* = eps o gam en una cota de Carrat)")
