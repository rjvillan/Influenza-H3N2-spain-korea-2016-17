"""Spain and Korea with the same generation interval.

Two variants:
  A. (eps, gam) shared and free on the Carrat box, fitted jointly.
  B. (eps, gam) fixed at Carrat's central values, latency 2 d and infectious
     period 2 d (eps = gam = 3.5 /week, T_g = 4 d), each country fitted alone.
Both print the week-by-week residuals, which is where the interpretation lives:
with a common generation interval the misfit should concentrate at the peaks.
"""
import time
from multiprocessing import Pool

import numpy as np

import model as M
from joint_feasibility import Problem
from spain_korea import CFG, DATA, BOX, carrat_box, labels

EPS_C = GAM_C = 3.5


def _job(args):
    tag, regions, shared, gamma, scale, seed, boxes = args
    p = Problem(regions, shared, gamma, scale, cfg=CFG, data=DATA, box=boxes)
    z = p.fit(p.sweep(seed))
    rep = p.report(z)
    return tag, rep


def show(tag, rep):
    print(f"\n  {tag}")
    for r in ('ESP', 'ROK'):
        if f'theta_{r}' not in rep:
            continue
        t = rep[f'theta_{r}']; d = DATA[r]; y = M.simulate(t, CFG[r])[0]; lab = labels(r)
        print(f"    {r}: RMSE {rep[f'rmse_{r}']:.4f} ({100*rep[f'rmse_{r}']/d.max():.1f} % del pico)  "
              f"r = {rep[f'r_{r}']:.4f}  Reff = {t[0]:.4f}  eps = {t[1]:.3f}  gam = {t[2]:.3f}  "
              f"T_g = {7*(1/t[1]+1/t[2]):.2f} d  a = {t[5]:.3f}")
        rows = [(lab[i], d[i], y[i]) for i in range(len(d)) if d[i] > 0.04 * d.max() or y[i] > 0.04 * d.max()]
        print("      semana   dato  modelo  residuo")
        for l, dv, yv in rows:
            bar = ('+' if yv > dv else '-') * min(int(abs(yv - dv) / d.max() * 60), 30)
            print(f"      {l:>6} {dv:6.1f} {yv:7.1f} {yv-dv:+8.2f}  {bar}")


if __name__ == '__main__':
    print("\njoint_shared.py -- mismo intervalo generacional en Espana y Corea\n" + "-" * 90, flush=True)
    boxes = {k: carrat_box(b) for k, b in BOX.items()}
    scale = {'ESP': 4.5559, 'ROK': 1.3077}          # individual best RMSEs (spain_korea.log)
    fixed = {k: tuple(('eps', EPS_C, EPS_C, 'lin') if b[0] == 'eps' else b for b in bx)
             for k, bx in boxes.items()}
    jobs = ([('A: eps, gam compartidos y libres (caja de Carrat)', ['ESP', 'ROK'], True, None, scale, s, boxes)
             for s in range(5000, 5008)]
            + [('B: ESP con eps = gam = 3,5 (T_g = 4 d)', ['ESP'], False, GAM_C, None, s, fixed) for s in range(5100, 5108)]
            + [('B: ROK con eps = gam = 3,5 (T_g = 4 d)', ['ROK'], False, GAM_C, None, s, fixed) for s in range(5200, 5208)])
    t0 = time.perf_counter()
    with Pool(24) as pool:
        out = pool.map(_job, jobs)
    print(f"  {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s")
    best = {}
    for tag, rep in out:
        if tag not in best or rep['chi2_per_point'] < best[tag]['chi2_per_point']:
            best[tag] = rep
    for tag in dict.fromkeys(j[0] for j in jobs):
        show(tag, best[tag])
    a = best['A: eps, gam compartidos y libres (caja de Carrat)']
    print(f"\n  A: cociente Reff ROK/ESP = {a['Reff_ROK']/a['Reff_ESP']:.3f};  "
          f"coste de la biologia comun: ESP {100*(a['rmse_ESP']/scale['ESP']-1):+.1f} %, ROK {100*(a['rmse_ROK']/scale['ROK']-1):+.1f} %")
    b1 = best['B: ESP con eps = gam = 3,5 (T_g = 4 d)']; b2 = best['B: ROK con eps = gam = 3,5 (T_g = 4 d)']
    print(f"  B: cociente Reff ROK/ESP = {b2['Reff_ROK']/b1['Reff_ESP']:.3f};  "
          f"coste frente al individual: ESP {100*(b1['rmse_ESP']/scale['ESP']-1):+.1f} %, ROK {100*(b2['rmse_ROK']/scale['ROK']-1):+.1f} %")
