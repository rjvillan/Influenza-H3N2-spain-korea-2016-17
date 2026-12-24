"""Which part of the series carries the information, and what does trimming cost?

The initial tail of the CVA series is noisy: weeks 40-48/2016 run 2.2, 1.8, 12.0,
3.0, 11.6, 11.5, 8.2, 21.6, 22.6, and the digitisation declares that below 2 per
100,000 the values only indicate an order of magnitude. There is a good case for
dropping it.

The final tail is the opposite: it is where the decay rate lives, and the decay
is the only thing that separates the generation interval from the growth rate.
The growth phase on its own determines r and nothing else -- infinitely many
(eps, gam) reproduce the same exponential -- so trimming the decay should make
T_g, and with it Reff(0), less determined, not more.

That is the claim this script measures. For each window it fits twice: once with
gamma inside the Carrat bound, once with the bound relaxed to 21/week. The error
is flat along that direction, so the gap between the two Reff(0) values is not a
fitting artefact: it is how much of the reported Reff(0) comes from the prior box
rather than from the data. Wider gap, less information in the window.

Every fit is an independent multi-start over the whole box. Nothing is seeded.
"""

from __future__ import annotations

import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
from scipy.stats.qmc import Halton

import calibrate as C
import model as M

N_STARTS = 12
GAMMA_RELAXED = 21.0

#: (label, first scored week index, last+1). The series runs 40/2016 to 20/2017.
WINDOWS = (
    ('completa            40/16-20/17', 0, 33),
    ('sin cola inicial    49/16-20/17', 9, 33),
    ('sin cola final      40/16-08/17', 0, 21),
    ('sin ninguna cola    49/16-08/17', 9, 21),
    ('crecimiento y pico  49/16-04/17', 9, 17),
)


def _fit(args):
    lo, hi, gmax, z0 = args
    C.CFG = replace(M.PRODUCTION, score_weeks=(lo, hi))
    C.DATA = M.observed(C.CFG)
    box = list(C.BOX)
    box[2] = ('gam', M.GAM_BOUNDS[0], gmax, 'lin')
    C.BOX = tuple(box)
    err, z = C.refine(z0)
    return err, C.to_theta(z)[0]


def study():
    starts = Halton(d=7, scramble=True, seed=31415).random(n=N_STARTS)
    jobs = [(lo, hi, gmax, z0)
            for _, lo, hi in WINDOWS
            for gmax in (M.GAM_BOUNDS[1], GAMMA_RELAXED)
            for z0 in starts]

    t0 = time.perf_counter()
    with Pool(64) as pool:
        out = pool.map(_fit, jobs)
    print(f"  {len(jobs)} ajustes en {time.perf_counter()-t0:.0f} s\n")

    print(f"  {'ventana':34} {'n':>3} {'RMSE':>8} "
          f"{'R_eff(0)':>9} {'T_g dias':>9}   {'con gamma <= 21':>26}")
    print("  " + "-" * 104)

    rows = []
    k = 0
    for label, lo, hi in WINDOWS:
        best = {}
        for gmax in (M.GAM_BOUNDS[1], GAMMA_RELAXED):
            chunk = out[k:k + N_STARTS]
            k += N_STARTS
            best[gmax] = min(chunk, key=lambda r: r[0])
        e0, t_carrat = best[M.GAM_BOUNDS[1]]
        e1, t_free = best[GAMMA_RELAXED]
        drift = abs(t_free[0] - t_carrat[0]) / t_carrat[0]
        rows.append((label, hi - lo, e0, t_carrat, t_free, drift))
        print(f"  {label:34} {hi-lo:3d} {e0:8.4f} "
              f"{t_carrat[0]:9.4f} {7*(1/t_carrat[1]+1/t_carrat[2]):9.3f}   "
              f"R_eff {t_free[0]:6.4f}  T_g {7*(1/t_free[1]+1/t_free[2]):5.2f}  "
              f"deriva {100*drift:5.1f} %")

    print("\n  La columna 'deriva' es lo que importa: cuanto se mueve R_eff(0)")
    print("  al soltar una cota que no cuesta error. Es la parte de R_eff(0)")
    print("  que pone la caja de Carrat y no ponen los datos.\n")

    print(f"  {'ventana':34} {'ataque sobre susceptibles':>26} {'con gamma <= 21':>18}")
    print("  " + "-" * 82)
    for label, n, e0, t_carrat, t_free, drift in rows:
        cfg = M.PRODUCTION
        c0 = M.derived(t_carrat, cfg)['attack_rate_susceptible'][0]
        c1 = M.derived(t_free, cfg)['attack_rate_susceptible'][0]
        print(f"  {label:34} {100*c0:25.2f} % {100*c1:17.2f} %")
    return rows


if __name__ == '__main__':
    print("\nwindow_study.py -- que aporta cada tramo de la serie\n" + "-" * 106)
    study()
