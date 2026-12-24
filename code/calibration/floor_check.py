"""Sensitivity to the error floor (JC, 13-XII-2026).

The weekly error sigma_k of noise.py carries a floor of 0.5 % of the peak of
the fitted series. Here the floor is set to 0.1 %, 0.5 % (reference) and 2 %
of the peak, everything else unchanged (reference window, T_g = 4 d, split
one half, wide seed box), and the reference protocol is applied: eight sweeps
+ TRF, best kept; for Korea also the Reff profile with the phi-inflated
threshold. Reported: chi2, phi, Reff, r and (Korea) the 95 % interval.
"""
import sys, time
sys.path.insert(0, ".")
import numpy as np
from multiprocessing import Pool
import model as M
import noise as N
from joint_feasibility import Problem
from redo_korea import VB

FLOORS = (0.001, 0.005, 0.02)
GRID = np.linspace(0.90, 1.10, 25)
NW = {'ESP': 33, 'ROK': 53}


def sigma_floor(region, floor):
    ili, f, ft, n, cases = N.base_series(region)
    y = ili * f
    var_f = ft * (1 - ft) / np.where(n > 0, n, 1)
    var_ili = ili ** 2 / np.maximum(cases, 1) if cases is not None else (N.REL_ROK * ili) ** 2
    return np.sqrt(ili ** 2 * var_f + f ** 2 * var_ili + (floor * y.max()) ** 2)


def problem(region, floor, reff=None):
    bx = tuple(('Reff0', reff, reff, 'lin') if (reff and b[0] == 'Reff0') else b for b in VB[region])
    return Problem([region], False, 3.5, {region: sigma_floor(region, floor)},
                   cfg={region: N.CFG[region]}, data={region: N.DATA[region]}, box={region: bx})


def _fit(args):
    region, floor, reff, sd = args
    p = problem(region, floor, reff)
    z = p.fit(p.sweep(sd))
    th = p.thetas(z)[region][0]
    return region, floor, reff, sd, float(np.sum(p.residual(z) ** 2)), th


if __name__ == '__main__':
    t0 = time.perf_counter()
    for reg in ('ESP', 'ROK'):
        s = {fl: sigma_floor(reg, fl) for fl in FLOORS}
        print(f"{reg}: suelo 0.5 % = {0.005*N.DATA[reg].max():.3f}; semanas en las que el suelo supera la mitad de sigma: "
              + ", ".join(f"{fl*100:g} %: {int(np.sum((fl*N.DATA[reg].max())**2 > 0.5*s[fl]**2))}/{NW[reg]}" for fl in FLOORS))
    jobs = [(reg, fl, None, sd) for reg in ('ESP', 'ROK') for fl in FLOORS for sd in range(1, 9)]
    with Pool(16) as pool:
        outs = pool.map(_fit, jobs)
    best = {}
    for reg, fl, _, sd, c, th in outs:
        k = (reg, fl)
        best.setdefault(k, []).append((c, th))
    REF = {'ESP': (1.44001, 0.70001), 'ROK': (1.89052, 1.31237)}
    print(f"\n{'reg':>4} {'suelo':>6} {'chi2':>9} {'phi':>6} {'Reff':>8} {'dReff%':>7} {'r':>8} {'dr%':>7}  arranques en el mismo optimo")
    for reg in ('ESP', 'ROK'):
        for fl in FLOORS:
            runs = sorted(best[(reg, fl)], key=lambda o: o[0])
            c, th = runs[0]
            same = sum(1 for cc, _ in runs if cc - c < 0.01)
            r = M.derived(th, N.CFG[reg])['r_per_week'][0]
            phi = c / (NW[reg] - 5)
            print(f"{reg:>4} {fl*100:5.1f}% {c:9.3f} {phi:6.3f} {th[0]:8.4f} {100*(th[0]/REF[reg][0]-1):+7.2f} {r:8.4f} {100*(r/REF[reg][1]-1):+7.2f}  {same}/8")
            best[(reg, fl)] = (c, th, phi)
    # Korea profiles
    pj = [('ROK', fl, best[('ROK', fl)][1][0] * x, 1) for fl in FLOORS for x in GRID]
    with Pool(25) as pool:
        prof = pool.map(_fit, pj)
    print("\nCorea, intervalo 95 % de Reff por perfil (umbral 3.84 x phi):")
    for fl in FLOORS:
        c0, th0, phi = best[('ROK', fl)]
        chis = np.array([o[4] for o in prof if o[1] == fl])
        reffs = th0[0] * GRID
        d = chis - min(c0, chis.min())
        ok = reffs[d <= 3.84 * phi]
        okn = reffs[d <= 3.84]
        print(f"  suelo {fl*100:g} %: phi {phi:.3f}  IC x phi [{ok.min():.4f}, {ok.max():.4f}] (anchura {ok.max()-ok.min():.4f})  nominal [{okn.min():.4f}, {okn.max():.4f}]")
    print(f"\ntotal {time.perf_counter()-t0:.0f} s")
