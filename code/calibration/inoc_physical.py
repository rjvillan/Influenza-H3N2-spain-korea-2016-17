"""Variant B with the PHYSICAL inoculum bound: at least one infected person.

I0 >= 1 implies iota = I0/S0 >= 1/S0 >= 1/N -- the weakest version (s0 = 1),
imposable without knowing s0. The generic 1e-9 box sat below it (0.05 persons
for Korea), and the A-sensitivity showed Reff trades off against the seed along
a soft valley, so the seed bound acts as a hidden constraint: it must be the
physical one. Populations (to double-check): Spain 1-1-2016 ~46.44e6 (INE),
Korea 2016 ~51.2e6 (KOSIS).
"""
import numpy as np
from multiprocessing import Pool
from final_sensitivities import vb_box, fit, GRID, PHI, _pfit
import model as M
import noise as N

N_POP = {'ESP': 46.44e6, 'ROK': 51.2e6}

if __name__ == '__main__':
    for reg in ('ESP', 'ROK'):
        lo = 1.0 / N_POP[reg]
        box = vb_box(reg, inoc_lo=lo)
        c0, th, _ = fit(reg, N.SIG[reg], N.DATA[reg], box, seeds=(1, 2, 3, 4, 5, 6))
        jobs = [(reg, N.SIG[reg], N.DATA[reg], box, th[0] * x) for x in GRID]
        with Pool(21) as pool:
            out = pool.starmap(_pfit, jobs)
        reffs = np.array([o[0] for o in out]); chi2 = np.array([o[1] for o in out])
        d = chi2 - min(chi2.min(), c0)
        ok = reffs[d <= 3.84 * PHI[reg]]
        r = M.derived(th, N.CFG[reg])['r_per_week'][0]
        print(f"{reg}: cota fisica iota >= {lo:.2e}  ->  r = {r:.4f}  Reff = {th[0]:.4f}  "
              f"IC95 x phi [{ok.min():.4f}, {ok.max():.4f}]  ell = {th[3]:.2e}  iota = {th[4]:.2e}", flush=True)
