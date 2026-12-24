"""Diagnostic only: how hard is the Carrat upper bound on gamma binding?
Refits with the bound progressively relaxed. The production box does not change.
"""
import numpy as np
import calibrate as C

for gmax in (7.0, 10.0, 14.0, 21.0):
    box = list(C.BOX)
    box[2] = ('gam', 7 / 3, gmax, 'lin')
    C.BOX = tuple(box)
    best = None
    for z0 in (np.full(7, 0.5), np.full(7, 0.35), np.full(7, 0.65)):
        e, z = C.refine(z0)
        if best is None or e < best[0]:
            best = (e, C.to_theta(z)[0])
    e, t = best
    print(f"  gamma <= {gmax:5.1f}:  RMSE {e:.4f}   gamma = {t[2]:6.3f}  "
          f"1/gamma = {7/t[2]:5.2f} dias   eps = {t[1]:6.3f}  "
          f"1/eps = {7/t[1]:5.2f} dias   T_g = {7*(1/t[1]+1/t[2]):5.2f} dias  "
          f"R_eff(0) = {t[0]:.4f}", flush=True)
