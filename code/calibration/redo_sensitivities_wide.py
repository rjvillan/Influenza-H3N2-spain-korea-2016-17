"""Robustness checks B, C, D, F redone with the definitive (wide) seed box.

final_sensitivities{,_CF}.py ran the Korean rows with the inherited 1e-9 lower
bound on ell, iota, which conditioned every Korean number (r = 1.12 instead of
1.31; redo_korea.log). Here the ROK box is the wide one (1e-12), PHI ROK = 1.98,
and the reference values are those of regen_artifacts.log:
    ESP r = 0.7000  Reff = 1.4400      ROK r = 1.3124  Reff = 1.8905
"""
import numpy as np
from dataclasses import replace
from multiprocessing import Pool

import model as M
import noise as N
from final_sensitivities import vb_box, sigma_rok, fit, profile_ci

PHI = {'ESP': 2.73, 'ROK': 1.98}
REF = {'ESP': (0.7000, 1.4400), 'ROK': (1.3124, 1.8905)}
LO = 1e-12

if __name__ == '__main__':
    der = lambda th, reg: M.derived(th, N.CFG[reg])['r_per_week'][0]
    pct = lambda v, ref: 100 * (v / ref - 1)

    print("Caja definitiva (ell, iota >= 1e-12), PHI ROK = 1.98\n", flush=True)
    print("B. ERROR RELATIVO SUPUESTO DE LA ILI COREANA (ref r = 1.3124, Reff = 1.8905)", flush=True)
    for rel in (0.01, 0.03, 0.05):
        sig = sigma_rok(rel)
        c0, th, _ = fit('ROK', sig, N.DATA['ROK'], vb_box('ROK', LO), seeds=(1, 2, 3, 4))
        phi = c0 / (53 - 5)
        _, _, ci = profile_ci('ROK', sig, N.DATA['ROK'], vb_box('ROK', LO), phi)
        r = der(th, 'ROK')
        print(f"   rel {100*rel:.0f} %: r = {r:.4f} ({pct(r, REF['ROK'][0]):+.2f} %)  Reff = {th[0]:.4f} "
              f"({pct(th[0], REF['ROK'][1]):+.2f} %)  phi = {phi:.2f}  IC95 x phi [{ci[0]:.4f}, {ci[1]:.4f}]", flush=True)

    print("\nC. DENOMINADOR COREANO: y' = y (1 + kappa f)", flush=True)
    y0 = N.DATA['ROK']; f = y0 / y0.max()
    for kappa in (0.0, 0.1, 0.25, 0.5):
        y = y0 * (1 + kappa * f); sig = N.SIG['ROK'] * (1 + kappa * f)
        c0, th, _ = fit('ROK', sig, y, vb_box('ROK', LO), seeds=(1, 2, 3, 4))
        r = der(th, 'ROK')
        print(f"   kappa {kappa:.2f}: r = {r:.4f} ({pct(r, REF['ROK'][0]):+.2f} %)  Reff = {th[0]:.4f} "
              f"({pct(th[0], REF['ROK'][1]):+.2f} %)", flush=True)

    print("\nD. MAPA DE OBSERVACION 'INSTANT' (variante B, series ponderadas)", flush=True)
    saved = dict(N.CFG)
    for reg in ('ESP', 'ROK'):
        N.CFG[reg] = replace(saved[reg], observation='instant')
        c0, th, _ = fit(reg, N.SIG[reg], N.DATA[reg], vb_box(reg, LO), seeds=(1, 2, 3, 4))
        r = der(th, reg)
        print(f"   {reg}: r = {r:.4f} ({pct(r, REF[reg][0]):+.2f} %)  Reff = {th[0]:.4f} "
              f"({pct(th[0], REF[reg][1]):+.2f} %)   (integral: {REF[reg][0]:.4f}, {REF[reg][1]:.4f})", flush=True)
        N.CFG[reg] = saved[reg]

    print("\nF. TRUNCAR COREA (cruda, 27 semanas) EN VEZ DE PONDERAR", flush=True)
    cfg_t = M.Config(region='ROK', n_weeks=M.ROK_CUT_INDEX, weighting='none')
    y_t = M.observed(cfg_t); sig_t = np.ones_like(y_t)
    N.CFG['ROK'] = cfg_t
    c0, th, _ = fit('ROK', sig_t, y_t, vb_box('ROK', LO), seeds=(1, 2, 3, 4))
    print(f"   truncada: r = {M.derived(th, cfg_t)['r_per_week'][0]:.4f}  Reff = {th[0]:.4f}   "
          f"(ponderada, caja definitiva: {REF['ROK'][0]:.4f}, {REF['ROK'][1]:.4f})", flush=True)
