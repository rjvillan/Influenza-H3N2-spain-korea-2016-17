"""Robustness rows C (Korean denominator), D (instant observation) and F
(truncated raw Korea) with the definitive seed box, all fits in one Pool.
Reference (regen_artifacts.log): ESP r 0.7000 Reff 1.4400; ROK r 1.3124 Reff 1.8905."""
import numpy as np
from dataclasses import replace
from multiprocessing import Pool
import model as M
import noise as N
from joint_feasibility import Problem
from final_sensitivities import vb_box

REF = {'ESP': (0.7000, 1.4400), 'ROK': (1.3124, 1.8905)}
LO = 1e-12

def _fit(args):
    tag, reg, cfg, y, sig, sd = args
    p = Problem([reg], False, 3.5, {reg: sig}, cfg={reg: cfg}, data={reg: y}, box={reg: vb_box(reg, LO)})
    z = p.fit(p.sweep(1000 * sd + 17))
    th = p.thetas(z)[reg][0]
    return tag, float(np.sum(p.residual(z) ** 2)), th, M.derived(th, cfg)['r_per_week'][0]

if __name__ == '__main__':
    jobs = []
    y0 = N.DATA['ROK']; f = y0 / y0.max()
    for kappa in (0.0, 0.1, 0.25, 0.5):
        for sd in (1, 2, 3, 4):
            jobs.append((('C', kappa), 'ROK', N.CFG['ROK'], y0 * (1 + kappa * f), N.SIG['ROK'] * (1 + kappa * f), sd))
    for reg in ('ESP', 'ROK'):
        for sd in (1, 2, 3, 4):
            jobs.append((('D', reg), reg, replace(N.CFG[reg], observation='instant'), N.DATA[reg], N.SIG[reg], sd))
    cfg_t = M.Config(region='ROK', n_weeks=M.ROK_CUT_INDEX, weighting='none')
    y_t = M.observed(cfg_t)
    for sd in (1, 2, 3, 4):
        jobs.append((('F', 'ROK'), 'ROK', cfg_t, y_t, np.ones_like(y_t), sd))
    with Pool(len(jobs)) as pool:
        out = pool.map(_fit, jobs)
    best = {}
    for tag, c, th, r in out:
        if tag not in best or c < best[tag][0]:
            best[tag] = (c, th, r)
    pct = lambda v, ref: 100 * (v / ref - 1)
    print("Caja definitiva (ell, iota >= 1e-12)\n\nC. DENOMINADOR COREANO: y' = y (1 + kappa f)")
    for kappa in (0.0, 0.1, 0.25, 0.5):
        c, th, r = best[('C', kappa)]
        print(f"   kappa {kappa:.2f}: r = {r:.4f} ({pct(r, REF['ROK'][0]):+.2f} %)  Reff = {th[0]:.4f} ({pct(th[0], REF['ROK'][1]):+.2f} %)")
    print("\nD. MAPA DE OBSERVACION 'INSTANT' (variante B, series ponderadas)")
    for reg in ('ESP', 'ROK'):
        c, th, r = best[('D', reg)]
        print(f"   {reg}: r = {r:.4f} ({pct(r, REF[reg][0]):+.2f} %)  Reff = {th[0]:.4f} ({pct(th[0], REF[reg][1]):+.2f} %)   (integral: {REF[reg][0]:.4f}, {REF[reg][1]:.4f})")
    c, th, r = best[('F', 'ROK')]
    print(f"\nF. TRUNCAR COREA (cruda, 27 semanas) EN VEZ DE PONDERAR\n   truncada: r = {r:.4f}  Reff = {th[0]:.4f}   (ponderada, caja definitiva: {REF['ROK'][0]:.4f}, {REF['ROK'][1]:.4f})")
