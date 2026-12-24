"""Sensitivities D (instant map) and F (truncated raw Korea) with the wide seed
box, so every number in the draft shares the same footing."""
import numpy as np
from multiprocessing import Pool
from dataclasses import replace
from redo_korea import VB, WIDE
from joint_feasibility import Problem
import model as M
import noise as N

def _fit(args):
    tag, cfg, y, sig, box, sd = args
    box = {tag: box} if not isinstance(box, dict) else box
    p = Problem([tag], False, 3.5, {tag: sig}, cfg={tag: cfg}, data={tag: y}, box=box)
    z = p.fit(p.sweep(sd))
    th = p.thetas(z)[tag][0]
    return tag, float(np.sum(p.residual(z)**2)), th, M.derived(th, cfg)['r_per_week'][0]

if __name__ == '__main__':
    jobs = []
    for reg in ('ESP', 'ROK'):
        cfg = replace(N.CFG[reg], observation='instant')
        for s in (1, 2, 3, 4):
            jobs.append((f'D_{reg}', cfg, N.DATA[reg], N.SIG[reg], VB[reg], s))
    cfg_t = M.Config(region='ROK', n_weeks=M.ROK_CUT_INDEX, weighting='none')
    y_t = M.observed(cfg_t)
    for s in (1, 2, 3, 4):
        jobs.append(('F_ROK', cfg_t, y_t, np.ones_like(y_t), VB['ROK'], s))
    with Pool(12) as pool:
        out = pool.map(_fit, jobs)
    best = {}
    for tag, c, th, r in out:
        if tag not in best or c < best[tag][0]:
            best[tag] = (c, th, r)
    for tag in ('D_ESP', 'D_ROK', 'F_ROK'):
        c, th, r = best[tag]
        print(f"{tag}: r = {r:.4f}  Reff = {th[0]:.4f}")
