"""Korea redone with the wide seed box [1e-12, 1e-3].

The 1e-9 lower bound used so far conditioned every Korean number (dchi2 = 25
against the free optimum at ~1e-10; see seed_profile.log). The seed is an
effective nuisance encoding the seeding time, so its box must not bind.
Part 1: variant-B fit + fine Reff profile -> corrected Reff, r, phi, CI.
Part 2: T_g profile (grid 1.5-8 d) and joint LR test with the wide box.
"""
import numpy as np
from multiprocessing import Pool
from joint_feasibility import Problem
from spain_korea import BOX, carrat_box
import model as M
import noise as N

WIDE = {}
for reg in ('ESP', 'ROK'):
    WIDE[reg] = tuple((b[0], 1e-12, 1e-3, 'log') if b[0] in ('ell', 'iota') else b
                      for b in carrat_box(BOX[reg]))
VB = {reg: tuple(('eps', 3.5, 3.5, 'lin') if b[0] == 'eps' else b for b in WIDE[reg])
      for reg in ('ESP', 'ROK')}
GRID_R = np.linspace(0.94, 1.10, 25)
TGS = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0)


def problem(reg, box, gamma, reff=None):
    bx = tuple(('Reff0', reff, reff, 'lin') if (reff and b[0] == 'Reff0') else b for b in box)
    return Problem([reg], False, gamma, {reg: N.SIG[reg]},
                   cfg={reg: N.CFG[reg]}, data={reg: N.DATA[reg]}, box={reg: bx})


def _fit(args):
    reg, box, gamma, reff, sd = args
    p = problem(reg, box, gamma, reff)
    z = p.fit(p.sweep(sd))
    return float(np.sum(p.residual(z) ** 2)), p.thetas(z)['ROK' if reg == 'ROK' else reg][0]


def _tg(args):
    tg, sd = args
    k = 14.0 / tg
    box = tuple(('eps', k, k, 'lin') if b[0] == 'eps' else b for b in WIDE['ROK'])
    c, th = _fit(('ROK', box, k, None, sd))
    return tg, c, th


if __name__ == '__main__':
    # Part 1: variant-B optimum and Reff profile
    with Pool(8) as pool:
        outs = pool.map(_fit, [('ROK', VB['ROK'], 3.5, None, s) for s in range(1, 9)])
    c0, th0 = min(outs, key=lambda o: o[0])
    phi = c0 / (53 - 5)
    r0 = M.derived(th0, N.CFG['ROK'])['r_per_week'][0]
    print(f"ROK caja ancha, T_g = 4: chi2 = {c0:.1f}  phi = {phi:.2f}  Reff = {th0[0]:.4f}  "
          f"r = {r0:.4f}  ell = {th0[3]:.1e}  iota = {th0[4]:.1e}", flush=True)
    with Pool(25) as pool:
        prof = pool.map(_fit, [('ROK', VB['ROK'], 3.5, th0[0] * x, 1) for x in GRID_R])
    reffs = th0[0] * GRID_R
    d = np.array([p[0] for p in prof]) - min(c0, min(p[0] for p in prof))
    for thr, tag in ((3.84, 'nominal'), (3.84 * phi, 'x phi')):
        ok = reffs[d <= thr]
        print(f"   Reff IC95 {tag}: [{ok.min():.4f}, {ok.max():.4f}]", flush=True)
    print("   perfil:", "  ".join(f"{x:.2f}:{v:.1f}" for x, v in zip(GRID_R, d)), flush=True)

    # Part 2: T_g profile with the wide box
    with Pool(36) as pool:
        out = pool.map(_tg, [(tg, sd) for tg in TGS for sd in (1, 2, 3)])
    best = {}
    for tg, c, th in out:
        if tg not in best or c < best[tg][0]:
            best[tg] = (c, th)
    cmin = min(v[0] for v in best.values())
    print(f"\nperfil T_g ROK (caja ancha):  umbral x phi = {3.84*phi:.1f}")
    print(f"   {'T_g':>4} {'dchi2':>7} {'Reff':>7} {'r':>7} {'iota':>9}")
    for tg in TGS:
        c, th = best[tg]
        r = M.derived(th, N.CFG['ROK'])['r_per_week'][0]
        print(f"   {tg:4.1f} {c-cmin:7.1f} {th[0]:7.3f} {r:7.3f} {th[4]:9.1e}", flush=True)
    ok = [tg for tg in TGS if best[tg][0] - cmin <= 3.84 * phi]
    print(f"   T_g 95% x phi: [{min(ok):.1f}, {max(ok):.1f}] d")


def _lr(args):
    tag, shared_gamma_free, sd = args
    regs = ['ESP', 'ROK'] if tag == 'JOINT' else [tag]
    wide_free = {r: tuple(('eps', 7/4, 21.0, 'lin') if b[0] == 'eps' else
                          ('gam', 7/3, 21.0, 'lin') if b[0] == 'gam' else b
                          for b in WIDE[r]) for r in regs}
    p = Problem(regs, tag == 'JOINT', None, {r: N.SIG[r] for r in regs},
                cfg={r: N.CFG[r] for r in regs}, data={r: N.DATA[r] for r in regs},
                box=wide_free)
    z = p.fit(p.sweep(sd))
    return tag, float(np.sum(p.residual(z) ** 2)), p.report(z)
