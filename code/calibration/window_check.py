"""Korea fitted over the Spanish window (ISO 40/2016 - 20/2017, 33 weeks).

Question raised by JC (13-XII-2026): Spain is fitted on its official season
(40-20, 33 weeks) and Korea on the full year (35-35, 53 weeks). The flat Korean
weeks outside the wave lower phi = chi2/(n-5) and lengthen the lead time that
the seed must encode. Here the Korean series (ILI x positivity A, same sigma)
is cut to the Spanish window (indices 5..37 of the 53-week series), the model
is integrated from ISO 40 and the reference protocol is applied: eight sweeps
+ TRF, best kept, then the Reff profile with the phi-inflated threshold.
"""
import sys, time
sys.path.insert(0, ".")
import numpy as np
from multiprocessing import Pool
import model as M
import noise as N
from joint_feasibility import Problem
from redo_korea import VB

LO, HI = 5, 38                      # ISO 40/2016 .. 20/2017 inside the 53-week ROK series
CFG33 = M.Config(region='ROK', n_weeks=HI - LO, weighting='fluA')
DATA33 = N.DATA['ROK'][LO:HI]
SIG33 = N.SIG['ROK'][LO:HI]
GRID = np.linspace(0.90, 1.10, 25)


def problem(reff=None):
    bx = tuple(('Reff0', reff, reff, 'lin') if (reff and b[0] == 'Reff0') else b for b in VB['ROK'])
    return Problem(['ROK'], False, 3.5, {'ROK': SIG33}, cfg={'ROK': CFG33},
                   data={'ROK': DATA33}, box={'ROK': bx})


def _fit(args):
    reff, sd = args
    p = problem(reff)
    z = p.fit(p.sweep(sd))
    th = p.thetas(z)['ROK'][0]
    return float(np.sum(p.residual(z) ** 2)), th


if __name__ == '__main__':
    t0 = time.perf_counter()
    assert abs(DATA33.max() - N.DATA['ROK'].max()) < 1e-12 and int(DATA33.argmax()) == 16 - LO
    print(f"ventana ISO 40/2016-20/2017: n = {len(DATA33)}, pico {DATA33.max():.1f} en indice {int(DATA33.argmax())} (ISO 51/2016)")
    with Pool(8) as pool:
        outs = pool.map(_fit, [(None, s) for s in range(1, 9)])
    for s, (c, th) in enumerate(outs, 1):
        r = M.derived(th, CFG33)['r_per_week'][0]
        print(f"  seed {s}: chi2 {c:9.4f}  Reff {th[0]:.5f}  r {r:.5f}  ell {th[3]:.2e} iota {th[4]:.2e}  a {th[5]:.4f}  Pi {th[6]:.2f}")
    c0, th0 = min(outs, key=lambda o: o[0])
    n = len(DATA33); phi = c0 / (n - 5)
    r0 = M.derived(th0, CFG33)['r_per_week'][0]
    # reference values of the 53-week fit (eight_runs.log / Table 3)
    REF = dict(chi2=95.2228, Reff=1.89052, r=1.31237, phi=95.2228 / 48)
    print(f"\nmejor: chi2 {c0:.4f}  phi {phi:.3f} (53 semanas: {REF['phi']:.3f})")
    print(f"  Reff {th0[0]:.4f} vs {REF['Reff']:.4f}: {100*(th0[0]/REF['Reff']-1):+.2f} %")
    print(f"  r    {r0:.4f} vs {REF['r']:.4f}: {100*(r0/REF['r']-1):+.2f} %")
    print(f"  ell {th0[3]:.2e}  iota {th0[4]:.2e}  (53 semanas: 1.1e-10, 1.7e-11)")
    with Pool(25) as pool:
        prof = pool.map(_fit, [(th0[0] * x, 1) for x in GRID])
    reffs = th0[0] * GRID
    chis = np.array([p[0] for p in prof])
    d = chis - min(c0, chis.min())
    for thr, tag in ((3.84, 'nominal'), (3.84 * phi, 'x phi')):
        ok = reffs[d <= thr]
        print(f"  Reff IC95 {tag}: [{ok.min():.4f}, {ok.max():.4f}]  (53 semanas x phi: [1.815, 1.979])")
    print("  perfil:", "  ".join(f"{x:.2f}:{v:.1f}" for x, v in zip(GRID, d)))
    print(f"\ntotal {time.perf_counter()-t0:.0f} s")
