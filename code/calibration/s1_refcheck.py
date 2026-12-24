"""S1 addendum: which side owns the 3e-7 plateau seen for Korea in s1_numerics.log
(RK4 at 48 and 96 steps/week against LSODA at rtol 1e-13)? Compare RK4 at
48 steps/week with (a) RK4 at 384 steps/week (self-convergence, Richardson
error 2^-12 ~ 2e-4 of the 48-step error) and (b) DOP853 at rtol 1e-13; then
LSODA against DOP853.
"""
from dataclasses import replace
import numpy as np
from scipy.integrate import solve_ivp
import model as M
import noise as N

TH = np.load('../../figures/variant_B_thetas.npz')


def dop853(theta, cfg):
    y0, coef, baseline, scale = M._unpack(theta[None, :], cfg)
    coef_j = tuple(c[0] if np.ndim(c) else c for c in coef)
    rhs = lambda t, y: M._rhs(y[:, None], coef_j, cfg)[:, 0]
    sol = solve_ivp(rhs, [0.0, float(cfg.n_weeks)], y0[:, 0], t_eval=np.arange(cfg.n_weeks + 1.0),
                    method='DOP853', rtol=1e-13, atol=1e-18)
    return baseline[0] + scale[0] * np.diff(sol.y[3])


for region in ('ESP', 'ROK'):
    cfg, th = N.CFG[region], TH[region]
    y48 = M.simulate(th, cfg)[0]
    y384 = M.simulate(th, replace(cfg, steps_per_week=384))[0]
    yl = M.simulate(th, replace(cfg, integrator='lsoda'))[0]
    yd = dop853(th, cfg)
    sc = np.abs(y48).max()
    print(f"[{region}] max rel. diff:  RK4(48) vs RK4(384) {np.abs(y48-y384).max()/sc:.2e}   RK4(48) vs DOP853 {np.abs(y48-yd).max()/sc:.2e}"
          f"   RK4(384) vs DOP853 {np.abs(y384-yd).max()/sc:.2e}   LSODA vs DOP853 {np.abs(yl-yd).max()/sc:.2e}")

print("\nOrder of convergence against DOP853 (rtol 1e-13):")
for region in ('ESP', 'ROK'):
    cfg, th = N.CFG[region], TH[region]
    yd = dop853(th, cfg); sc = np.abs(yd).max(); prev = None; out = []
    for spw in (6, 12, 24, 48, 96, 192):
        rel = np.abs(M.simulate(th, replace(cfg, steps_per_week=spw))[0] - yd).max() / sc
        out.append(f"{spw}: {rel:.2e}" + (f" (x{prev/rel:.1f}, order {np.log2(prev/rel):.2f})" if prev else ""))
        prev = rel
    print(f"  [{region}] " + "   ".join(out))

print("\nMost extreme point ever fitted: the likelihood-ratio corner, eps = gam = 21/week (latency and contagious period of 8 h), Reff 1.066, Spanish seed and scale:")
cfg = N.CFG['ESP']; th = TH['ESP'].copy(); th[0], th[1], th[2] = 1.066, 21.0, 21.0
yd = dop853(th, cfg); sc = np.abs(yd).max()
for spw in (12, 24, 48, 96):
    rel = np.abs(M.simulate(th, replace(cfg, steps_per_week=spw))[0] - yd).max() / sc
    print(f"  {spw} steps/week: max rel. error {rel:.2e}")
y0, coef, _, _ = M._unpack(th[None, :], cfg); traj = M._integrate_rk4(y0, coef, cfg)
lam = []
for uu, ww in zip(traj[0][0], traj[2][0]):
    J = np.array([[-th[0]*th[2]*ww, 0, -th[0]*th[2]*uu], [th[0]*th[2]*ww, -th[1], th[0]*th[2]*uu], [0, th[1], -th[2]]])
    lam.append(np.abs(np.linalg.eigvals(J)).max())
print(f"  |lambda|max along that trajectory {max(lam):.2f}/week -> |h lambda| = {max(lam)/48:.3f}; max w along it {traj[2][0].max():.3f}")
