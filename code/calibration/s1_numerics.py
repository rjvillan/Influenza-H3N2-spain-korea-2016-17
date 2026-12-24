"""S1 of the supplement: numerical verifications at the two reference optima
(ESP and ROK, T_g = 4 d, variant_B_thetas.npz).

  1. fixed-step RK4 (48 steps/week) against LSODA at rtol 1e-13: relative
     error and measured order of convergence (12 -> 24 -> 48 steps/week);
  2. stability margin: largest Jacobian eigenvalue over the union of all the
     boxes ever searched (Reff <= 5, eps and gam up to 21/week) and along the
     two optimal trajectories, against the RK4 limit |h lambda| = 2.785;
  3. the final-size relation 1 - c = exp(-Reff c) against the integrated c(inf),
     and how far c(T) at the end of the window is from c(inf);
  4. the 7-parameter reduced model against the 8-parameter one;
  5. cost per evaluation, single and batched.
"""
import time
from dataclasses import replace

import numpy as np

import model as M
import noise as N

TH = np.load('../../figures/variant_B_thetas.npz')
POP = {'ESP': 46_528_966.0, 'ROK': 51_269_554.0}


def jac_eig_max(R, e, g, u, w):
    J = np.array([[-R * g * w, 0.0, -R * g * u],
                  [R * g * w, -e, R * g * u],
                  [0.0, e, -g]])
    lam = np.linalg.eigvals(J)
    return np.abs(lam).max(), np.abs(lam.real).max()


if __name__ == '__main__':
    h = 1.0 / 48
    print("S1 -- numerical verifications at the reference optima (T_g = 4 d)\n")
    for region in ('ESP', 'ROK'):
        cfg, th = N.CFG[region], TH[region]
        print(f"[{region}] theta = Reff {th[0]:.4f}, eps = gam = {th[1]:.2f}/week, ell {th[3]:.2e}, iota {th[4]:.2e}, a {th[5]:.4f}, Pi {th[6]:.1f}")
        # 1. step size
        t0 = time.perf_counter()
        rows = M.verify_step_size(th, cfg)
        print(f"  1. RK4 vs LSODA (rtol 1e-13, atol 1e-16), {time.perf_counter()-t0:.0f} s:")
        for spw, rel, fac in rows:
            print(f"       {spw:3d} steps/week: max rel. error {rel:.2e}" + (f"   ratio to previous {fac:.1f}  (order {np.log2(fac):.2f})" if np.isfinite(fac) else ""))
        # 3. final size
        cfg_long = replace(cfg, n_weeks=400, score_weeks=None)
        y0, coef, _, _ = M._unpack(th[None, :], cfg_long)
        traj = M._integrate_rk4(y0, coef, cfg_long)
        c_inf, c_T = traj[3][0, -1], traj[3][0, cfg.n_weeks]
        R = th[0]
        print(f"  3. final size: c(T={cfg.n_weeks} w) = {100*c_T:.3f} %, c(inf) = {100*c_inf:.3f} %;  "
              f"1 - c(inf) - exp(-Reff c(inf)) = {1 - c_inf - np.exp(-R*c_inf):.2e}")
        # along the optimal trajectory
        u, w = traj[0][0, :cfg.n_weeks + 1], traj[2][0, :cfg.n_weeks + 1]
        lam_traj = max(jac_eig_max(R, th[1], th[2], uu, ww)[0] for uu, ww in zip(u, w))
        print(f"  2a. |lambda|max along the optimal trajectory {lam_traj:.2f}/week  ->  |h lambda| = {h*lam_traj:.3f}")
        # 4. reduced vs full
        s0 = 0.3; S0 = s0 * POP[region]
        th_full = np.array([R * th[2] / s0, th[1], th[2], S0, th[3] * S0, th[4] * S0, th[5], th[6] / S0])
        cfg_full = replace(cfg, parametrisation='full', population=POP[region])
        y_red = M.simulate(th, cfg)[0]; y_full = M.simulate(th_full, cfg_full)[0]
        print(f"  4. reduced (7) vs full (8, s0 = {s0}, N = {POP[region]:,.0f}): max |diff| / max y = {np.abs(y_red - y_full).max()/np.abs(y_red).max():.2e}")
        # 5. cost
        batch = np.repeat(th[None, :], 2000, axis=0); batch[:, 0] *= np.linspace(0.9, 1.1, 2000)
        M.simulate(batch[:10], cfg)
        t0 = time.perf_counter(); M.simulate(th, cfg); t_one = time.perf_counter() - t0
        t0 = time.perf_counter(); M.simulate(batch, cfg); t_batch = (time.perf_counter() - t0) / 2000
        print(f"  5. cost: one evaluation {1e3*t_one:.1f} ms; batched (2000) {1e6*t_batch:.0f} us each\n")

    # 2b. stability over the union of boxes
    worst = (0, None)
    for R in (0.5, 5.0):
        for e in (1.75, 3.5, 7.0, 14.0, 21.0):
            for g in (2.33, 3.5, 7.0, 14.0, 21.0):
                for (u, w) in ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.5), (0.5, 0.5)):
                    m, _ = jac_eig_max(R, e, g, u, w)
                    if m > worst[0]:
                        worst = (m, (R, e, g, u, w))
    print(f"2b. |lambda|max over the union of boxes (Reff <= 5, eps, gam <= 21/week, u, w <= 1): {worst[0]:.2f}/week at (Reff, eps, gam, u, w) = {worst[1]}")
    print(f"    h = 1/48 week  ->  |h lambda| = {h*worst[0]:.3f}  vs RK4 limit 2.785 on the real axis (margin x{2.785/(h*worst[0]):.1f})")
    # the production band only
    worst2 = max(jac_eig_max(R, 14/tg, 14/tg, u, w)[0] for R in (0.5, 5.0) for tg in (2.0, 4.5) for (u, w) in ((1, 0), (1, 1), (0, 1)))
    print(f"    over the production band alone (T_g 2.0-4.5 d, Reff <= 5): {worst2:.2f}/week  ->  |h lambda| = {h*worst2:.3f}")
