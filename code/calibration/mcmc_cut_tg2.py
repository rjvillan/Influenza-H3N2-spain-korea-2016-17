"""Cut posterior for the generation time, second run (16-XII-2026).

Same design as mcmc_cut_tg.py (T_g fixed at ten equally spaced values across
the household band, 2.125 ... 4.375 d, five free parameters, samples pooled in
equal number; Plummer 2015), with two changes after the diagnosis in
mcmc_cut_diag.py:
  1. Each chain starts at the optimum calibrated at its own T_g (sweep of 6,000
     quasi-random points + trust-region refinement, best of three seeds), not at
     the T_g = 4 d optimum. At short T_g in Korea the latter is far from the
     optimum (Reff 1.89 vs 1.43) and part of the ensemble fell during burn-in
     into the no-epidemic plateau (Reff ~ 0.7, log-posterior 230 units below
     the maximum) or froze far away; those walkers carry negligible posterior
     weight (e^-230) but 2-5 % of the samples.
  2. Walkers are excluded if they accepted fewer than 1 % of the proposals (as
     before) or if their median log-posterior over the kept steps lies more than
     50 units below the maximum (delta chi2/phi > 100); the count is reported.
Everything else is that of mcmc.py (priors, PHI, stretch move, 128 walkers x
3000 steps, burn-in 1000, thinning 5).
"""
import os, time
os.environ.setdefault('OMP_NUM_THREADS', '3')
from multiprocessing import Pool
import numpy as np
import mcmc
import noise as N
from joint_feasibility import Problem
from spain_korea import BOX, carrat_box

GRID = np.round(2.0 + 0.25 * (np.arange(10) + 0.5), 3)
LP_DROP = 50.0


def box_fixed(region, tg):
    k = 14.0 / tg
    out = []
    for b in carrat_box(BOX[region]):
        if b[0] == 'eps':
            out.append(('eps', k, k, 'lin'))
        elif b[0] in ('ell', 'iota'):
            out.append((b[0], 1e-12, b[2], 'log'))
        else:
            out.append(b)
    return tuple(out)


def optimum(region, tg, seeds=(7001, 7002, 7003)):
    p = Problem([region], False, 14.0 / tg, {region: N.SIG[region]},
                cfg={region: N.CFG[region]}, data={region: N.DATA[region]}, box={region: box_fixed(region, tg)})
    best = None
    for s in seeds:
        z = p.fit(p.sweep(s)); c = float(np.sum(p.residual(z) ** 2))
        if best is None or c < best[0]:
            best = (c, p.thetas(z)[region][0])
    return best


def run(args):
    region, tg, seed = args
    t0 = time.perf_counter()
    chi2_opt, th0 = optimum(region, tg)
    rng = np.random.default_rng(seed)
    orig = mcmc.to_theta
    def to_theta_fixed(z, box, variant):
        th = orig(z, box, variant); eg = 14.0 / tg; th[:, 1] = eg; th[:, 2] = eg; return th
    mcmc.to_theta = to_theta_fixed
    logpost, box = mcmc.make_logpost(region, 'A'); d = len(box); W, S, B = mcmc.WALKERS, mcmc.STEPS, mcmc.BURN
    z0 = []
    for name, lo, hi, kind in box:
        v = {'Reff0': th0[0], 'ell': th0[3], 'iota': th0[4], 'a': max(th0[5], 1e-3), 'Pi': th0[6]}[name]
        v = min(max(v, lo), hi)
        z0.append(np.log(v / lo) / np.log(hi / lo) if kind == 'log' else (v - lo) / (hi - lo))
    z = np.clip(np.array(z0)[None, :] + 0.02 * rng.standard_normal((W, d)), 1e-3, 1 - 1e-3)
    lp = logpost(z)
    for _ in range(50):
        bad = ~np.isfinite(lp) | (lp < lp.max() - 30.0)
        if not bad.any(): break
        z[bad] = np.clip(np.array(z0)[None, :] + 0.01 * rng.standard_normal((int(bad.sum()), d)), 1e-3, 1 - 1e-3)
        lp[bad] = logpost(z[bad])
    lp_start_max = float(lp.max())
    acc_w = np.zeros(W, dtype=int); half = W // 2; Z = []; LP = []; n_acc = 0
    for step in range(S):
        for (s0, s1) in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):
            zi, zc = z[s0], z[s1]; u = rng.random(half)
            zz = ((mcmc.A_STRETCH - 1.0) * u + 1.0) ** 2 / mcmc.A_STRETCH
            partners = zc[rng.integers(0, half, half)]
            prop = partners + zz[:, None] * (zi - partners)
            lp_prop = logpost(prop)
            acc = np.log(rng.random(half)) < (d - 1) * np.log(zz) + lp_prop - lp[s0]
            zi = z[s0]; zi[acc] = prop[acc]; lpi = lp[s0]; lpi[acc] = lp_prop[acc]
            base = 0 if s0 == slice(0, half) else half
            acc_w[base:base + half] += acc; n_acc += int(acc.sum())
        if step >= B and step % 5 == 0:
            Z.append(z.copy()); LP.append(lp.copy())
    Z = np.array(Z); LP = np.array(LP)                       # (kept, W, d), (kept, W)
    frozen = acc_w <= 0.01 * S
    far = np.median(LP, axis=0) < LP.max() - LP_DROP
    alive = ~(frozen | far)
    zs = Z[:, alive, :].reshape(-1, d)
    ths = mcmc.to_theta(zs, box, 'A')
    reff_last = mcmc.to_theta(Z[-1], box, 'A')[:, 0]
    g = reff_last.reshape(4, -1); B_ = g.mean(1).var(ddof=1) * g.shape[1]; W_ = g.var(1, ddof=1).mean()
    rhat = float(np.sqrt((W_ * (g.shape[1] - 1) / g.shape[1] + B_ / g.shape[1]) / W_))
    return dict(region=region, tg=tg, seed=seed, chi2_opt=chi2_opt, th0=th0, reff=ths[:, 0], theta=ths,
                lp=LP[:, alive].ravel(), acc=n_acc / (S * W), rhat=rhat, n_frozen=int(frozen.sum()),
                n_far=int(far.sum()), lp_max=float(LP.max()), lp_start_max=lp_start_max,
                lp_opt=-0.5 * chi2_opt / mcmc.PHI[region], dt=time.perf_counter() - t0)


if __name__ == '__main__':
    t0 = time.perf_counter()
    jobs = [(r, float(tg), 600 + 10 * k + (0 if r == 'ESP' else 1)) for k, tg in enumerate(GRID) for r in ('ESP', 'ROK')]
    with Pool(len(jobs)) as pool:
        out = pool.map(run, jobs)
    q = lambda x, p: np.percentile(x, p)
    L = [f"Cut posterior, second run: T_g fixed at {GRID.tolist()} d, chains started at the optimum of each T_g; "
         f"{len(jobs)} runs of 128 walkers x 3000 steps in {time.perf_counter()-t0:.0f} s wall; "
         f"walkers excluded if acceptance <= 1 % or median log-posterior < max - {LP_DROP:.0f}\n"]
    res = {o['region']: {} for o in out}
    for o in sorted(out, key=lambda o: (o['region'], o['tg'])):
        res[o['region']][o['tg']] = o
        x = o['reff']
        L.append(f"{o['region']} T_g = {o['tg']:.3f} d: optimum chi2 {o['chi2_opt']:.2f} (Reff {o['th0'][0]:.4f}); "
                 f"Reff median {np.median(x):.4f} [{q(x,2.5):.4f}; {q(x,97.5):.4f}]  acceptance {o['acc']:.2f}  R-hat {o['rhat']:.3f}  "
                 f"samples {len(x):,}  excluded: frozen {o['n_frozen']}, far {o['n_far']}  "
                 f"log-post max {o['lp_max']:.1f} (optimum {o['lp_opt']:.1f}, start {o['lp_start_max']:.1f})  ({o['dt']:.0f} s)")
    save = {}
    for region in ('ESP', 'ROK'):
        m = min(len(res[region][tg]['reff']) for tg in GRID)
        pooled = np.concatenate([res[region][tg]['reff'][:m] for tg in GRID])
        save[f'reff_{region}'] = pooled; save[f'tg_{region}'] = np.repeat(GRID, m)
        for tg in GRID:
            save[f'theta_{region}_{tg}'] = res[region][tg]['theta']
        ref = '1.335 [1.214; 1.499]' if region == 'ESP' else '1.894 [1.513; 2.070]'
        L.append(f"\n{region} pooled ({len(GRID)} x {m:,} samples): Reff median {np.median(pooled):.4f} "
                 f"[{q(pooled,2.5):.4f}; {q(pooled,97.5):.4f}]  (variant B, data reweighting T_g: {ref})")
    rng = np.random.default_rng(2026); parts = []
    for tg in GRID:
        e, k = res['ESP'][tg]['reff'], res['ROK'][tg]['reff']; m = min(len(e), len(k))
        ratio = rng.permutation(k)[:m] / rng.permutation(e)[:m]; parts.append(ratio)
        L.append(f"ratio ROK/ESP at T_g = {tg:.3f}: median {np.median(ratio):.4f} [{q(ratio,2.5):.4f}; {q(ratio,97.5):.4f}]")
    m = min(len(x) for x in parts); ratio = np.concatenate([x[:m] for x in parts]); save['ratio'] = ratio
    L.append(f"\nratio ROK/ESP pooled over the band (shared T_g, cut): median {np.median(ratio):.4f} "
             f"[{q(ratio,2.5):.4f}; {q(ratio,97.5):.4f}]  min {ratio.min():.3f}  share <= 1: {np.mean(ratio <= 1):.1e}  "
             f"(joint variant B: 1.298 [1.185; 1.393]; fixed T_g = 4 d: 1.31 [1.25; 1.37])")
    L.append(f"as percentages: {100*(np.median(ratio)-1):.0f} % higher [{100*(q(ratio,2.5)-1):.0f}; {100*(q(ratio,97.5)-1):.0f}]")
    txt = '\n'.join(L); print(txt)
    open('mcmc_cut_tg2.log', 'w').write(txt + '\n')
    np.savez('mcmc_cut_tg2_samples.npz', **save)
