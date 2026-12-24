"""Diagnosis of the Korean chains at short T_g in mcmc_cut_tg.py (16-XII-2026).

At T_g = 2.125, 2.375 and 2.875 d the Korean chains had 3-5 dead walkers and
2.5-97.5 % intervals with a far tail (0.81 at 2.125; 2.17 at 2.375; 2.10 at
2.875), absent at the other seven values and in all Spanish chains. Here those
three values and 2.625 d (control) are rerun with two new seeds each, keeping
every walker's trajectory, acceptance count and log-posterior, to see whether
the tails are posterior mass or walkers trapped in a region of negligible
posterior weight (chi2 far above the minimum).
"""
import os, time
os.environ.setdefault('OMP_NUM_THREADS', '4')
from multiprocessing import Pool
import numpy as np
import mcmc

def run(args):
    tg, seed = args
    region = 'ROK'
    rng = np.random.default_rng(seed)
    orig = mcmc.to_theta
    def to_theta_fixed(z, box, variant):
        th = orig(z, box, variant); eg = 14.0 / tg; th[:, 1] = eg; th[:, 2] = eg; return th
    mcmc.to_theta = to_theta_fixed
    logpost, box = mcmc.make_logpost(region, 'A'); d = len(box); W, S, B = mcmc.WALKERS, mcmc.STEPS, mcmc.BURN
    th0 = np.load('../../figures/variant_B_thetas.npz')[region]
    z0 = []
    for name, lo, hi, kind in box:
        v = {'Reff0': th0[0], 'ell': th0[3], 'iota': th0[4], 'a': max(th0[5], 1e-3), 'Pi': th0[6]}[name]
        z0.append(np.log(v / lo) / np.log(hi / lo) if kind == 'log' else (v - lo) / (hi - lo))
    z = np.clip(np.array(z0)[None, :] + 0.02 * rng.standard_normal((W, d)), 1e-3, 1 - 1e-3)
    lp = logpost(z)
    for _ in range(50):
        bad = ~np.isfinite(lp) | (lp < lp.max() - 30.0)
        if not bad.any(): break
        z[bad] = np.clip(np.array(z0)[None, :] + 0.01 * rng.standard_normal((int(bad.sum()), d)), 1e-3, 1 - 1e-3)
        lp[bad] = logpost(z[bad])
    acc_w = np.zeros(W, dtype=int); half = W // 2; Z = []; LP = []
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
            acc_w[base:base + half] += acc
        if step >= B and step % 5 == 0:
            Z.append(mcmc.to_theta(z, box, 'A').copy()); LP.append(lp.copy())
    return tg, seed, np.array(Z), np.array(LP), acc_w   # Z: (kept, W, 7)

if __name__ == '__main__':
    t0 = time.perf_counter()
    jobs = [(tg, s) for tg in (2.125, 2.375, 2.625, 2.875) for s in (901, 902)]
    with Pool(len(jobs)) as pool:
        out = pool.map(run, jobs)
    print(f"{len(jobs)} runs in {time.perf_counter()-t0:.0f} s")
    save = {}
    for tg, seed, Z, LP, acc_w in out:
        save[f'Z_{tg}_{seed}'] = Z; save[f'LP_{tg}_{seed}'] = LP; save[f'acc_{tg}_{seed}'] = acc_w
        reff = Z[:, :, 0]; lpmax = LP.max()
        wmed = np.median(reff, axis=0); wsd = reff.std(axis=0); wlp = np.median(LP, axis=0)
        alive = acc_w > 0.01 * mcmc.STEPS
        print(f"\nROK T_g = {tg} seed {seed}: acceptance {acc_w.sum()/(mcmc.STEPS*mcmc.WALKERS):.2f}; walkers with acc < 1 %: {(~alive).sum()}, < 5 %: {(acc_w < 0.05*mcmc.STEPS).sum()}")
        pooled = reff[:, alive].ravel()
        print(f"   all alive walkers: Reff median {np.median(pooled):.4f} [{np.percentile(pooled,2.5):.4f}; {np.percentile(pooled,97.5):.4f}]")
        out_w = np.where((np.abs(wmed - np.median(wmed)) > 0.15) & alive)[0]
        print(f"   alive walkers with median Reff more than 0.15 from the ensemble median: {len(out_w)}")
        for w in out_w:
            print(f"      walker {w}: median Reff {wmed[w]:.3f}, sd over kept steps {wsd[w]:.4f}, acceptances {acc_w[w]} ({100*acc_w[w]/mcmc.STEPS:.1f} %), median log-post {wlp[w]:.1f} vs max {lpmax:.1f} -> delta chi2/phi = {2*(lpmax-wlp[w]):.1f}")
        good = alive.copy(); good[out_w] = False
        pooled = reff[:, good].ravel()
        print(f"   without them: Reff median {np.median(pooled):.4f} [{np.percentile(pooled,2.5):.4f}; {np.percentile(pooled,97.5):.4f}]")
    np.savez('mcmc_cut_diag.npz', **save)
