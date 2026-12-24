"""Posterior sampling for Spain and Korea on the reduced parametrisation.

Sampler: affine-invariant ensemble ("stretch move", Goodman & Weare 2010),
vectorised over walkers with the batched model -- the whole half-ensemble is
one simulate() call.

Likelihood: the weighted Gaussian of noise.py with sigma_k inflated by
sqrt(phi) (phi from the variant-B fits: the declared way of admitting that the
model misfit exceeds sampling noise; without it the posterior would be
overconfident by ~sqrt(2.6)).

Priors, all declared: flat on Reff in [0.5, 5]; flat on log ell, log iota, log
Pi within their boxes; flat on a in [0, 20] (ESP/CVA) or [0, 5] (ROK).
Variant A: T_g = 4 d fixed (eps = gam = 3.5), 5 free parameters.
Variant B: T_g ~ U[2.0, 4.5] d (household-study band, widened 20-X-2026 to cover Vink 2014: 2.2 d for A(H3N2)), latency share 1/2,
6 free parameters -- the Reff marginal integrates the generation-time
uncertainty instead of tabulating scenarios.
"""
import time
from multiprocessing import Pool

import numpy as np

import model as M
import noise as N

PHI = {'ESP': 2.73, 'ROK': 1.98}   # chi2_min/(n-5): regen_artifacts.log, redo_korea.log (wide seed box)
WALKERS, STEPS, BURN, A_STRETCH = 128, 3000, 1000, 2.0


def boxes(region, variant):
    a_hi = 5.0 if region == 'ROK' else 20.0
    b = [('Reff0', 0.5, 5.0, 'lin')]
    if variant == 'B':
        b.append(('Tg', 2.0, 4.5, 'lin'))
    # Wide seed box: the seed is an effective nuisance encoding the seeding
    # time (seed_profile.log); a tighter bound conditions Reff (dchi2 = 25 for
    # Korea at 1e-9). 1e-12 verified not to bind the optimum region.
    b += [('ell', 1e-12, 1e-3, 'log'), ('iota', 1e-12, 1e-3, 'log'),
          ('a', 0.0, a_hi, 'lin'), ('Pi', 1e2 if region != 'ROK' else 1e1, 1e5, 'log')]
    return b


def to_theta(z, box, variant):
    """Normalised coordinates -> 7-parameter model vector."""
    cols = {}
    for k, (name, lo, hi, kind) in enumerate(box):
        cols[name] = lo * (hi / lo) ** z[:, k] if kind == 'log' else lo + (hi - lo) * z[:, k]
    tg = cols['Tg'] if variant == 'B' else np.full(z.shape[0], 4.0)
    eg = 14.0 / tg                       # latency = infectious = Tg/2  ->  eps = gam = 14/Tg
    return np.stack([cols['Reff0'], eg, eg, cols['ell'], cols['iota'], cols['a'], cols['Pi']], axis=1)


def make_logpost(region, variant):
    cfg, y = N.CFG[region], N.DATA[region]
    sig = N.SIG[region] * np.sqrt(PHI[region])
    box = boxes(region, variant)

    def logpost(z):
        ok = np.all((z >= 0) & (z <= 1), axis=1)
        out = np.full(z.shape[0], -np.inf)
        if ok.any():
            th = to_theta(z[ok], box, variant)
            m = M.simulate(th, cfg)
            chi2 = np.sum(((m - y[None, :]) / sig[None, :]) ** 2, axis=1)
            out[ok] = np.where(np.isfinite(chi2), -0.5 * chi2, -np.inf)
        return out
    return logpost, box


def run_chain(args):
    region, variant, seed = args
    rng = np.random.default_rng(seed)
    logpost, box = make_logpost(region, variant)
    d = len(box)

    th0 = np.load('../../figures/variant_B_thetas.npz')[region]  # (Reff,eps,gam,ell,iota,a,Pi)
    z0 = []
    for name, lo, hi, kind in box:
        v = {'Reff0': th0[0], 'Tg': 4.0, 'ell': th0[3], 'iota': th0[4], 'a': max(th0[5], 1e-3), 'Pi': th0[6]}[name]
        z0.append(np.log(v / lo) / np.log(hi / lo) if kind == 'log' else (v - lo) / (hi - lo))
    z = np.clip(np.array(z0)[None, :] + 0.02 * rng.standard_normal((WALKERS, d)), 1e-3, 1 - 1e-3)
    lp = logpost(z)
    # validate the start: re-jitter any walker that begins far below the best,
    # so no chain starts (or gets trapped) in a hopeless region
    for _ in range(50):
        bad = ~np.isfinite(lp) | (lp < lp.max() - 30.0)
        if not bad.any():
            break
        z[bad] = np.clip(np.array(z0)[None, :] + 0.01 * rng.standard_normal((int(bad.sum()), d)),
                         1e-3, 1 - 1e-3)
        lp[bad] = logpost(z[bad])

    acc_walker = np.zeros(WALKERS, dtype=int)
    n_acc = 0
    keep = []
    half = WALKERS // 2
    for step in range(STEPS):
        for (s0, s1) in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):
            zi, zc = z[s0], z[s1]
            u = rng.random(half)
            zz = ((A_STRETCH - 1.0) * u + 1.0) ** 2 / A_STRETCH
            partners = zc[rng.integers(0, half, half)]
            prop = partners + zz[:, None] * (zi - partners)
            lp_prop = logpost(prop)
            log_ratio = (d - 1) * np.log(zz) + lp_prop - lp[s0]
            acc = np.log(rng.random(half)) < log_ratio
            zi = z[s0]; zi[acc] = prop[acc]
            lpi = lp[s0]; lpi[acc] = lp_prop[acc]
            base = 0 if s0 == slice(0, half) else half
            acc_walker[base:base + half] += acc
            n_acc += int(acc.sum())
        if step >= BURN and step % 5 == 0:
            keep.append(z.copy())
    # exclude walkers that effectively never moved after burn-in: their samples
    # are one frozen point, not draws from the posterior
    alive = acc_walker > 0.01 * STEPS
    zs = np.concatenate([k[alive] for k in keep], axis=0)
    ths = to_theta(zs, box, variant)
    acc_rate = n_acc / (STEPS * WALKERS)
    n_dead = int((~alive).sum())
    # split-Rhat on Reff across 4 walker groups
    reff = to_theta(z, box, variant)[:, 0]
    g = reff.reshape(4, -1); B_ = g.mean(1).var(ddof=1) * g.shape[1]; W_ = g.var(1, ddof=1).mean()
    rhat = np.sqrt((W_ * (g.shape[1] - 1) / g.shape[1] + B_ / g.shape[1]) / W_)
    return region, variant, ths, acc_rate, float(rhat), n_dead


if __name__ == '__main__':
    t0 = time.perf_counter()
    jobs = [(r, v, 42 + i) for i, (r, v) in enumerate([(r, v) for r in ('ESP', 'ROK') for v in ('A', 'B')])]
    with Pool(4) as pool:
        out = pool.map(run_chain, jobs)
    print(f"4 cadenas ({WALKERS} walkers x {STEPS} pasos) en {time.perf_counter()-t0:.0f} s\n")
    res = {}
    for region, variant, ths, acc, rhat, n_dead in out:
        res[(region, variant)] = ths
        q = lambda x, p: np.percentile(x, p)
        reff, tgv = ths[:, 0], 14.0 / ths[:, 1]
        print(f"{region} variante {variant}: aceptacion {acc:.2f}, R-hat(Reff) {rhat:.3f}, "
              f"{len(ths):,} muestras, caminantes excluidos {n_dead}")
        print(f"   Reff(0): mediana {np.median(reff):.4f}  IC95 [{q(reff,2.5):.4f}, {q(reff,97.5):.4f}]")
        if variant == 'B':
            print(f"   T_g posterior: mediana {np.median(tgv):.2f} d  IC95 [{q(tgv,2.5):.2f}, {q(tgv,97.5):.2f}] (prior U[2.0, 4.5])")
        print(f"   a: mediana {np.median(ths[:,5]):.3f}  IC95 [{q(ths[:,5],2.5):.3f}, {q(ths[:,5],97.5):.3f}]")
    for v in ('A', 'B'):
        rE, rK = res[('ESP', v)][:, 0], res[('ROK', v)][:, 0]
        m = min(len(rE), len(rK)); ratio = rK[:m] / rE[:m]
        print(f"\ncociente Reff ROK/ESP, variante {v}: mediana {np.median(ratio):.3f}  "
              f"IC95 [{np.percentile(ratio,2.5):.3f}, {np.percentile(ratio,97.5):.3f}]")
    np.savez('mcmc_samples.npz', **{f"{r}_{v}": res[(r, v)] for r, v in res})
