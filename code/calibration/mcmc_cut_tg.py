"""Cut posterior for the generation time (JC's observation on Section 4.3, 16-XII-2026).

Decision R2 takes T_g from the household studies (band 2.0-4.5 d) because the data
do not determine it, and Section 5.3 shows that the preference of each series
inside the band is calendar and surveillance, not biology. Variant B of mcmc.py
nevertheless let the data reweight T_g (Korea: 31 % of the posterior mass in
4.25-4.5 d, < 1 % in 2.0-2.25 d). Here the feedback is cut (Plummer 2015,
Stat Comput 25:37-43): the calibration is run with T_g fixed at each of ten
equally spaced values across the band (midpoints of tenths: 2.125, ..., 4.375 d),
five free parameters each, exactly as variant A, and the samples of the ten
values are pooled in equal number. At fixed T_g the two countries are independent,
so the ratio ROK/ESP at each value pairs the two chains at random, and the pooled
ratio is the cut posterior of the ratio under one shared generation time.
Everything else (priors, PHI, stretch move, 128 walkers x 3000 steps, burn-in
1000, thinning 5) is that of mcmc.py.
"""
import os, time
os.environ.setdefault('OMP_NUM_THREADS', '3')
from multiprocessing import Pool
import numpy as np
import mcmc

GRID = np.round(2.0 + 0.25 * (np.arange(10) + 0.5), 3)   # 2.125 ... 4.375
_orig_to_theta = mcmc.to_theta


def to_theta_fixed(z, box, variant):
    th = _orig_to_theta(z, box, variant)
    if variant == 'A':
        eg = 14.0 / mcmc._TG
        th[:, 1] = eg; th[:, 2] = eg
    return th


mcmc.to_theta = to_theta_fixed


def run_fixed(args):
    region, tg, seed = args
    mcmc._TG = tg
    t0 = time.perf_counter()
    region, variant, ths, acc, rhat, n_dead = mcmc.run_chain((region, 'A', seed))
    return region, tg, ths, acc, rhat, n_dead, time.perf_counter() - t0


if __name__ == '__main__':
    t0 = time.perf_counter()
    jobs = [(r, float(tg), 500 + 10 * k + (0 if r == 'ESP' else 1)) for k, tg in enumerate(GRID) for r in ('ESP', 'ROK')]
    with Pool(len(jobs)) as pool:
        out = pool.map(run_fixed, jobs)
    lines = [f"Cut posterior: T_g fixed at {len(GRID)} values {GRID.tolist()} d, pooled equally; "
             f"{len(jobs)} runs of 128 walkers x 3000 steps in {time.perf_counter()-t0:.0f} s wall\n"]
    q = lambda x, p: np.percentile(x, p)
    res = {}
    for region, tg, ths, acc, rhat, n_dead, dt in sorted(out, key=lambda o: (o[0], o[1])):
        res[(region, tg)] = ths
        reff = ths[:, 0]
        lines.append(f"{region} T_g = {tg:.3f} d: Reff median {np.median(reff):.4f} [{q(reff,2.5):.4f}; {q(reff,97.5):.4f}]  "
                     f"acceptance {acc:.2f}  R-hat {rhat:.3f}  samples {len(ths):,}  dead walkers {n_dead}  ({dt:.0f} s)")
    save = {}
    rng = np.random.default_rng(2026)
    pooled_ratio = []
    for region in ('ESP', 'ROK'):
        m = min(len(res[(region, tg)]) for tg in GRID)
        pooled = np.concatenate([res[(region, tg)][:m, 0] for tg in GRID])
        save[f'reff_{region}'] = pooled
        save[f'tg_{region}'] = np.repeat(GRID, m)
        lines.append(f"\n{region} pooled ({len(GRID)} x {m:,} samples): Reff median {np.median(pooled):.4f} "
                     f"[{q(pooled,2.5):.4f}; {q(pooled,97.5):.4f}]  (variant B, data reweighting T_g: "
                     f"{'1.335 [1.214; 1.499]' if region=='ESP' else '1.894 [1.513; 2.070]'})")
    for tg in GRID:
        e, k = res[('ESP', tg)][:, 0], res[('ROK', tg)][:, 0]
        m = min(len(e), len(k))
        ratio = rng.permutation(k)[:m] / rng.permutation(e)[:m]
        pooled_ratio.append(ratio)
        lines.append(f"ratio ROK/ESP at T_g = {tg:.3f}: median {np.median(ratio):.4f} [{q(ratio,2.5):.4f}; {q(ratio,97.5):.4f}]")
    m = min(len(x) for x in pooled_ratio)
    ratio = np.concatenate([x[:m] for x in pooled_ratio])
    save['ratio'] = ratio
    lines.append(f"\nratio ROK/ESP pooled over the band (shared T_g, cut): median {np.median(ratio):.4f} "
                 f"[{q(ratio,2.5):.4f}; {q(ratio,97.5):.4f}]  min {ratio.min():.3f}  share <= 1: {np.mean(ratio <= 1):.2e}  "
                 f"(joint variant B: 1.298 [1.185; 1.393]; fixed T_g = 4 d: 1.31 [1.25; 1.37])")
    lines.append(f"as percentages: {100*(np.median(ratio)-1):.0f} % higher [{100*(q(ratio,2.5)-1):.0f}; {100*(q(ratio,97.5)-1):.0f}]")
    txt = '\n'.join(lines); print(txt)
    open('mcmc_cut_tg.log', 'w').write(txt + '\n')
    np.savez('mcmc_cut_tg_samples.npz', **save)
