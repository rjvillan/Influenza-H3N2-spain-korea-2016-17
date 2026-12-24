"""JC's S7 (23-XII-2026): the ratio rho = Reff_ROK/Reff_ESP as a function of its random inputs,
recomputed from the samples of the cut calibrations (mcmc_cut_tg2_samples.npz), not from Gaussian
approximations. With split 1/2, r = (2/Tg)(sqrt(Reff) - 1), Tg in weeks.
Outputs: r statistics per T_g; centre drift across the band; direction (standard errors apart,
P(r_ROK > r_ESP)); ratio for several distributions of T_g by weighting the ten paired chains with the
probability mass of each tenth of the band; the Gaussian-density integral of JC's eq. (S7-dens) for the
uniform band, for comparison; the block-widened version (r deviations scaled by 1.42 ESP / 1.20 ROK)."""
import numpy as np
from scipy import stats
Z = np.load('mcmc_cut_tg2_samples.npz')
GRID = np.round(2.0 + 0.25 * (np.arange(10) + 0.5), 3)
EDGES = 2.0 + 0.25 * np.arange(11)
rng = np.random.default_rng(7)
q = lambda x: f"{np.median(x):.3f} [{np.percentile(x,2.5):.3f}; {np.percentile(x,97.5):.3f}]"

def r_of(reff, tg): return (2.0 / (tg / 7.0)) * (np.sqrt(reff) - 1.0)
R = {c: {tg: Z[f'theta_{c}_{tg}'][:, 0] for tg in GRID} for c in ('ESP', 'ROK')}
r = {c: {tg: r_of(R[c][tg], tg) for tg in GRID} for c in ('ESP', 'ROK')}
L = ["S7 check: ratio from its random inputs, cut samples (10 x 51,200 per country)\n"]
L.append("r per T_g (mean, sd):")
for tg in GRID:
    L.append(f"  {tg:.3f} d  ESP r {r['ESP'][tg].mean():.4f} sd {r['ESP'][tg].std():.4f}   ROK r {r['ROK'][tg].mean():.4f} sd {r['ROK'][tg].std():.4f}")
for c in ('ESP', 'ROK'):
    m = np.array([r[c][tg].mean() for tg in GRID]); L.append(f"  {c}: r centre across the band {m.min():.4f} to {m.max():.4f} ({100*(m.max()-m.min())/m.mean():.1f} % of the mean)")
# direction, at 4 d (variant A samples) and across the band
A = np.load('mcmc_samples.npz'); rE4 = r_of(A['ESP_A'][:, 0], 4.0); rK4 = r_of(A['ROK_A'][:, 0], 4.0)
d = rK4.mean() - rE4.mean(); se = np.sqrt(rE4.var() + rK4.var()); seb = np.sqrt((1.42 * rE4.std()) ** 2 + (1.20 * rK4.std()) ** 2)
L.append(f"\nDirection at 4 d: r ESP {rE4.mean():.4f} sd {rE4.std():.4f}; ROK {rK4.mean():.4f} sd {rK4.std():.4f}; difference {d:.4f} = {d/se:.1f} combined sd; "
         f"{d/seb:.1f} after block widening (x1.42, x1.20); P(r_ROK > r_ESP) = {np.mean(rng.permutation(rK4) > rng.permutation(rE4)):.6f}")
for tg in (GRID[0], GRID[-1]):
    dd = r['ROK'][tg].mean() - r['ESP'][tg].mean(); ss = np.sqrt(r['ESP'][tg].var() + r['ROK'][tg].var())
    L.append(f"  at {tg:.3f} d: difference {dd:.4f} = {dd/ss:.1f} combined sd")
# paired ratios per T_g
ratio = {tg: rng.permutation(R['ROK'][tg]) / rng.permutation(R['ESP'][tg]) for tg in GRID}
L.append("\nRatio at each T_g (paired samples): " + "; ".join(f"{tg:.3f}: {q(ratio[tg])}" for tg in GRID))
def pooled(weights, scale=None):
    w = np.asarray(weights, float); w = w / w.sum(); parts = []
    for tg, wi in zip(GRID, w):
        n = int(round(wi * 512000))
        if n == 0: continue
        if scale is None:
            x = rng.choice(ratio[tg], n)
        else:
            e = r['ESP'][tg]; k = r['ROK'][tg]
            e2 = e.mean() + scale[0] * (e - e.mean()); k2 = k.mean() + scale[1] * (k - k.mean())
            Re = (1 + e2 * (tg / 7) / 2) ** 2; Rk = (1 + k2 * (tg / 7) / 2) ** 2
            x = rng.choice(rng.permutation(Rk) / rng.permutation(Re), n)
        parts.append(x)
    return np.concatenate(parts)
def mass(dist):  # probability of each tenth of the band under dist (cdf callable), renormalised to the band
    F = dist.cdf(EDGES); m = np.diff(F); return m / m.sum()
dists = {
 'Uniform on the band 2.0-4.5 (reference)': np.ones(10),
 'Triangular on the band, mode 3.25': mass(stats.triang(c=0.5, loc=2.0, scale=2.5)),
 'Uniform on the lower half 2.0-3.25': np.r_[np.ones(5), np.zeros(5)],
 'Uniform on the upper half 3.25-4.5': np.r_[np.zeros(5), np.ones(5)],
 'Cowling: normal 3.6 (2.9-4.3), truncated to band': mass(stats.norm(3.6, (4.3 - 2.9) / 2 / 1.96)),
 'Vink: normal 2.2 (2.1-2.4), truncated to band': mass(stats.norm(2.2, (2.4 - 2.1) / 2 / 1.96)),
}
L.append("\nRatio for distributions of T_g (weights on the ten tenths of the band):")
for name, w in dists.items():
    L.append(f"  {name}: {q(pooled(w))}   weights {np.round(np.asarray(w)/np.sum(w),3).tolist()}")
L.append(f"  Uniform, r widened by blocks (x1.42 ESP, x1.20 ROK): {q(pooled(np.ones(10), scale=(1.42, 1.20)))}")
L.append(f"  Uniform, r widened by blocks (x1.51 ESP, x1.20 ROK; largest factors): {q(pooled(np.ones(10), scale=(1.51, 1.20)))}")
# closed-form proxy for the ends (r samples of the nearest tenth evaluated at the end T_g), to be replaced by mcmc_cut_ends
for tg_end, tg_near in ((2.0, GRID[0]), (4.5, GRID[-1])):
    e = r['ESP'][tg_near]; k = r['ROK'][tg_near]
    x = rng.permutation((1 + k * (tg_end / 7) / 2) ** 2) / rng.permutation((1 + e * (tg_end / 7) / 2) ** 2)
    L.append(f"  Fixed at {tg_end} d, proxy (r samples of {tg_near:.3f} d through the closed form): {q(x)}")
# JC's Gaussian density integral for the uniform band, by Monte Carlo over t with interpolated mean/sd
mu = {c: np.array([r[c][tg].mean() for tg in GRID]) for c in r}; sd = {c: np.array([r[c][tg].std() for tg in GRID]) for c in r}
t = rng.uniform(2.0, 4.5, 2_000_000)
rE = rng.normal(np.interp(t, GRID, mu['ESP']), np.interp(t, GRID, sd['ESP'])); rK = rng.normal(np.interp(t, GRID, mu['ROK']), np.interp(t, GRID, sd['ROK']))
rho = ((1 + rK * (t / 7) / 2) / (1 + rE * (t / 7) / 2)) ** 2
L.append(f"\nJC eq. (S7-dens), Gaussian r interpolated in t, uniform band: {q(rho)}   (pooled calibrations: {q(np.concatenate([ratio[tg] for tg in GRID]))})")
for tg in GRID:
    rr = ((1 + rng.normal(mu['ROK'][GRID==tg][0], sd['ROK'][GRID==tg][0], 200000) * (tg/7)/2) / (1 + rng.normal(mu['ESP'][GRID==tg][0], sd['ESP'][GRID==tg][0], 200000) * (tg/7)/2)) ** 2
    L.append(f"  at {tg:.3f}: Gaussian {np.median(rr):.4f} vs samples {np.median(ratio[tg]):.4f} (diff {abs(np.median(rr)-np.median(ratio[tg])):.4f}); 97.5 % {np.percentile(rr,97.5):.4f} vs {np.percentile(ratio[tg],97.5):.4f}")
# normality of r at one T_g
for c in ('ESP', 'ROK'):
    x = r[c][GRID[5]]; L.append(f"  skewness of r {c} at {GRID[5]} d: {stats.skew(x):.3f}; of Reff: {stats.skew(R[c][GRID[5]]):.3f}")
txt = "\n".join(L); print(txt); open('s7_ratio_inputs.log', 'w').write(txt + '\n')
