"""Posterior bands and in-sample coverage from the cut posterior (mcmc_cut_tg2.py).

Same computation as uq_bands.bands(), but the posterior samples are the ten
fixed-T_g calibrations pooled in equal number instead of variant B (T_g free
within the band and reweighted by the data). Writes posterior_bands_cut.npz;
posterior_bands.npz (used by figures.py for Figure 2) is left untouched until
the authors adopt the cut. The leave-out check of uq_bands.py does not use the
posterior and is unchanged.
"""
import numpy as np
import model as M
import noise as N
from uq_bands import PHI

GRID = np.round(2.0 + 0.25 * (np.arange(10) + 0.5), 3)
rng = np.random.default_rng(7)
S = np.load('mcmc_cut_tg2_samples.npz')
out = {}
for r in ('ESP', 'ROK'):
    ths = np.concatenate([S[f'theta_{r}_{tg}'] for tg in GRID])
    sel = ths[rng.integers(0, len(ths), 3000)]
    m = M.simulate(sel, N.CFG[r])
    sig = N.SIG[r] * np.sqrt(PHI[r])
    pred = m + sig[None, :] * rng.standard_normal(m.shape)
    bp = np.percentile(m, [2.5, 50, 97.5], axis=0); bq = np.percentile(pred, [2.5, 97.5], axis=0)
    y = N.DATA[r]; inside = (y >= bq[0]) & (y <= bq[1])
    old = np.load('posterior_bands.npz')[f'{r}_pred']
    print(f"{r}: cut posterior ({len(ths):,} samples, {len(sel)} drawn): in-sample coverage of the 95 % predictive band "
          f"{inside.sum()}/{len(y)} = {100*inside.mean():.0f} %  (variant B: 94 %); "
          f"mean predictive band width cut/variant B = {np.mean(bq[1]-bq[0])/np.mean(old[1]-old[0]):.3f}")
    out[f'{r}_param'] = bp; out[f'{r}_pred'] = bq
np.savez('posterior_bands_cut.npz', **out)
print("saved posterior_bands_cut.npz")
