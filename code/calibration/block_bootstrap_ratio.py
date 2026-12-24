"""Ratio Korea/Spain of R_eff at fixed T_g = 4 d from the block-bootstrap replicates.

With the generation time fixed the two calibrations are independent, so the
replicates of the two countries with the same block length are paired at random
(replicate i of Spain with replicate i of Korea). Reference for comparison: the
Bayesian calibration at T_g = 4 d gives 1.31 [1.25; 1.37] (Table 6 of the article).
Appends its output to block_bootstrap.log.
"""
import numpy as np
out = []
out.append('\nRatio ROK/ESP of Reff at fixed T_g (paired replicates, same block length); Bayesian at T_g = 4 d: 1.31 [1.25; 1.37], width 0.12')
for b in (4, 1, 3, 6):
    e = np.load(f'block_bootstrap_ESP_b{b}.npz')['reff']
    k = np.load(f'block_bootstrap_ROK_b{b}.npz')['reff']
    n = min(len(e), len(k)); ratio = k[:n] / e[:n]
    lo, med, hi = np.percentile(ratio, [2.5, 50, 97.5])
    out.append(f'   block {b} ({n} pairs): ratio median {med:.4f} [{lo:.4f}; {hi:.4f}] width {hi-lo:.4f} = {(hi-lo)/0.12:.2f} x Bayesian | sd {ratio.std(ddof=1):.4f} | min {ratio.min():.3f}')
txt = '\n'.join(out); print(txt)
with open('block_bootstrap.log', 'a') as f: f.write(txt + '\n')
