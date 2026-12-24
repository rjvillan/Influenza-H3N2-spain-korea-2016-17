"""Block bootstrap of the normalised residuals (JC's observation on Section 4.3, 15-XII-2026).

The widening of the intervals by phi assumes that what the model does not explain is
spread over the weeks independently. The residuals come in runs (lag-1 autocorrelation
0.59 Spain, 0.53 Korea; 7 runs against 17 expected, 11 against 24). Here the residuals
e_k = (model_k - y_k)/sigma_k of the reference fit are resampled in circular moving blocks
of consecutive weeks, synthetic series y* = yhat + sigma e* are built and the model is
refitted from the reference optimum. Block length 1 is the independent control (what the
phi-widening corresponds to); 4 weeks is the mean run length; 3 and 6 are sensitivities.
Same protocol as the parametric bootstrap of S4 (s4_robustness.py).
"""
import time
import numpy as np
from multiprocessing import Pool
import noise as N
from s4_robustness import problem, z_from_theta, TH

PROFILE = {'ESP': (1.418, 1.466), 'ROK': (1.815, 1.979)}    # Reff, threshold 3.84 phi, T_g = 4 d
PLAN = [(4, 500), (1, 200), (3, 200), (6, 200)]              # (block length, replicates)
REF = {}


def setup(region):
    p = problem(region, N.DATA[region])
    z = p.fit(z_from_theta(p, region, TH[region]))
    e = p.residual(z)
    yhat = N.DATA[region] + e * N.SIG[region]
    return p, z, e, yhat


def _boot(args):
    region, b, rep, z0, e, yhat = args
    n = len(e)
    rng = np.random.default_rng(40_000 + 1000 * b + rep)
    if b == 1:
        idx = rng.integers(0, n, n)
    else:
        starts = rng.integers(0, n, int(np.ceil(n / b)))
        idx = np.concatenate([(s + np.arange(b)) % n for s in starts])[:n]
    y_star = yhat + N.SIG[region] * e[idx]
    p = problem(region, y_star)
    z = p.fit(z0)
    r = p.report(z)
    return r[f'r_{region}'], r[f'Reff_{region}'], float(np.sum(p.residual(z) ** 2))


if __name__ == '__main__':
    print("Block bootstrap of the normalised residuals, reference fit (T_g = 4 d, split 1/2)\n", flush=True)
    for region in ('ESP', 'ROK'):
        p, z, e, yhat = setup(region)
        n = len(e); chi2 = float(np.sum(e ** 2))
        rho = np.corrcoef(e[:-1], e[1:])[0, 1]
        runs = 1 + int(np.sum(np.sign(e[1:]) != np.sign(e[:-1])))
        rep = p.report(z)
        print(f"{region}: n = {n}, chi2 = {chi2:.2f}, r = {rep[f'r_{region}']:.4f}, Reff = {rep[f'Reff_{region}']:.4f}, "
              f"lag-1 autocorrelation {rho:.3f}, runs {runs}", flush=True)
        lo, hi = PROFILE[region]
        print(f"   profile x phi: Reff [{lo:.3f}; {hi:.3f}], width {hi-lo:.4f}", flush=True)
        for b, nrep in PLAN:
            t0 = time.perf_counter()
            with Pool(48) as pool:
                out = pool.map(_boot, [(region, b, k, z, e, yhat) for k in range(nrep)])
            out = np.array(out); ok = np.isfinite(out).all(axis=1); out = out[ok]
            rs, Rs = out[:, 0], out[:, 1]
            q = lambda x, k: np.percentile(x, k)
            w = q(Rs, 97.5) - q(Rs, 2.5)
            print(f"   block {b:d} ({ok.sum()}/{nrep} usable, {time.perf_counter()-t0:.0f} s): "
                  f"Reff median {np.median(Rs):.4f} [{q(Rs,2.5):.4f}; {q(Rs,97.5):.4f}] sd {Rs.std(ddof=1):.4f} "
                  f"width {w:.4f} = {w/(hi-lo):.2f} x profile | "
                  f"r median {np.median(rs):.4f} [{q(rs,2.5):.4f}; {q(rs,97.5):.4f}] sd {rs.std(ddof=1):.4f}", flush=True)
            np.savez(f'block_bootstrap_{region}_b{b}.npz', r=rs, reff=Rs, chi2=out[:, 2])
        print(flush=True)
    print("done", flush=True)
