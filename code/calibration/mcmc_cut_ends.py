"""Cut posterior at the two ends of the household band, T_g = 2.0 and 4.5 d (23-XII-2026).
Same design as mcmc_cut_tg2.py (run() imported from it). Needed for JC's S7: with the ratio
increasing in T_g, the quantiles at the two ends bound those for any distribution of T_g within
the band. Saves theta samples per country and T_g to mcmc_cut_ends_samples.npz."""
import time
import numpy as np
from multiprocessing import Pool
from mcmc_cut_tg2 import run

ENDS = (2.0, 4.5)
if __name__ == '__main__':
    t0 = time.perf_counter()
    jobs = [(r, tg, 900 + 10 * k + (0 if r == 'ESP' else 1)) for k, tg in enumerate(ENDS) for r in ('ESP', 'ROK')]
    with Pool(len(jobs)) as pool:
        out = pool.map(run, jobs)
    q = lambda x, p: np.percentile(x, p)
    L = [f"Cut posterior at the ends of the band, T_g = {list(ENDS)} d; {len(jobs)} runs in {time.perf_counter()-t0:.0f} s wall"]
    save = {}
    for o in sorted(out, key=lambda o: (o['region'], o['tg'])):
        x = o['reff']
        L.append(f"{o['region']} T_g = {o['tg']:.1f} d: optimum chi2 {o['chi2_opt']:.2f} (Reff {o['th0'][0]:.4f}); Reff median {np.median(x):.4f} "
                 f"[{q(x,2.5):.4f}; {q(x,97.5):.4f}]  acceptance {o['acc']:.2f}  R-hat {o['rhat']:.3f}  samples {len(x):,}  "
                 f"excluded: frozen {o['n_frozen']}, far {o['n_far']}  log-post max {o['lp_max']:.1f} (optimum {o['lp_opt']:.1f})  ({o['dt']:.0f} s)")
        save[f"theta_{o['region']}_{o['tg']}"] = o['theta']
    rng = np.random.default_rng(2026)
    res = {(o['region'], o['tg']): o['reff'] for o in out}
    for tg in ENDS:
        e, k = res[('ESP', tg)], res[('ROK', tg)]; m = min(len(e), len(k))
        ratio = rng.permutation(k)[:m] / rng.permutation(e)[:m]
        L.append(f"ratio ROK/ESP at T_g = {tg:.1f}: median {np.median(ratio):.4f} [{q(ratio,2.5):.4f}; {q(ratio,97.5):.4f}]")
    np.savez('mcmc_cut_ends_samples.npz', **save)
    txt = "\n".join(L); print(txt); open('mcmc_cut_ends.log', 'w').write(txt + '\n')
