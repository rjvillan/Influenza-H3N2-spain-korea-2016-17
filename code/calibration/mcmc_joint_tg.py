"""Joint posterior for Spain and Korea with ONE shared generation time.

Why (30-XI-2026): the reference ratio Reff(ROK)/Reff(ESP) = 1.40 [1.10; 1.64]
of mcmc.py variant B pairs independent samples of the two countries, each with
its own T_g drawn from the band; since the Korean data pull T_g up and the
Spanish data pull it down (Section 5.3 of the draft: calendar absorbed by T_g),
that ratio compares Korea at a long T_g with Spain at a short one, which is not
"under one same generation time". Here T_g ~ U[2.0, 4.5] d is shared by both
countries; everything else is as in mcmc.py (priors, PHI, stretch move).

Parameters (11): Tg | Reff, ell, iota, a, Pi for ESP | the same five for ROK.
Log-posterior = -0.5 * (chi2_ESP / phi_ESP + chi2_ROK / phi_ROK).
"""
import time
from multiprocessing import Pool

import numpy as np

import model as M
import noise as N
from mcmc import PHI, WALKERS, STEPS, BURN, A_STRETCH

REGIONS = ('ESP', 'ROK')


def boxes():
    b = [('Tg', 2.0, 4.5, 'lin')]
    for r in REGIONS:
        a_hi = 5.0 if r == 'ROK' else 20.0
        b += [(f'Reff0_{r}', 0.5, 5.0, 'lin'), (f'ell_{r}', 1e-12, 1e-3, 'log'),
              (f'iota_{r}', 1e-12, 1e-3, 'log'), (f'a_{r}', 0.0, a_hi, 'lin'),
              (f'Pi_{r}', 1e2 if r != 'ROK' else 1e1, 1e5, 'log')]
    return b


BOX = boxes()
D = len(BOX)


def unpack(z):
    cols = {}
    for k, (name, lo, hi, kind) in enumerate(BOX):
        cols[name] = lo * (hi / lo) ** z[:, k] if kind == 'log' else lo + (hi - lo) * z[:, k]
    eg = 14.0 / cols['Tg']
    th = {}
    for r in REGIONS:
        th[r] = np.stack([cols[f'Reff0_{r}'], eg, eg, cols[f'ell_{r}'], cols[f'iota_{r}'],
                          cols[f'a_{r}'], cols[f'Pi_{r}']], axis=1)
    return cols['Tg'], th


SIG = {r: N.SIG[r] * np.sqrt(PHI[r]) for r in REGIONS}


def logpost(z):
    ok = np.all((z >= 0) & (z <= 1), axis=1)
    out = np.full(z.shape[0], -np.inf)
    if ok.any():
        _, th = unpack(z[ok])
        tot = np.zeros(int(ok.sum()))
        for r in REGIONS:
            m = M.simulate(th[r], N.CFG[r])
            tot += np.sum(((m - N.DATA[r][None, :]) / SIG[r][None, :]) ** 2, axis=1)
        out[ok] = np.where(np.isfinite(tot), -0.5 * tot, -np.inf)
    return out


def run_chain(seed):
    rng = np.random.default_rng(seed)
    thB = np.load('../../figures/variant_B_thetas.npz')
    start = {'Tg': 4.0}
    for r in REGIONS:
        t = thB[r]
        start.update({f'Reff0_{r}': t[0], f'ell_{r}': t[3], f'iota_{r}': t[4],
                      f'a_{r}': max(t[5], 1e-3), f'Pi_{r}': t[6]})
    z0 = []
    for name, lo, hi, kind in BOX:
        v = start[name]
        z0.append(np.log(v / lo) / np.log(hi / lo) if kind == 'log' else (v - lo) / (hi - lo))
    z0 = np.array(z0)
    z = np.clip(z0[None, :] + 0.02 * rng.standard_normal((WALKERS, D)), 1e-3, 1 - 1e-3)
    lp = logpost(z)
    for _ in range(50):
        bad = ~np.isfinite(lp) | (lp < lp.max() - 30.0)
        if not bad.any():
            break
        z[bad] = np.clip(z0[None, :] + 0.01 * rng.standard_normal((int(bad.sum()), D)), 1e-3, 1 - 1e-3)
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
            log_ratio = (D - 1) * np.log(zz) + lp_prop - lp[s0]
            acc = np.log(rng.random(half)) < log_ratio
            zi = z[s0]; zi[acc] = prop[acc]
            lpi = lp[s0]; lpi[acc] = lp_prop[acc]
            base = 0 if s0 == slice(0, half) else half
            acc_walker[base:base + half] += acc
            n_acc += int(acc.sum())
        if step >= BURN and step % 5 == 0:
            keep.append(z.copy())
    alive = acc_walker > 0.01 * STEPS
    zs = np.concatenate([k[alive] for k in keep], axis=0)
    tg, th = unpack(zs)
    acc_rate = n_acc / (STEPS * WALKERS)
    # split-Rhat on the ratio across 4 walker groups (final state)
    _, thf = unpack(z)
    ratio_f = thf['ROK'][:, 0] / thf['ESP'][:, 0]
    g = ratio_f.reshape(4, -1); B_ = g.mean(1).var(ddof=1) * g.shape[1]; W_ = g.var(1, ddof=1).mean()
    rhat = np.sqrt((W_ * (g.shape[1] - 1) / g.shape[1] + B_ / g.shape[1]) / W_)
    return seed, tg, th['ESP'], th['ROK'], acc_rate, float(rhat), int((~alive).sum())


if __name__ == '__main__':
    t0 = time.perf_counter()
    with Pool(4) as pool:
        out = pool.map(run_chain, [101, 102, 103, 104])
    print(f"4 cadenas conjuntas ({WALKERS} walkers x {STEPS} pasos, {D} parametros, T_g comun) "
          f"en {time.perf_counter()-t0:.0f} s\n", flush=True)
    q = lambda x, p: np.percentile(x, p)
    TG, RE, RK = [], [], []
    for seed, tg, thE, thK, acc, rhat, n_dead in out:
        ratio = thK[:, 0] / thE[:, 0]
        print(f"cadena {seed}: aceptacion {acc:.2f}, R-hat(cociente) {rhat:.3f}, {len(tg):,} muestras, "
              f"caminantes excluidos {n_dead}; cociente mediana {np.median(ratio):.3f} "
              f"IC95 [{q(ratio,2.5):.3f}, {q(ratio,97.5):.3f}]", flush=True)
        TG.append(tg); RE.append(thE[:, 0]); RK.append(thK[:, 0])
    tg, rE, rK = map(np.concatenate, (TG, RE, RK))
    ratio = rK / rE
    print(f"\nTODAS ({len(tg):,} muestras):")
    print(f"   T_g comun posterior: mediana {np.median(tg):.2f} d  IC95 [{q(tg,2.5):.2f}, {q(tg,97.5):.2f}] (prior U[2.0, 4.5])")
    print(f"   Reff ESP: mediana {np.median(rE):.3f}  IC95 [{q(rE,2.5):.3f}, {q(rE,97.5):.3f}]")
    print(f"   Reff ROK: mediana {np.median(rK):.3f}  IC95 [{q(rK,2.5):.3f}, {q(rK,97.5):.3f}]")
    print(f"   cociente Reff ROK/ESP (T_g comun): mediana {np.median(ratio):.3f}  "
          f"IC95 [{q(ratio,2.5):.3f}, {q(ratio,97.5):.3f}]  P(cociente <= 1) = {np.mean(ratio <= 1):.4f}")
    print(f"   (referencia mcmc4.log, T_g independiente por pais: 1.395 [1.103, 1.639])")
    np.savez('mcmc_joint_tg_samples.npz', tg=tg, reff_ESP=rE, reff_ROK=rK)
