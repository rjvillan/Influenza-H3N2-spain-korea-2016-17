"""Calculation 3, part 3: interval of the Korea/Spain ratio of model-free growth rates,
coherent with the per-country intervals (JC, 23-XII-2026).
Per-country fits: unweighted least squares on log y over the exponential stretch (part B of
rise_loglinear2.py), interval from Student's t with n-2 df. The earlier ratio interval used
1.96 x delta-method SE (normal), and paired the insurance stretch with the Spanish 2-50 % stretch
(6 weeks) instead of the 5-50 % one (5 weeks) that the text describes. Here: Spain 5-50 % (0.434),
insurance 2-50 % (1.283) and 5-70 % (1.026). Three methods:
 (1) delta method on log scale, t quantile with Welch-Satterthwaite effective df;
 (2) Monte Carlo: each rate drawn as r_hat + se * t_df, ratio quantiles 2.5/97.5 %;
 (3) JC: half-widths of the published log-scale intervals combined in quadrature."""
import numpy as np
from scipy import stats
from rise_loglinear2 import series, stretch, ols_log

S = series()
def fit_stretch(key, lo, hi):
    d = S[key]; y = d['y']; a, b = stretch(y, lo, hi); idx = np.arange(a, b + 1)
    r, se, l, u = ols_log(idx.astype(float), y[idx]); n = len(idx)
    return dict(r=r, se=se, lo=l, hi=u, n=n, df=n - 2, wk=f"ISO {d['wk'][a]}/{d['yr'][a]}-{d['wk'][b]}/{d['yr'][b]}")

E = fit_stretch('ESP', 0.05, 0.50); K50 = fit_stretch('NHIS', 0.02, 0.50); K70 = fit_stretch('NHIS', 0.05, 0.70)
rng = np.random.default_rng(1)
L = ["Calculation 3, part 3: ratio intervals coherent with the per-country t intervals"]
for name, f in [('ESP 5-50 %', E), ('NHIS 2-50 %', K50), ('NHIS 5-70 %', K70)]:
    L.append(f"  {name}: {f['wk']}, n={f['n']}, df={f['df']}: r={f['r']:.3f} se={f['se']:.4f} t-interval [{f['lo']:.3f}; {f['hi']:.3f}]")
for name, K in [('2-50 %', K50), ('5-70 %', K70)]:
    ratio = K['r'] / E['r']
    vE, vK = (E['se'] / E['r']) ** 2, (K['se'] / K['r']) ** 2
    sl = np.sqrt(vE + vK)
    # (0) what was published: normal 1.96
    n0 = (ratio * np.exp(-1.96 * sl), ratio * np.exp(1.96 * sl))
    # (1) Satterthwaite
    dfe = (vE + vK) ** 2 / (vE ** 2 / E['df'] + vK ** 2 / K['df']); tq = stats.t.ppf(0.975, dfe)
    m1 = (ratio * np.exp(-tq * sl), ratio * np.exp(tq * sl))
    # (2) Monte Carlo
    N = 2_000_000
    rE = E['r'] + E['se'] * rng.standard_t(E['df'], N); rK = K['r'] + K['se'] * rng.standard_t(K['df'], N)
    q = np.quantile(rK / rE, [0.025, 0.5, 0.975]); neg = np.mean(rK <= 0) * 100
    # (3) JC quadrature of log half-widths
    hE = np.log(E['hi'] / E['lo']) / 2; hK = np.log(K['hi'] / K['lo']) / 2; h = np.sqrt(hE ** 2 + hK ** 2)
    m3 = (ratio * np.exp(-h), ratio * np.exp(h))
    L.append(f"\n  ratio NHIS({name})/ESP(5-50 %) = {K['r']:.3f}/{E['r']:.3f} = {ratio:.2f}   (SLIR 1.90)")
    L.append(f"    (0) published method, normal 1.96 on delta SE:        [{n0[0]:.2f}; {n0[1]:.2f}]   <- incoherent with t intervals")
    L.append(f"    (1) delta on log scale, t with Satterthwaite df={dfe:.1f}: [{m1[0]:.2f}; {m1[1]:.2f}]")
    L.append(f"    (2) Monte Carlo from each t (df {E['df']} and {K['df']}): median {q[1]:.2f}, [{q[0]:.2f}; {q[2]:.2f}]; draws with r_K <= 0: {neg:.2f} %")
    L.append(f"    (3) JC, log half-widths in quadrature:                 [{m3[0]:.2f}; {m3[1]:.2f}]")
txt = "\n".join(L); print(txt); open('rise_ratio_ci.log', 'w').write(txt + '\n')
