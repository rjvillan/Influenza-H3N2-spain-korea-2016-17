"""Model-free growth rate on the rise (JC's calculation 3, 17-XII-2026).

The growth rate r of the article comes from the SLIR fitted to the whole curve.
Here it is measured directly on the rise, without the model, as a check.
  Series: (a) Spain, ILI x influenza-A positivity (the fitted series);
          (b) Korea sentinel, the same; (c) Korea national insurance, raw
          weekly episode counts.
  Window, fixed before computing: from the first week in which the series
  reaches 5 % of its peak up to the week before the peak, both included.
  Sensitivities: start at 2 % and at 10 % of the peak; end at the peak week.
  Fit (a), (b): weighted linear regression log y = alpha + r t, weights
  y^2/sigma^2 (sigma of equation (2) of the article), t in weeks; 95 % interval
  with Student's t on n-2 degrees of freedom, standard error multiplied by the
  square root of the weighted residual variance when that exceeds 1.
  Fit (c): quasi-Poisson GLM with log link, log E[count] = alpha + r t
  (population constant over the window), dispersion = Pearson chi2/(n-2),
  95 % interval with Student's t on n-2 degrees of freedom.
  Ratio Korea/Spain of r: delta method on the log scale, normal 1.96.
"""
import numpy as np
from scipy import stats
import model as M
import noise as N
from claims_korea import load_claims

SLIR = {'ESP': 0.700, 'ROK': 1.312, 'NHIS': 1.33}


def wls_loglinear(t, y, sig):
    w = y ** 2 / sig ** 2
    X = np.column_stack([np.ones_like(t), t]); ly = np.log(y)
    XtW = X.T * w
    beta = np.linalg.solve(XtW @ X, XtW @ ly)
    e = ly - X @ beta; n = len(y)
    s2 = float(np.sum(w * e ** 2) / (n - 2))
    cov = np.linalg.inv(XtW @ X) * max(s2, 1.0)
    se = float(np.sqrt(cov[1, 1])); tq = stats.t.ppf(0.975, n - 2)
    return beta[1], se, beta[1] - tq * se, beta[1] + tq * se, s2


def quasi_poisson(t, y):
    X = np.column_stack([np.ones_like(t), t]); beta = np.array([np.log(y.mean()), 0.0])
    for _ in range(100):
        eta = X @ beta; mu = np.exp(eta)
        z = eta + (y - mu) / mu; W = mu
        new = np.linalg.solve((X.T * W) @ X, (X.T * W) @ z)
        if np.max(np.abs(new - beta)) < 1e-12: beta = new; break
        beta = new
    mu = np.exp(X @ beta); n = len(y)
    disp = float(np.sum((y - mu) ** 2 / mu) / (n - 2))
    cov = np.linalg.inv((X.T * mu) @ X) * disp
    se = float(np.sqrt(cov[1, 1])); tq = stats.t.ppf(0.975, n - 2)
    return beta[1], se, beta[1] - tq * se, beta[1] + tq * se, disp


def window(y, frac, end_at_peak):
    p = int(np.argmax(y)); start = int(np.argmax(y >= frac * y[p]))
    end = p if end_at_peak else p - 1
    return start, end


def series():
    wk, yr, _ = M.load_esp(); out = {'ESP': (N.DATA['ESP'], N.SIG['ESP'], wk, yr)}
    wk, yr, _ = M.load_rok(); out['ROK'] = (N.DATA['ROK'], N.SIG['ROK'], wk, yr)
    yr, wk, n, rate = load_claims(); out['NHIS'] = (n, None, wk, yr)
    return out


if __name__ == '__main__':
    S = series(); L = []
    variants = [(0.05, False, 'main: start at 5 % of peak, end the week before the peak'),
                (0.02, False, 'start at 2 %'), (0.10, False, 'start at 10 %'), (0.05, True, 'start at 5 %, end at the peak week')]
    for frac, at_peak, name in variants:
        L.append(f"\n=== Window {name}")
        res = {}
        for key in ('ESP', 'ROK', 'NHIS'):
            y, sig, wk, yr = S[key]
            a, b = window(y, frac, at_peak); idx = np.arange(a, b + 1); t = idx.astype(float)
            if len(idx) < 3:
                L.append(f"  {key}: only {len(idx)} points (ISO {wk[a]}/{yr[a]} to {wk[b]}/{yr[b]}); no fit"); continue
            if key == 'NHIS':
                r, se, lo, hi, s2 = quasi_poisson(t, y[idx]); extra = f"dispersion {s2:.1f}"
            else:
                r, se, lo, hi, s2 = wls_loglinear(t, y[idx], sig[idx]); extra = f"weighted residual variance {s2:.2f}"
            res[key] = (r, se)
            warn = "  (fewer than 4 points)" if len(idx) < 4 else ""
            L.append(f"  {key}: ISO {wk[a]}/{yr[a]} to {wk[b]}/{yr[b]}, n = {len(idx)}{warn}: r = {r:.3f} [{lo:.3f}; {hi:.3f}] per week, "
                     f"doubling {7*np.log(2)/r:.1f} d; SLIR r = {SLIR[key]:.2f}, difference {100*(r-SLIR[key])/SLIR[key]:+.0f} %; {extra}")
        if 'ESP' in res and 'ROK' in res:
            (rE, sE), (rK, sK) = res['ESP'], res['ROK']
            ratio = rK / rE; sl = np.sqrt((sK / rK) ** 2 + (sE / rE) ** 2)
            L.append(f"  ratio ROK/ESP of r (sentinel series, no model): {ratio:.2f} [{ratio*np.exp(-1.96*sl):.2f}; {ratio*np.exp(1.96*sl):.2f}]  (SLIR: {SLIR['ROK']/SLIR['ESP']:.2f})")
        if 'ESP' in res and 'NHIS' in res:
            (rE, sE), (rK, sK) = res['ESP'], res['NHIS']
            ratio = rK / rE; sl = np.sqrt((sK / rK) ** 2 + (sE / rE) ** 2)
            L.append(f"  ratio NHIS/ESP of r (no model): {ratio:.2f} [{ratio*np.exp(-1.96*sl):.2f}; {ratio*np.exp(1.96*sl):.2f}]")
    # the rise itself, for the record
    for key in ('ESP', 'ROK', 'NHIS'):
        y, sig, wk, yr = S[key]; p = int(np.argmax(y))
        L.append(f"\n{key} around the peak (ISO {wk[p]}/{yr[p]}, peak {y[p]:.4g}): " + ", ".join(f"{wk[k]}/{yr[k]%100:02d}:{100*y[k]/y[p]:.1f}%" for k in range(max(0, p - 8), min(len(y), p + 2))))
    txt = "Model-free growth rate on the rise (log-linear fits)\n" + "\n".join(L); print(txt)
    open('rise_loglinear.log', 'w').write(txt + '\n')
