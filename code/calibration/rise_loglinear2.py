"""Calculation 3, second part: the same log-linear protocols applied to the fitted
SLIR curves, and an exponential-stretch variant (17-XII-2026).

Part 1 (rise_loglinear.py) showed that JC's protocol (5 % of peak to the week
before the peak, weights y^2/sigma^2) gives r = 0.37 in Spain against the SLIR
0.70. Two reasons are possible: the data rise more slowly than the model, or the
protocol measures something other than the initial growth rate (the window
includes the bend before the peak, where growth has already slowed, and the
weights favour exactly those weeks). To separate them, every protocol is applied
identically to the fitted model curve of each series; the difference between
the protocol on the data and the protocol on the model is the disagreement
between model and data, and the difference between the protocol on the model and
the SLIR r is what the protocol itself loses.
Exponential-stretch variant: unweighted least squares on log y over the weeks in
which the series lies between 5 % and 50 % of its peak (before the bend),
sensitivities 2-50 %, 10-50 %, 5-70 %.
"""
import numpy as np
from scipy import stats
import model as M
import noise as N
from claims_korea import load_claims, POP
from rise_loglinear import wls_loglinear, quasi_poisson, window, SLIR

TH = np.load('../../figures/variant_B_thetas.npz')
CL = np.load('../../figures/claims_theta.npz')


def ols_log(t, y):
    X = np.column_stack([np.ones_like(t), t]); ly = np.log(y)
    beta, res, *_ = np.linalg.lstsq(X, ly, rcond=None); n = len(y)
    e = ly - X @ beta; s2 = float(np.sum(e ** 2) / max(n - 2, 1))
    cov = np.linalg.inv(X.T @ X) * s2; se = float(np.sqrt(cov[1, 1])); tq = stats.t.ppf(0.975, max(n - 2, 1))
    return beta[1], se, beta[1] - tq * se, beta[1] + tq * se


def series():
    out = {}
    wk, yr, _ = M.load_esp(); m = M.simulate(TH['ESP'][None, :], N.CFG['ESP'])[0]
    out['ESP'] = dict(y=N.DATA['ESP'], sig=N.SIG['ESP'], wk=wk, yr=yr, model=m, kind='wls')
    wk, yr, _ = M.load_rok(); m = M.simulate(TH['ROK'][None, :], N.CFG['ROK'])[0]
    out['ROK'] = dict(y=N.DATA['ROK'], sig=N.SIG['ROK'], wk=wk, yr=yr, model=m, kind='wls')
    yr, wk, n, rate = load_claims(); nw = 26
    cfg = M.Config(region='ROK', n_weeks=nw, weighting='none')
    m = M.simulate(CL['theta'][None, :], cfg)[0] * POP / 1e5          # model counts
    out['NHIS'] = dict(y=n[:nw], sig=None, wk=wk[:nw], yr=yr[:nw], model=m, kind='qp')
    return out


def fit(kind, t, y, sig):
    if kind == 'wls': return wls_loglinear(t, y, sig)[:4]
    if kind == 'qp': return quasi_poisson(t, y)[:4]
    return ols_log(t, y)


def stretch(y, lo, hi):
    p = int(np.argmax(y)); start = int(np.argmax(y >= lo * y[p]))
    ks = [k for k in range(start, p) if y[k] <= hi * y[p]]
    return (ks[0], ks[-1]) if ks else (start, start - 1)


if __name__ == '__main__':
    S = series(); L = ["Calculation 3, part 2: protocols applied to data and to the fitted model curve"]
    L.append("\n--- A. JC's protocol (weights y^2/sigma^2; quasi-Poisson for the insurance counts), data | model curve")
    for frac, at_peak, name in [(0.05, False, '5 % to week before peak'), (0.02, False, '2 % to week before peak'),
                                (0.10, False, '10 % to week before peak'), (0.05, True, '5 % to peak week')]:
        L.append(f"  window {name}:")
        for key in ('ESP', 'ROK', 'NHIS'):
            d = S[key]; y = d['y']; a, b = window(y, frac, at_peak); idx = np.arange(a, b + 1); t = idx.astype(float)
            if len(idx) < 3:
                L.append(f"    {key}: {len(idx)} points, no fit"); continue
            sig = d['sig'][idx] if d['sig'] is not None else None
            rd = fit(d['kind'], t, y[idx], sig); rm = fit(d['kind'], t, d['model'][idx], sig)
            L.append(f"    {key}: ISO {d['wk'][a]}/{d['yr'][a]}-{d['wk'][b]}/{d['yr'][b]}, n={len(idx)}: data r={rd[0]:.3f} [{rd[2]:.3f}; {rd[3]:.3f}] | model curve r={rm[0]:.3f} | SLIR r={SLIR[key]:.2f}")
    L.append("\n--- B. Exponential stretch: unweighted least squares on log y, weeks between lo and hi of the peak, before the peak")
    for lo, hi in [(0.05, 0.50), (0.02, 0.50), (0.10, 0.50), (0.05, 0.70)]:
        L.append(f"  stretch {int(100*lo)}-{int(100*hi)} % of peak:")
        res = {}
        for key in ('ESP', 'ROK', 'NHIS'):
            d = S[key]; y = d['y']; a, b = stretch(y, lo, hi); idx = np.arange(a, b + 1); t = idx.astype(float)
            if len(idx) < 3:
                L.append(f"    {key}: {len(idx)} points (ISO {d['wk'][a]}/{d['yr'][a]}-{d['wk'][b]}/{d['yr'][b]}), no fit"); continue
            rd = ols_log(t, y[idx]); rm = ols_log(t, d['model'][idx]); res[key] = rd
            warn = ' (fewer than 4 points)' if len(idx) < 4 else ''
            L.append(f"    {key}: ISO {d['wk'][a]}/{d['yr'][a]}-{d['wk'][b]}/{d['yr'][b]}, n={len(idx)}{warn}: data r={rd[0]:.3f} [{rd[2]:.3f}; {rd[3]:.3f}], doubling {7*np.log(2)/rd[0]:.1f} d | model curve r={rm[0]:.3f} | SLIR {SLIR[key]:.2f}")
        for k2 in ('ROK', 'NHIS'):
            if 'ESP' in res and k2 in res:
                # NOTE (23-XII-2026): this ratio interval is INCOHERENT with the per-country t intervals
                # (normal 1.96 on delta SEs; pairs the insurance stretch with the Spanish stretch of the same
                # block, i.e. 2-50 % for the 3.0). Superseded by rise_ratio_ci.py (Monte Carlo from each t).
                (rE, sE), (rK, sK) = res['ESP'][:2], res[k2][:2]; ratio = rK / rE; sl = np.sqrt((sK / rK) ** 2 + (sE / rE) ** 2)
                L.append(f"    ratio {k2}/ESP of r, no model: {ratio:.2f} [{ratio*np.exp(-1.96*sl):.2f}; {ratio*np.exp(1.96*sl):.2f}]  (SLIR {SLIR[k2]/SLIR['ESP']:.2f})")
    L.append("\n--- C. Weekly log-increments ln(y_k/y_{k-1}), data | model curve, from 2 % of the peak to the peak")
    for key in ('ESP', 'ROK', 'NHIS'):
        d = S[key]; y = d['y']; p = int(np.argmax(y)); a = int(np.argmax(y >= 0.02 * y[p]))
        L.append(f"  {key}: " + "; ".join(f"{d['wk'][k]}/{d['yr'][k]%100:02d} {np.log(y[k]/y[k-1]):+.2f}|{np.log(d['model'][k]/d['model'][k-1]):+.2f}" for k in range(a, p + 1)))
    txt = "\n".join(L); print(txt); open('rise_loglinear2.log', 'w').write(txt + '\n')
