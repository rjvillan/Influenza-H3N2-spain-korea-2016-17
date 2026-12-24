"""Table 1 of the article: what can be read directly from the data (added 24-XII-2026,
when the repository was assembled; the figures had been computed by hand before).
For each country: peak of the raw ILI and of ILI x influenza-A positivity (value and ISO
week), width at half height of the fitted series (integer count of consecutive weeks at or
above half the peak, and linear interpolation of the two crossings) and the relative
binomial error of the positivity, sqrt(Var f_k)/f_k, over those same weeks."""
import numpy as np
import model as M
from spain_korea import CFG

for reg in ('ESP', 'ROK'):
    cfg = CFG[reg]
    wk, yr, ili = M.load_esp() if reg == 'ESP' else M.load_rok()
    wk, yr, ili = wk[:cfg.n_weeks], yr[:cfg.n_weeks], ili[:cfg.n_weeks]
    frac, se = (v[:cfg.n_weeks] for v in M.flu_a_fraction(reg))
    y = M.observed(cfg)
    k = int(np.argmax(y)); k_ili = int(np.argmax(ili))
    half = y[k] / 2
    above = y >= half
    i0 = k
    while i0 > 0 and above[i0 - 1]:
        i0 -= 1
    i1 = k
    while i1 < len(y) - 1 and above[i1 + 1]:
        i1 += 1
    count = i1 - i0 + 1
    # linear interpolation of the crossings on each side (weeks i0-1 -> i0 and i1 -> i1+1)
    left = (i0 - 1) + (half - y[i0 - 1]) / (y[i0] - y[i0 - 1])
    right = i1 + (y[i1] - half) / (y[i1] - y[i1 + 1])
    rel = se[above] / frac[above]
    print(f"{reg}: ILI peak {ili[k_ili]:.1f} ISO {wk[k_ili]}/{yr[k_ili]}; "
          f"ILI x positivity peak {y[k]:.1f} ISO {wk[k]}/{yr[k]}; "
          f"width at half height {count} weeks ({right - left:.1f} interpolated); "
          f"relative error of positivity over those weeks {100 * rel.min():.1f}-{100 * rel.max():.1f} %")
