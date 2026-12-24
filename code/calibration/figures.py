"""Figures for the article (English labels, v4). Static PDFs (LaTeX) plus PNG previews.

Palette: the validated reference categorical order, fixed by entity --
Spain = slot 1 blue, Korea = slot 2 orange, CVA = slot 3 aqua -- never re-assigned
by rank. Recessive hairline grid, thin marks, one axis per panel, legend for >= 2
series plus selective direct labels, text in ink tokens never in series colour.
"""
import os
import re
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq

import model as M
import noise as N

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures'))
COL = {'ESP': '#2a78d6', 'ROK': '#eb6834', 'CVA': '#1baf7a'}
INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
NAME = {'ESP': 'Spain', 'ROK': 'Korea', 'CVA': 'Valencia region'}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 9, 'axes.edgecolor': AXIS, 'axes.linewidth': 0.8,
    'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.titlecolor': INK,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'legend.fontsize': 8, 'figure.dpi': 110, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
})


def labels(region):
    wk, yr, _ = M.load_esp() if region == 'ESP' else M.load_rok() if region == 'ROK' else M.load_cva()
    return [f"{w}/{y % 100:02d}" for w, y in zip(wk, yr)], list(wk), list(yr)


def week_ticks(ax, lab, every=4):
    ax.set_xticks(range(0, len(lab), every))
    ax.set_xticklabels(lab[::every], rotation=0)
    ax.set_xlabel('ISO week')


def shade_holidays(ax, wk, yr, text=True):
    """Christmas / New Year: ISO 52/2016 and 1/2017."""
    idx = [i for i, (w, y) in enumerate(zip(wk, yr)) if (y, w) in ((2016, 52), (2017, 1))]
    if idx:
        ax.axvspan(min(idx) - 0.5, max(idx) + 0.5, color=GRID, alpha=0.6, lw=0, zorder=0)


FOOT = 'Shading: Christmas–New Year (ISO weeks 52/2016 and 1/2017).'


def footnote(fig, extra=''):
    fig.text(0.01, 0.005, FOOT + (' ' + extra if extra else ''), fontsize=7.5, color=INK2, ha='left', va='bottom')


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=110)
    plt.close(fig)
    print('  ', name)


# ---------------------------------------------------------------------------
# Variant B weighted optimum (refit; thetas were not stored earlier)
# ---------------------------------------------------------------------------
def _fit(args):
    region, seed = args
    p = N.make_problem(region, N.DATA[region])
    z = p.fit(p.sweep(seed))
    return region, float(np.sum(p.residual(z) ** 2)), p.thetas(z)[region][0]


def variant_b_thetas():
    path = os.path.join(OUT, 'variant_B_thetas.npz')
    if os.path.exists(path):
        d = np.load(path)
        return {'ESP': d['ESP'], 'ROK': d['ROK']}
    with Pool(16) as pool:
        out = pool.map(_fit, [(r, s) for r in ('ESP', 'ROK') for s in range(9000, 9008)])
    best = {}
    for r, c, th in out:
        if r not in best or c < best[r][0]:
            best[r] = (c, th)
    th = {r: best[r][1] for r in best}
    np.savez(path, **th)
    return th


# ---------------------------------------------------------------------------
# Figure 1: the data
# ---------------------------------------------------------------------------
def fig_data():
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 7.2), sharex='col')
    for j, r in enumerate(('ESP', 'ROK')):
        cfg = N.CFG[r]; lab, wk, yr = labels(r)
        ili, f, ft, n, _ = N.base_series(r)
        se = np.sqrt(ft * (1 - ft) / np.where(n > 0, n, 1))
        x = np.arange(cfg.n_weeks); c = COL[r]
        unit = 'per 100,000 population' if r == 'ESP' else 'per 1,000 consultations'
        ax = axes[0, j]; ax.plot(x, ili, color=c, lw=1.8); ax.set_title(f'{NAME[r]}: reported ILI', loc='left')
        ax.set_ylabel(unit); shade_holidays(ax, wk, yr)
        ax = axes[1, j]; ax.plot(x, f, color=c, lw=1.2, zorder=2)
        ax.errorbar(x, f, yerr=se, fmt='o', ms=2.2, color=c, ecolor=INK2, elinewidth=0.8, capsize=1.5, zorder=3)
        ax.set_title('Influenza A positivity (sentinel samples)', loc='left')
        ax.set_ylabel('fraction of samples'); ax.set_ylim(0, 0.75); shade_holidays(ax, wk, yr, text=False)
        ax = axes[2, j]; y = ili * f; ax.plot(x, y, color=c, lw=1.8)
        ax.set_title('ILI × positivity: the series that is fitted', loc='left'); ax.set_ylabel(unit)
        shade_holidays(ax, wk, yr, text=False); week_ticks(ax, lab, 4 if r == 'ESP' else 6)
        k = int(y.argmax()); ax.annotate(f'peak {lab[k]}', (k, y[k]), xytext=(6, 0), textcoords='offset points',
                                          fontsize=7.5, color=INK2, va='center')
    fig.suptitle('Season 2016–17: from ILI to ILI attributable to influenza A', x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, 'fig1_datos')


# ---------------------------------------------------------------------------
# Figure 2: variant B fit and residuals
# ---------------------------------------------------------------------------
def fig_fit(th):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.0), sharex='col', gridspec_kw={'height_ratios': [2.2, 1]})
    for j, r in enumerate(('ESP', 'ROK')):
        cfg = N.CFG[r]; lab, wk, yr = labels(r); y = N.DATA[r]; s = N.SIG[r]
        m = M.simulate(th[r], cfg)[0]; x = np.arange(cfg.n_weeks); c = COL[r]
        rep = M.derived(th[r], cfg); rr = rep['r_per_week'][0]
        ax = axes[0, j]
        try:
            bands = np.load('posterior_bands.npz')
            bq = bands[f'{r}_pred']
            ax.fill_between(x, bq[0], bq[1], color=c, alpha=0.14, lw=0, zorder=1,
                            label='95% predictive band (Bayesian)')
        except (FileNotFoundError, KeyError):
            pass
        ax.errorbar(x, y, yerr=s, fmt='o', ms=3.5, color=INK2, ecolor=AXIS, elinewidth=0.8, capsize=0, label='data ± σ', zorder=3)
        ax.plot(x, m, color=c, lw=2, label='SLIR, T_g = 4 d', zorder=2)
        ax.set_title(f'{NAME[r]}:  r = {rr:.2f} per week,  R_eff = {th[r][0]:.2f}  (T_g = 4 d)', loc='left')
        ax.set_ylabel('per 100,000 population' if r == 'ESP' else 'per 1,000 consultations'); ax.legend(loc='upper right')
        shade_holidays(ax, wk, yr)
        ax = axes[1, j]; z = (y - m) / s
        ax.bar(x, z, color=c, width=0.7, lw=0); ax.axhline(0, color=AXIS, lw=0.8)
        for lvl in (2, -2): ax.axhline(lvl, color=MUTED, lw=0.6, ls=(0, (3, 3)))
        ax.set_ylabel('residual / σ'); ax.set_ylim(-4.2, 4.2); shade_holidays(ax, wk, yr, text=False)
        week_ticks(ax, lab, 4 if r == 'ESP' else 6)
        k = int(np.argmax(np.abs(z))); ax.annotate(f'{lab[k]}: {z[k]:+.1f}σ', (k, z[k]), xytext=(8, 0 if z[k] > 0 else 0),
                                                   textcoords='offset points', fontsize=7.5, color=INK2, va='center')
    fig.suptitle('Fit with a common generation time (4 days) and standardised residuals', x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, 'fig2_ajuste_residuos')


# ---------------------------------------------------------------------------
# Figure 3: T_g profiles (from tg_profile.log)
# ---------------------------------------------------------------------------
def parse_tg_log():
    """ESP from tg_profile.log; ROK from redo_korea.log (the seed-box-corrected
    profile of 31-VIII; the earlier one carried the 1e-9 conditioning)."""
    txt = open('tg_profile.log', encoding='utf-8').read()
    out = {}
    m = re.search(r"\n  ESP: .*?\n.*?\n.*?->  (.*?)\n", txt, flags=re.S)
    out['ESP'] = np.array([tuple(float(v) for v in tok.split(':')) for tok in m.group(1).split()])
    rows, grab = [], False
    for line in open('redo_korea.log', encoding='utf-8'):
        f = line.split()
        if line.startswith('perfil T_g ROK'):
            grab = True
        elif grab and len(f) == 5 and f[0][0].isdigit():
            tg, d, reff, r = (float(x) for x in f[:4])
            rows.append((tg, d, r, reff))
        elif grab and rows and (not f or not f[0][0].isdigit()):
            break
    out['ROK'] = np.array(rows)           # columns: T_g, dchi2, r, Reff
    return out


def fig_tg(prof):
    thr = {'ESP': 3.84 * 2.73, 'ROK': 3.84 * 1.98}
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for r in ('ESP', 'ROK'):
        p = prof[r]; c = COL[r]
        ax.plot(p[:, 0], p[:, 1], color=c, lw=2, marker='o', ms=4, label=NAME[r])
        ax.axhline(thr[r], color=c, lw=0.9, ls=(0, (4, 3)))
        ax.text(1.35, thr[r] + (0.9 if r == 'ESP' else -0.9), f'95% threshold × φ, {NAME[r]} ({thr[r]:.1f})',
                fontsize=7.5, color=INK2, va='bottom' if r == 'ESP' else 'top')
        ok = p[p[:, 1] <= thr[r], 0]
        ax.axvspan(ok.min() - 0.1, ok.max() + 0.1, color=c, alpha=0.10, lw=0)
    ax.axhline(3.84, color=MUTED, lw=0.7, ls=(0, (2, 3))); ax.text(5.6, 3.84 - 0.9, 'nominal threshold 3.84', fontsize=7.5, color=MUTED, va='top', ha='center')
    ax.set_xlabel('generation time T_g (days)'); ax.set_ylabel('Δχ² above the minimum'); ax.set_xlim(1.3, 8.2)
    ax.set_title('Profile over T_g: the two countries\' intervals do not overlap', loc='left')
    ax.legend(loc='upper right')
    fig.tight_layout(); save(fig, 'fig3_perfil_Tg')


# ---------------------------------------------------------------------------
# Figure 4: the scaling orbit through the published optimum
# ---------------------------------------------------------------------------
def fig_orbit():
    theta = np.array([11.19, 9.24, 6.45, 3_312_577.0, 9.0, 1.0, 263.004, 0.0579])   # Adenane Table 2, model order
    N_old = 4_950_738.0
    alphas = np.linspace(0.55, 1.4941, 25)
    rows = {}
    for lam in (False, True):
        cfg = M.Config(parametrisation='full', observation='instant', vital_dynamics=lam, units='people',
                       series='superseded', population=N_old)
        th = np.repeat(theta[None, :], len(alphas), axis=0)
        th[:, 0] /= alphas; th[:, 3:6] *= alphas[:, None]; th[:, 7] /= alphas
        rows[lam] = M.rmse(th, cfg)
    immune = 100 * (1 - alphas * theta[3] / N_old)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.axhspan(338.5, 372.35, color=GRID, alpha=0.6, lw=0)
    ax.text(1, 371, 'band of "same fit quality" in the 2024 paper (≤ 1.1 × minimum)', fontsize=7.5, color=INK2, va='top')
    ax.plot(immune, rows[False], color=COL['CVA'], lw=2, label='without births and deaths (λ = 0)')
    ax.plot(immune, rows[True], color=MUTED, lw=1.6, ls=(0, (5, 2)), label='with births, λ = 789 per week')
    i0 = int(np.argmin(np.abs(alphas - 1))); ax.plot(immune[i0], rows[False][i0], 'o', color=INK, ms=6)
    ax.annotate('published optimum\n(R(0) = 33%, R₀ = 1.74)', (immune[i0], rows[False][i0]), xytext=(-70, -28), textcoords='offset points', fontsize=7.5, color=INK2, arrowprops=dict(arrowstyle='-', color=AXIS, lw=0.8))
    ax.set_xlabel('initially immune fraction R(0) (%)   —   along the orbit R₀ runs from 1.16 to 3.15'); ax.set_ylabel('RMSE (cases)')
    ax.set_title('The scaling orbit: the same fit written in 26 ways', loc='left'); ax.set_ylim(336, 374)
    ax.legend(loc='lower right'); fig.tight_layout(); save(fig, 'fig4_orbita')


# ---------------------------------------------------------------------------
# Figure 5: the external chain -- Reff and attack rate against T_g
# ---------------------------------------------------------------------------
def fig_chain(prof):
    def final_size(R): return brentq(lambda c: 1 - c - np.exp(-R * c), 1e-9, 1 - 1e-12) if R > 1 else 0.0
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for r in ('ESP', 'ROK'):
        p = prof[r]; c = COL[r]
        axes[0].plot(p[:, 0], p[:, 3], color=c, lw=2, marker='o', ms=4, label=NAME[r])
        axes[0].annotate(NAME[r], (p[-1, 0], p[-1, 3]), xytext=(5, 0), textcoords='offset points', fontsize=8, color=INK2, va='center')
        cT = [100 * final_size(R) for R in p[:, 3]]
        axes[1].plot(p[:, 0], cT, color=c, lw=2, marker='o', ms=4, label=NAME[r])
        axes[1].annotate(NAME[r], (p[-1, 0], cT[-1]), xytext=(5, 0), textcoords='offset points', fontsize=8, color=INK2, va='center')
    for ax in axes:
        ax.axvspan(2.0, 4.5, color=GRID, alpha=0.7, lw=0); ax.set_xlim(1.3, 8.6); ax.set_xlabel('generation time T_g (days)')
    axes[0].text(3.5, 1.1, 'household\nstudies', ha='center', va='bottom', fontsize=7.5, color=INK2)
    axes[0].set_ylabel('R_eff'); axes[0].set_title('R_eff = (1 + r/ε)(1 + r/γ): r from the data, T_g assumed', loc='left'); axes[0].legend(loc='lower right')
    axes[1].legend(loc='center right')
    axes[1].set_ylabel('% of the susceptible group infected'); axes[1].set_title('Share of the susceptible group that is infected, c(T)', loc='left')
    axes[1].axhspan(10, 20, color=COL['CVA'], alpha=0.12, lw=0); axes[1].text(8.5, 15, 'literature:\n10–20% of the\npopulation', fontsize=7.5, color=INK2, ha='right', va='center')
    fig.tight_layout(); save(fig, 'fig5_cadena_externa')


# ---------------------------------------------------------------------------
# Figure 6: the second Korean series (NHIS claims) -- fit and shape comparison
# ---------------------------------------------------------------------------
def fig_claims():
    d = np.load(os.path.join(OUT, 'claims_theta.npz'))
    th, y, s, yr, wk, rate = d['theta'], d['y'], d['sig'], d['yr'], d['wk'], d['rate']
    nw = len(y)
    cfg = M.Config(region='ROK', n_weeks=nw, weighting='none')
    m = M.simulate(th, cfg)[0]
    rr = M.derived(th, cfg)['r_per_week'][0]
    lab_all = [f"{w}/{yy % 100:02d}" for w, yy in zip(wk, yr)]
    c = COL['ROK']
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    # left: the claims series, the fitted window and the SLIR fit
    ax = axes[0]; x = np.arange(len(rate))
    ax.plot(x, rate, color=AXIS, lw=1.2, label='whole season (52 weeks)', zorder=1)
    ax.errorbar(x[:nw], y, yerr=s, fmt='o', ms=3.5, color=INK2, ecolor=AXIS, elinewidth=0.8, capsize=0,
                label='fitted window ± σ', zorder=3)
    ax.plot(x[:nw], m, color=c, lw=2, label='SLIR, T_g = 4 d', zorder=2)
    ax.set_title(f'Korea, insurance (NHIS) series\nr = {rr:.2f} per week,  R_eff = {th[0]:.2f}  (T_g = 4 d)', loc='left')
    ax.set_ylabel('episodes per 100,000 residents'); ax.legend(loc='upper right')
    shade_holidays(ax, list(wk), list(yr)); week_ticks(ax, lab_all, 6)
    # right: both Korean series scaled to their own peak
    ax = axes[1]
    yS = N.DATA['ROK']; labS, wkS, yrS = labels('ROK')
    keyS = {(yy, w): i for i, (w, yy) in enumerate(zip(wkS, yrS))}
    xS = np.arange(len(yS))
    xC = np.array([keyS.get((int(yy), int(w)), np.nan) for w, yy in zip(wk, yr)])
    ax.plot(xS, yS / yS.max(), color=INK2, lw=1.8, ls=(0, (4, 2)), label='sentinel ILI × positivity')
    ax.plot(xC, rate / rate.max(), color=c, lw=2, label='insurance (NHIS) series')
    kS = int(yS.argmax()); ax.axvline(kS, color=AXIS, lw=0.8, zorder=0)
    ax.annotate(f'both peak in\nISO week {labS[kS]}', (kS, 0.55), xytext=(10, 0), textcoords='offset points', fontsize=7.5, color=INK2, va='center')
    ax.set_title('Two Korean series, one shape\n(each scaled to its own peak)', loc='left'); ax.set_ylabel('fraction of own peak'); ax.set_ylim(0, 1.08)
    ax.legend(loc='center right', fontsize=7); shade_holidays(ax, wkS, yrS); week_ticks(ax, labS, 6)
    fig.tight_layout(); save(fig, 'fig6_nhis_claims')


if __name__ == '__main__':
    print('figures ->', OUT)
    th = variant_b_thetas()
    prof = parse_tg_log()
    fig_data(); fig_fit(th); fig_tg(prof); fig_orbit(); fig_chain(prof); fig_claims()
