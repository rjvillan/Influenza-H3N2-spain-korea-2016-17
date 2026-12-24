"""SLIR influenza model for the Valencian Community, 2016-2017 season.

This module is the single source of truth for the model, the data and the
constants. Everything else -- calibration, profiling, figures -- imports it.

Design decisions and their justification are in
`0_resumenes/calibracion_CVA_decisiones.md` (D1-D10). The short version:

PARAMETRISATION
    The 8-parameter model (beta, eps, gam, S0, L0, I0, p, a) has an exact
    scaling symmetry: (S,L,I) -> alpha*(S,L,I), beta -> beta/alpha,
    p -> p/alpha leaves the observed series bit-identical. Only 7 combinations
    are identifiable. The production parametrisation is those 7:

        Reff0   effective reproduction number at t=0, = beta*s0/gamma
        eps     L->I rate, 1/week
        gam     I->R rate, 1/week
        ell     L(0)/S(0), the latent part of the initial inoculum
        iota    I(0)/S(0), the infectious part of the initial inoculum
        a       additive baseline: non-influenza ILI
        Pi      reporting scale, = p*S(0)

    beta, S(0), p and s0 do not appear. They are not estimated, so they are not
    reported. The 'full' parametrisation is kept only to reproduce published
    results and to run the vital-dynamics sensitivity analysis.

VITAL DYNAMICS
    Off by default. Over a 33-week season births are 0.53% of N and correct R0
    in the sixth decimal, but they break the scaling symmetry and manufacture a
    spurious optimum along the direction the data cannot resolve.

    They can only be switched on in the 'full' parametrisation: the reduced one
    would need lambda/S(0), which reintroduces the very s0 the reduction
    removes. That is not a limitation of the code, it is the algebra.

OBSERVATION MAP
    'integral' (production)  y_k = a + Pi*(c(k) - c(k-1)),  c = int eps*L
    'instant'  (published)   y_k = a + Pi*gam*w(k)
    The integral is the correct weekly incidence. The instant form is a
    rectangle approximation shifted by half a week; it is kept so that the
    choice of observation map can be run as a sensitivity analysis.

NUMERICS
    Fixed-step RK4, 48 steps per week (3.5 h). Over the whole search box the
    fastest Jacobian eigenvalue is 33.2 week^-1, so |h*lambda| = 0.69 against
    the RK4 stability limit of 2.785: a margin of 4. An adaptive LSODA path is
    kept for verification; `verify_step_size()` runs the checks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

#: Valencian Community population, 2016 municipal register (INE), Table 2 of
#: the IS-150 surveillance report.
N_CVA = 4_959_968.0

#: Births per week, from 41,157 births a year (Institut Valencia d'Estadistica).
BIRTHS_PER_WEEK = 7 * 41_157 / 365

#: Carrat et al. (2008): latent period 4 -> 0.5 days, infectious period 3 -> 1 day.
EPS_BOUNDS = (7 / 4, 14.0)
GAM_BOUNDS = (7 / 3, 7.0)

#: Production bounds for the mean generation time, from household transmission
#: studies (serial interval ~3 days for influenza A; Vink et al. 2014, Cowling
#: et al. 2009 -- figures to be double-checked against the papers). The data do
#: not determine T_g (profiles hit whatever box they are given), so it enters
#: as an external input: fixed, banded, or as a prior. The latency/infectious
#: split barely matters (Reff moves < 0.5 % across splits at fixed r and T_g).
TG_BOUNDS_HOUSEHOLD = (2.5, 4.5)


def theta_from_tg(reff, tg_days, ell, iota, a, pi, latency_share=0.5):
    """Map the (T_g, share) parametrisation onto the 7-parameter reduced model:
    eps = 7/(share*T_g), gam = 7/((1-share)*T_g), with T_g in days."""
    reff, tg = np.broadcast_arrays(np.atleast_1d(np.asarray(reff, float)),
                                   np.atleast_1d(np.asarray(tg_days, float)))
    eps = 7.0 / (latency_share * tg)
    gam = 7.0 / ((1.0 - latency_share) * tg)
    cols = np.broadcast_arrays(reff, eps, gam, *[np.atleast_1d(np.asarray(v, float))
                                                 for v in (ell, iota, a, pi)])
    return np.stack(cols, axis=1)

#: Length of the CVA series. Other regions carry their own length in Config.
N_WEEKS = 33

#: Coefficients of the non-influenza ILI baseline. 'constant' is a single
#: additive term; 'linear' and 'quadratic' let it change through the season,
#: which the residuals of the constant fit say it does. The polynomial is in
#: u = (k - 16)/16, so u runs over [-1, 1] across the 33 weeks and the
#: coefficients stay comparable in size.
BASELINE_NAMES = {
    'constant':  ('a0',),
    'linear':    ('a0', 'a1'),
    'quadratic': ('a0', 'a1', 'a2'),
}

_CORE_NAMES = {
    'reduced': ('Reff0', 'eps', 'gam', 'ell', 'iota'),
    'full':    ('beta', 'eps', 'gam', 'S0', 'L0', 'I0'),
}


def parameter_names(parametrisation: str, baseline: str = 'constant'):
    """Parameter order: core dynamics, baseline coefficients, reporting scale."""
    tail = ('Pi',) if parametrisation == 'reduced' else ('p',)
    return _CORE_NAMES[parametrisation] + BASELINE_NAMES[baseline] + tail


def baseline_basis(n_weeks: int) -> np.ndarray:
    """Design matrix of the baseline: row j is u**j at each week, with
    u = (k - (n-1)/2) / ((n-1)/2) running over [-1, 1]. Shape (3, n_weeks)."""
    u = (np.arange(n_weeks) - (n_weeks - 1) / 2) / ((n_weeks - 1) / 2)
    return np.stack([u ** j for j in range(3)])

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         '..', '..', 'data')


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    """How the model is set up for one run.

    `units` says what the observed series and the parameters `a` and `Pi` (or
    `p`) are expressed in: 'rate' is cases per 100,000 as published, 'people'
    multiplies by population/1e5. The choice is a pure rescaling and changes
    nothing identifiable, but it must be consistent between the data and the
    parameters. Published fits used 'people'.
    """

    region: str = 'CVA'                   # 'CVA' | 'ROK' | 'ESP'
    #: 'none' fits the ILI series as published. 'fluA' multiplies it week by
    #: week by the influenza-A positivity of the virological surveillance
    #: (ILI x percent positive), which is the standard influenza-attributable
    #: ILI proxy and what a single-strain model represents. For CVA the weight
    #: is the Spanish national sentinel positivity: the IS-150 report only
    #: gives the season aggregate (162/340), and ~10 swabs a week are too few.
    weighting: str = 'none'               # 'none' | 'fluA'
    n_weeks: int = N_WEEKS                # length of the observed series
    parametrisation: str = 'reduced'      # 'reduced' | 'full'
    baseline: str = 'constant'            # 'constant' | 'linear' | 'quadratic'
    observation: str = 'integral'         # 'integral' | 'instant'
    vital_dynamics: bool = False
    units: str = 'rate'                   # 'rate' | 'people'
    series: str = 'current'               # 'current' | 'superseded'
    population: float = N_CVA
    steps_per_week: int = 48
    integrator: str = 'rk4'               # 'rk4' | 'lsoda'
    #: Half-open index range of the 33 weeks that the error is scored on. The
    #: model is always integrated from week 0 -- the epidemic needs its own
    #: history -- so this trims the residuals, never the simulation.
    score_weeks: tuple | None = None      # None means the whole series

    def __post_init__(self):
        if self.parametrisation not in _CORE_NAMES:
            raise ValueError(f"unknown parametrisation {self.parametrisation!r}")
        if self.baseline not in BASELINE_NAMES:
            raise ValueError(f"unknown baseline {self.baseline!r}")
        if self.observation not in ('integral', 'instant'):
            raise ValueError(f"unknown observation map {self.observation!r}")
        if self.units not in ('rate', 'people'):
            raise ValueError(f"unknown units {self.units!r}")
        if self.region not in ('CVA', 'ROK', 'ESP'):
            raise ValueError(f"unknown region {self.region!r}")
        if self.weighting not in ('none', 'fluA'):
            raise ValueError(f"unknown weighting {self.weighting!r}")
        if self.score_weeks is None:
            object.__setattr__(self, 'score_weeks', (0, self.n_weeks))
        lo, hi = self.score_weeks
        if not (0 <= lo < hi <= self.n_weeks):
            raise ValueError(f"score_weeks {self.score_weeks} outside 0..{self.n_weeks}")
        if self.vital_dynamics and self.parametrisation == 'reduced':
            raise ValueError(
                "vital dynamics need lambda/S(0), which reintroduces s0 and "
                "undoes the reduction. Use parametrisation='full'.")

    @property
    def names(self):
        return parameter_names(self.parametrisation, self.baseline)

    @property
    def n_baseline(self):
        return len(BASELINE_NAMES[self.baseline])


#: The production configuration for this work.
PRODUCTION = Config()


# ---------------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------------

def load_cva(series: str = 'current'):
    """Read `data/CVA_data.txt`.

    Returns (iso_week, year, rate) with rate in cases per 100,000. The file
    keeps the earlier digitisation after a '#' on each data line; `series =
    'superseded'` reads that column instead. It is what the published estimates
    were fitted to and is kept only for traceability.
    """
    path = os.path.normpath(os.path.join(_DATA_DIR, 'CVA_data.txt'))
    weeks, years, current, old = [], [], [], []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            left, _, right = line.partition('#')
            fields = left.split()
            weeks.append(int(fields[0]))
            years.append(int(fields[1]))
            current.append(float(fields[2]))
            old.append(float(right.strip()))
    rate = current if series == 'current' else old
    return np.array(weeks), np.array(years), np.array(rate, dtype=float)


def load_rok():
    """Read `data/ROK_data.txt`: 53 ISO weeks, 35/2016 to 35/2017,
    ILI cases per 1,000 outpatient consultations. Returns (iso_week, year, rate).
    """
    path = os.path.normpath(os.path.join(_DATA_DIR, 'ROK_data.txt'))
    weeks, years, rate = [], [], []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            fields = line.partition('#')[0].split()
            weeks.append(int(fields[0]))
            years.append(int(fields[1]))
            rate.append(float(fields[2]))
    return np.array(weeks), np.array(years), np.array(rate, dtype=float)


#: Where the ROK series is cut for a single-strain fit: the A(H3N2) wave has
#: fallen to 7% of its peak by ISO 9/2017 and influenza B takes over from ISO
#: 10/2017 (FluNet). Index of the first week NOT used. Where exactly to cut is a
#: sensitivity analysis, not a result; anything from ISO 8 to 13 isolates the
#: same wave.
ROK_CUT_INDEX = 27          # weeks 35/2016 .. 9/2017


def load_esp():
    """Read `data/ESP_ILI_FluID.txt`: Spain, national sentinel ILI
    rate per 100,000, ISO weeks 40/2016 to 20/2017 (33 weeks, same window as
    CVA). Returns (iso_week, year, rate)."""
    path = os.path.normpath(os.path.join(_DATA_DIR, 'ESP_ILI_FluID.txt'))
    weeks, years, rate = [], [], []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            f = line.split()
            weeks.append(int(f[0])); years.append(int(f[1])); rate.append(float(f[4]))
    return np.array(weeks), np.array(years), np.array(rate, dtype=float)


_VIROLOGY_FILE = {'ESP': 'ESP_virology_FluNet.txt', 'CVA': 'ESP_virology_FluNet.txt',
                  'ROK': 'ROK_virology_FluNet.txt'}


def flu_a_fraction(region: str):
    """Weekly influenza-A positivity (INF_A / processed) and its binomial
    standard error, from the FluNet-derived tables. Returns (frac, se), each of
    the full length of that region's virology file."""
    path = os.path.normpath(os.path.join(_DATA_DIR, _VIROLOGY_FILE[region]))
    frac, se = [], []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            f = line.split('\t')
            n, a = float(f[3]), float(f[4])
            p = a / n if n > 0 else 0.0
            frac.append(p)
            se.append(np.sqrt(p * (1 - p) / n) if n > 0 else 0.0)
    return np.array(frac), np.array(se)


def flu_a_counts(region: str):
    """Weekly (specimens processed, influenza-A detections) from the FluNet-derived
    tables, full length of the region's virology file."""
    path = os.path.normpath(os.path.join(_DATA_DIR, _VIROLOGY_FILE[region]))
    n, a = [], []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            f = line.split('\t')
            n.append(float(f[3])); a.append(float(f[4]))
    return np.array(n), np.array(a)


def load_esp_counts():
    """Spain: weekly (ILI cases, covered population) behind the national rate."""
    path = os.path.normpath(os.path.join(_DATA_DIR, 'ESP_ILI_FluID.txt'))
    cases, pop = [], []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            f = line.split()
            cases.append(float(f[2])); pop.append(float(f[3]))
    return np.array(cases), np.array(pop)


def observed(cfg: Config) -> np.ndarray:
    """The observed series in the units the configuration asks for."""
    if cfg.region == 'CVA':
        _, _, rate = load_cva(cfg.series)
    elif cfg.region == 'ESP':
        _, _, rate = load_esp()
    else:
        _, _, rate = load_rok()
        rate = rate[:cfg.n_weeks]
    if len(rate) != cfg.n_weeks:
        raise ValueError(f"expected {cfg.n_weeks} weeks, found {len(rate)}")
    if cfg.weighting == 'fluA':
        frac, _ = flu_a_fraction(cfg.region)
        rate = rate * frac[:cfg.n_weeks]
    if cfg.units == 'people':
        return rate * cfg.population / 1e5
    return rate


# ---------------------------------------------------------------------------
# INTEGRATION
# ---------------------------------------------------------------------------

def _rhs(state, coef, cfg: Config):
    """Right-hand side, vectorised over the batch.

    `state` is (4, M): the three epidemiological compartments plus the
    accumulator. `coef` carries whatever the parametrisation needs.
    """
    x1, x2, x3, _ = state                       # S,L,I or u,v,w
    eps, gam, force, lam, mu = coef
    infection = force * x1 * x3
    return np.stack([
        lam - infection - mu * x1,
        infection - (eps + mu) * x2,
        eps * x2 - (gam + mu) * x3,
        eps * x2,
    ])


def _integrate_rk4(y0, coef, cfg: Config):
    """Fixed-step RK4. Returns the state at weeks 0..n_weeks, shape (4, M, W+1)."""
    h = 1.0 / cfg.steps_per_week
    y = y0
    out = np.empty((4, y0.shape[1], cfg.n_weeks + 1))
    out[:, :, 0] = y
    for week in range(cfg.n_weeks):
        for _ in range(cfg.steps_per_week):
            k1 = _rhs(y, coef, cfg)
            k2 = _rhs(y + 0.5 * h * k1, coef, cfg)
            k3 = _rhs(y + 0.5 * h * k2, coef, cfg)
            k4 = _rhs(y + h * k3, coef, cfg)
            y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        out[:, :, week + 1] = y
    return out


def _integrate_lsoda(y0, coef, cfg: Config):
    """Adaptive reference path, one batch member at a time. For verification."""
    from scipy.integrate import solve_ivp
    m = y0.shape[1]
    out = np.empty((4, m, cfg.n_weeks + 1))
    t_eval = np.arange(cfg.n_weeks + 1, dtype=float)
    for j in range(m):
        coef_j = tuple(c[j] if np.ndim(c) else c for c in coef)

        def rhs(t, y, coef_j=coef_j):
            return _rhs(y[:, None], coef_j, cfg)[:, 0]

        sol = solve_ivp(rhs, [0.0, float(cfg.n_weeks)], y0[:, j], t_eval=t_eval,
                        method='LSODA', rtol=1e-13, atol=1e-16)
        out[:, j, :] = sol.y
    return out


# ---------------------------------------------------------------------------
# THE MODEL
# ---------------------------------------------------------------------------

def _unpack(theta, cfg: Config):
    """Turn a (M, n) parameter array into initial conditions and coefficients."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    if theta.shape[1] != len(cfg.names):
        raise ValueError(f"expected {len(cfg.names)} parameters "
                         f"{cfg.names}, got {theta.shape[1]}")
    nb = cfg.n_baseline
    core = [theta[:, k] for k in range(theta.shape[1] - nb - 1)]
    a_coef = theta[:, -nb - 1:-1]                # (M, nb)
    scale = theta[:, -1]
    baseline = a_coef @ baseline_basis(cfg.n_weeks)[:nb]     # (M, n_weeks)

    if cfg.parametrisation == 'reduced':
        reff, eps, gam, ell, iota = core
        zero = np.zeros_like(reff)
        y0 = np.stack([np.ones_like(reff), ell, iota, zero])
        force = reff * gam                       # = beta*s0, with u = S/S(0)
        coef = (eps, gam, force, zero, zero)
    else:
        beta, eps, gam, s_init, l_init, i_init = core
        y0 = np.stack([s_init, l_init, i_init, np.zeros_like(beta)])
        force = beta / cfg.population
        if cfg.vital_dynamics:
            lam = np.full_like(beta, BIRTHS_PER_WEEK)
            mu = lam / cfg.population
        else:
            lam = mu = np.zeros_like(beta)
        coef = (eps, gam, force, lam, mu)
    return y0, coef, baseline, scale


def simulate(theta, cfg: Config = PRODUCTION) -> np.ndarray:
    """Weekly observable for a batch of parameter sets. Returns (M, 33).

    Non-finite results are returned as they are; `rmse` turns them into a
    finite but strictly ordered penalty, so that no two failures ever tie.
    """
    y0, coef, baseline, scale = _unpack(theta, cfg)
    integrate = _integrate_rk4 if cfg.integrator == 'rk4' else _integrate_lsoda
    traj = integrate(y0, coef, cfg)

    if cfg.observation == 'integral':
        incidence = np.diff(traj[3], axis=1)             # C(k) - C(k-1)
    else:
        gam = coef[1]
        incidence = gam[:, None] * traj[2][:, :cfg.n_weeks]  # gamma * I(t_k)

    return baseline + scale[:, None] * incidence


def rmse(theta, cfg: Config = PRODUCTION, data: np.ndarray | None = None):
    """Root mean square error, one value per parameter set. Shape (M,).

    There is no failure sentinel. The objective is a plain RMSE, continuous
    wherever the model integrates, so exact ties between distinct evaluations
    happen only by floating-point coincidence. A parameter set that produces
    non-finite values -- which the step size is chosen to prevent -- is scored
    by how far it blew up, which keeps the ordering strict and gives the
    optimiser a direction out.
    """
    data = observed(cfg) if data is None else data
    lo, hi = cfg.score_weeks
    model = simulate(theta, cfg)[:, lo:hi]
    data = data[lo:hi]
    bad = ~np.isfinite(model).all(axis=1)
    safe = np.where(np.isfinite(model), model, 0.0)
    err = np.sqrt(np.mean((safe - data[None, :]) ** 2, axis=1))
    if bad.any():
        magnitude = np.nansum(np.abs(np.where(np.isfinite(model), 0.0, 1.0)),
                              axis=1)
        err = np.where(bad, 1e6 * (1.0 + magnitude), err)
    return err


# ---------------------------------------------------------------------------
# DERIVED QUANTITIES
# ---------------------------------------------------------------------------

def derived(theta, cfg: Config = PRODUCTION) -> dict:
    """Quantities the fit determines, plus those needing s0 from outside.

    Identifiable, straight from the fit:
        attack_rate_susceptible  c(T): fraction of the initially susceptible
                                 who were infected over the season
        T_g                      mean generation interval, in days
        r                        initial exponential growth rate, 1/week,
                                 from Euler-Lotka Reff0 = (1+r/eps)(1+r/gam)

    Needing an external attack rate (Nicholson et al. 2003, 10-20% of the
    population), returned as the interval it implies:
        s0, R0, R_initial (the initially immune fraction)
    """
    from scipy.optimize import brentq

    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    if cfg.parametrisation != 'reduced':
        raise ValueError("derived quantities are defined on the reduced fit")
    reff, eps, gam = theta[:, 0], theta[:, 1], theta[:, 2]

    y0, coef, _, _ = _unpack(theta, cfg)
    traj = _integrate_rk4(y0, coef, cfg)
    c_final = traj[3][:, -1]                       # c(T) = C(T)/S(0)

    # Euler-Lotka has a positive root only when Reff0 > 1; below that there is
    # no growth phase and r is reported as NaN rather than raising.
    r = np.array([brentq(lambda x, R=R, e=e, g=g: (1 + x / e) * (1 + x / g) - R,
                         1e-12, 100.0) if R > 1.0 else np.nan
                  for R, e, g in zip(reff, eps, gam)])

    out = {
        'attack_rate_susceptible': c_final,
        'T_g_days': (1 / eps + 1 / gam) * 7,
        'r_per_week': r,
        'doubling_time_days': np.log(2) / r * 7,
    }
    for label, magnitude in (('low', 0.10), ('high', 0.20)):
        s0 = magnitude / c_final
        out[f's0_{label}'] = s0
        out[f'R0_{label}'] = reff / s0
        out[f'immune_at_start_{label}'] = 1.0 - s0
    return out


# ---------------------------------------------------------------------------
# VERIFICATION
# ---------------------------------------------------------------------------

def verify_step_size(theta, cfg: Config = PRODUCTION):
    """Fixed step against the adaptive reference, and the order of convergence."""
    from dataclasses import replace
    reference = simulate(theta, replace(cfg, integrator='lsoda'))[0]
    rows = []
    previous = None
    for spw in (6, 12, 24, 48, 96):
        got = simulate(theta, replace(cfg, steps_per_week=spw))[0]
        rel = np.abs(got - reference).max() / np.abs(reference).max()
        rows.append((spw, rel, previous / rel if previous else np.nan))
        previous = rel
    return rows
