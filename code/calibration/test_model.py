"""Checks that must pass before `model.py` is used for anything.

These are correctness tests on the implementation. They say nothing about what
the new calibration will produce: they only establish that this code, given the
model, the data, the observation map and the error function that Adenane et al.
(2024) used, returns the number they published. Nothing here is a prior, an
expectation or a starting point for the calibration.

Run:  python3 test_model.py
"""

import numpy as np

from model import Config, rmse, simulate, verify_step_size

#: Population used by the published fits. Its provenance was never stated, so it
#: exists only here, to reproduce them; N_CVA is the traceable figure.
N_CVA_SUPERSEDED = 4_950_738.0


#: Adenane et al. (2024), Table 2, SLIR column. Published error: 338.497.
#: Order follows model.parameter_names('full'): core, baseline, scale, so the
#: baseline `a` comes before the reporting fraction `p`.
ADENANE_TABLE2 = np.array([11.19, 9.24, 6.45, 3_312_577.0, 9.0, 1.0,
                           263.004, 0.0579])
ADENANE_TABLE2_ERROR = 338.497


#: The configuration Adenane et al. (2024) actually fitted. It exists only here,
#: to reproduce them; it is not a configuration this work uses.
PUBLISHED = Config(parametrisation='full', observation='instant',
                   vital_dynamics=True, units='people', series='superseded',
                   population=N_CVA_SUPERSEDED, integrator='lsoda')


def _report(label, ok, detail):
    print(f"  [{'OK  ' if ok else 'FALLA'}] {label}\n         {detail}")
    return ok


def self_test() -> bool:
    """Checks that must pass before this module is used for anything."""
    print("\nmodel.py -- comprobaciones\n" + "-" * 66)
    passed = []

    # 1. The published configuration reproduces the published error. Table 2
    #    prints its parameters to four significant figures, so the tabulated
    #    values alone land a couple of per cent off the published optimum; the
    #    real test is that refining them recovers it.
    from scipy.optimize import minimize
    err_tabulated = float(rmse(ADENANE_TABLE2, PUBLISHED)[0])
    free = [3, 4, 6, 7]                     # S0, L0, a, p; beta, eps, gam held

    def objective(x):
        theta = ADENANE_TABLE2.copy()
        theta[free] = np.abs(x)
        return float(rmse(theta, PUBLISHED)[0])

    refined = minimize(objective, ADENANE_TABLE2[free], method='Nelder-Mead',
                       options={'xatol': 1e-4, 'fatol': 1e-6, 'maxiter': 4000})
    passed.append(_report(
        "reproduce Adenane et al. (2024), Tabla 2",
        abs(refined.fun - ADENANE_TABLE2_ERROR) / ADENANE_TABLE2_ERROR < 1e-3,
        f"con los parametros tabulados {err_tabulated:.2f}; refinando "
        f"(S0, L0, p, a) baja a {refined.fun:.3f} frente a "
        f"{ADENANE_TABLE2_ERROR:.3f} publicado, "
        f"S(0) = {abs(refined.x[0]):,.0f} frente a {ADENANE_TABLE2[3]:,.0f}"))

    # 2. The reduced parametrisation reproduces the full one.
    beta, eps, gam, s_init, l_init, i_init, a, p = ADENANE_TABLE2
    s0 = s_init / N_CVA_SUPERSEDED
    reduced_theta = np.array([beta * s0 / gam, eps, gam,
                              l_init / s_init, i_init / s_init, a, p * s_init])
    cfg_full = Config(parametrisation='full', observation='integral',
                      vital_dynamics=False, units='people',
                      series='superseded', population=N_CVA_SUPERSEDED)
    cfg_red = Config(parametrisation='reduced', observation='integral',
                     units='people', series='superseded',
                     population=N_CVA_SUPERSEDED)
    gap = np.abs(simulate(ADENANE_TABLE2, cfg_full)[0]
                 - simulate(reduced_theta, cfg_red)[0]).max()
    passed.append(_report(
        "el modelo reducido de 7 reproduce el completo de 8",
        gap < 1e-6,
        f"desviacion maxima {gap:.2e} casos"))

    # 3. The scaling symmetry is exact with no vital dynamics.
    errors = []
    for alpha in (0.55, 0.8, 1.0, 1.3):
        scaled = ADENANE_TABLE2.copy()
        scaled[0] /= alpha                        # beta
        scaled[3:6] *= alpha                      # S0, L0, I0
        scaled[7] /= alpha                        # p
        errors.append(float(rmse(scaled, cfg_full)[0]))
    spread = max(errors) - min(errors)
    passed.append(_report(
        "la simetria de escala es exacta con lambda = 0",
        spread < 1e-6,
        f"dispersion del error sobre la orbita {spread:.2e} "
        f"(alpha de 0,55 a 1,3)"))

    # 4. Fixed step against the adaptive reference.
    rows = verify_step_size(reduced_theta, cfg_red)
    rel48 = [r for spw, r, _ in rows if spw == 48][0]
    # Estimate the order in the asymptotic window: the 6->12 refinement is
    # still pre-asymptotic, and by 96 steps/week the difference has saturated
    # at the reference solver's own tolerance. That leaves 12->24 and 24->48,
    # which are the ratios recorded at spw = 24 and 48.
    order = np.nanmean([np.log2(f) for spw, _, f in rows
                        if spw in (24, 48) and np.isfinite(f)])
    passed.append(_report(
        "RK4 de paso fijo frente a LSODA rtol=1e-13",
        rel48 < 1e-7 and 3.5 < order < 4.5,
        f"error relativo con 48 pasos/semana {rel48:.2e}, "
        f"orden de convergencia medido {order:.2f} sobre 12->24->48 pasos"))

    # 5. The batch gives the same answer as one at a time.
    batch = np.repeat(reduced_theta[None, :], 4, axis=0)
    batch[:, 0] *= np.array([0.9, 1.0, 1.1, 1.2])
    one_by_one = np.array([rmse(batch[k], cfg_red)[0] for k in range(4)])
    together = rmse(batch, cfg_red)
    passed.append(_report(
        "el lote vectorizado coincide con la evaluacion individual",
        np.abs(one_by_one - together).max() < 1e-10,
        f"desviacion maxima {np.abs(one_by_one - together).max():.2e}"))

    # 6. Throughput, so the calibration budget can be set from a real number.
    import time
    batch = np.repeat(reduced_theta[None, :], 2000, axis=0)
    batch[:, 0] *= np.linspace(0.8, 1.2, 2000)
    rmse(batch[:10], cfg_red)
    t0 = time.perf_counter()
    rmse(batch, cfg_red)
    per = (time.perf_counter() - t0) / len(batch)
    passed.append(_report(
        "rendimiento del lote vectorizado",
        per < 5e-4,
        f"{1e6*per:.0f} us por evaluacion y nucleo "
        f"({1/per:,.0f}/s en un nucleo, {128/per:,.0f}/s en 128)"))

    print("-" * 66)
    print(f"  {sum(passed)}/{len(passed)} comprobaciones superadas\n")
    return all(passed)


if __name__ == '__main__':
    raise SystemExit(0 if self_test() else 1)
