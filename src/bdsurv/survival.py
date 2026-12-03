"""Survival probability and mean number born of a birth-death process.

Both start from one individual.
The survival probability is $1 / (1 + I(t))$ (Kendall (1948); see
``docs/references.md``).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from bdsurv._hazard import cumulative, log_integral, log_integral_curve
from bdsurv._hazard import (
    log_mean_cumulative_individuals as _log_mean_cumulative_individuals,
)
from bdsurv._hazard import (
    log_mean_cumulative_individuals_curve as _log_mean_cumulative_individuals_curve,
)
from bdsurv._hazard import log_survival_probability as _log_survival_probability
from bdsurv.disasters import Disasters, resolve_disasters
from bdsurv.rates import RateInput, ResolvedRate, resolve_rates

__all__ = [
    "log_mean_cumulative_individuals",
    "log_mean_cumulative_individuals_curve",
    "log_survival_probability",
]


def _log_scaled_integral_curve(  # internal helper
    weight: ResolvedRate,
    birth: ResolvedRate,
    death: ResolvedRate,
    times: NDArray[np.float64],
    disasters: Disasters,
    *,
    sign: float,
) -> NDArray[np.float64]:
    r"""Return $\ln \int_0^t w e^{\mathrm{sign}\,\Gamma}$ with disaster steps.

    Here $\Gamma = \Gamma_c + \sum_{t_k \le s} \ln\theta_k$, $\theta_k = 1 - p_k$,
    with $\Gamma_c$ the continuous part.
    For ``weight=death`` and ``sign=-1`` (the extinction odds $I$) the atom of
    $\mu$ at each $t_k$ adds $(p_k / \theta_k) e^{-\Gamma(t_k^-)}$
    (``docs/disasters.md``, section "Survival probability"); for ``sign=+1``
    there is no atom.
    ``times`` is sorted, unique and non-negative; each value includes the
    disasters at or before its time.
    """
    t_max = float(times[-1])
    hits = [(tk, pk) for tk, pk in disasters if tk <= t_max]
    edges = np.array(
        sorted({*(tk for tk, _ in hits), *times.tolist()}), dtype=np.float64
    )
    log_cont = log_integral_curve(weight, birth, death, edges, sign=sign)
    hit_times = dict(hits)
    wanted = set(times.tolist())
    values: dict[float, float] = {}
    total = -np.inf
    log_scale = 0.0  # sign * sum of log(theta) over the disasters passed so far
    previous = -np.inf
    with_atoms = sign < 0.0
    for edge, log_cum in zip(edges.tolist(), log_cont.tolist(), strict=True):
        # The continuous integral over (previous edge, edge], scaled.
        if log_cum > previous:
            piece = log_cum + math.log1p(-math.exp(previous - log_cum))
            total = float(np.logaddexp(total, log_scale + piece))
        previous = log_cum
        p_k = hit_times.get(edge, 0.0)
        if p_k > 0.0:
            if with_atoms:
                gamma_c = float(cumulative(birth, edge)) - float(
                    cumulative(death, edge)
                )
                atom = log_scale + math.log(p_k) - math.log1p(-p_k) - gamma_c
                total = float(np.logaddexp(total, atom))
            log_scale += sign * math.log1p(-p_k)
        if edge in wanted:
            values[edge] = total
    return np.array([values[t] for t in times.tolist()], dtype=np.float64)


def log_extinction_odds(
    birth: ResolvedRate,
    death: ResolvedRate,
    t: float,
    disasters: Disasters | None,
) -> float:
    r"""Return $\ln I(t)$, the extinction odds, with the disaster atoms up to ``t``.

    $I(t) = \int_0^t \mu e^{-\Gamma}$ plus $(p_k / \theta_k) e^{-\Gamma(t_k^-)}$ for
    each disaster $t_k \le t$ (``docs/disasters.md``); the survival probability
    to ``t`` from one individual is $1 / (1 + I(t))$.
    """
    if disasters is None or disasters.times[0] > t:
        return log_integral(death, birth, death, t, sign=-1.0)
    times = np.array([t], dtype=np.float64)
    return float(
        _log_scaled_integral_curve(death, birth, death, times, disasters, sign=-1.0)[0]
    )


def log_growth(
    birth: ResolvedRate,
    death: ResolvedRate,
    t: float,
    disasters: Disasters | None,
) -> float:
    r"""Return $\Gamma(t) = \Lambda(t) - M(t) + \sum_{t_k \le t} \ln(1 - p_k)$.

    $e^{\Gamma(t)}$ is the mean population at ``t`` from one individual.
    """
    gamma = float(cumulative(birth, t)) - float(cumulative(death, t))
    if disasters is not None:
        gamma += disasters.log_survival_between(-math.inf, t)
    return gamma


def log_survival_resolved(
    birth: ResolvedRate,
    death: ResolvedRate,
    t: float,
    disasters: Disasters | None,
) -> float:
    """Return ``log Pr(Z_t > 0)`` for resolved rates and checked disasters.

    Without a disaster at or before ``t`` this is the disaster-free formula,
    value for value.
    """
    if disasters is None or disasters.times[0] > t:
        return _log_survival_probability(birth, death, t)
    return -float(np.logaddexp(0.0, log_extinction_odds(birth, death, t, disasters)))


def _resolve(
    birth_rate: RateInput,
    death_rate: RateInput,
    t: float,
    terminal_time: float | None,
) -> tuple[ResolvedRate, ResolvedRate]:
    """Validate ``t`` and the rates and return the resolved rate objects."""
    if not (math.isfinite(t) and t >= 0.0):
        msg = f"t must be finite and non-negative, got {t}"
        raise ValueError(msg)
    if terminal_time is None and all(
        isinstance(rate, int | float) for rate in (birth_rate, death_rate)
    ):
        # With no horizon given, t = 0 only needs the rates to be valid.
        terminal_time = t if t > 0.0 else 1.0
    birth, death, horizon = resolve_rates(birth_rate, death_rate, terminal_time)
    if t > horizon:
        msg = f"t must lie in [0, T] with T = {horizon}, got {t}"
        raise ValueError(msg)
    return birth, death


def log_survival_probability(
    birth_rate: RateInput,
    death_rate: RateInput,
    t: float,
    terminal_time: float | None = None,
    *,
    disasters: Disasters | None = None,
) -> float:
    r"""Return the log of the probability that the process is not extinct at ``t``.

    The process starts from one individual at time 0, with per-individual birth
    rate $\lambda$ and death rate $\mu$.
    Its probability of survival to time $t$ is

    $$
    \Pr(Z_t > 0) = \frac{1}{1 + I(t)}, \quad
    I(t) = \int_0^t \mu(s) e^{-\Gamma(s)} ds, \quad
    \Gamma(s) = \int_0^s (\lambda - \mu).
    $$

    This is the survival probability of Kendall (1948); see
    ``docs/references.md``.
    Here $Z_t$ is the number of individuals alive at time $t$ and the formula is
    stated in ``docs/splitting.md``, section "Linear (time-varying) rates".

    For constant rates the integral is closed-form and the result is stable for
    large ``t``; otherwise it is evaluated by panelled Gauss-Legendre quadrature
    in log space.
    The probability of extinction by ``t`` is ``-math.expm1(result)``.

    With disasters, those at times $t_k \le t$ are included: each multiplies
    $e^{-\Gamma}$ after it by $1 / (1 - p_k)$ and adds
    $p_k / (1 - p_k) \, e^{-\Gamma(t_k^-)}$ to $I$ (``docs/disasters.md``).

    Parameters
    ----------
    birth_rate, death_rate
        Per-individual rates, each a float (constant on ``[0, T]``) or a
        rate-like (:class:`~bdsurv.rates.PiecewiseConstant`,
        :class:`~bdsurv.rates.PiecewiseLinear` or any object with the same
        attributes), finite and non-negative (zero is allowed).
        Rate-likes must have a common end time ``T``.
    t
        Time at which survival is evaluated, with ``0 <= t <= T``.
    terminal_time
        The horizon ``T``.
        When both rates are floats it defaults to ``t``; otherwise it must be
        ``None`` or equal to the end time of the rate-likes.
    disasters
        Disasters strictly before ``T``, or ``None``.

    Returns
    -------
    float
        ``log Pr(Z_t > 0)``, at most 0.

    Raises
    ------
    ValueError
        If a rate is invalid, the rate-likes differ in end time, ``terminal_time``
        is invalid or does not match the rates, ``t`` is negative, not finite
        or beyond ``T``, or a disaster is at or after ``T``.

    """
    birth, death = _resolve(birth_rate, death_rate, t, terminal_time)
    return log_survival_resolved(
        birth, death, t, _resolve_for(disasters, terminal_time)
    )


def log_mean_cumulative_individuals(
    birth_rate: RateInput,
    death_rate: RateInput,
    t: float,
    terminal_time: float | None = None,
    *,
    disasters: Disasters | None = None,
) -> float:
    r"""Return the log of the expected number of individuals ever born by ``t``.

    The process starts from one individual at time 0, with per-individual birth
    rate $\lambda$ and death rate $\mu$, and is not conditioned on survival.
    The count includes the root individual, and the expected value is

    $$
    1 + \int_0^t \lambda(s) e^{\Gamma(s)} ds, \quad
    \Gamma(s) = \int_0^s (\lambda - \mu).
    $$

    It is derived in ``docs/splitting.md``, section "Closed form and the mean
    number born".
    The integral is evaluated by panelled Gauss-Legendre quadrature in log space,
    so the result is stable for large ``t``.
    The expected number itself is ``math.exp(result)``.

    Parameters
    ----------
    birth_rate, death_rate
        Per-individual rates, each a float (constant on ``[0, T]``) or a
        rate-like (:class:`~bdsurv.rates.PiecewiseConstant`,
        :class:`~bdsurv.rates.PiecewiseLinear` or any object with the same
        attributes), finite and non-negative (zero is allowed).
        Rate-likes must have a common end time ``T``.
    t
        Time up to which births are counted, with ``0 <= t <= T``.
    terminal_time
        The horizon ``T``.
        When both rates are floats it defaults to ``t``; otherwise it must be
        ``None`` or equal to the end time of the rate-likes.
    disasters
        Disasters strictly before ``T``, or ``None``.
        Each one at or before ``t`` multiplies $e^{\Gamma}$ after it by
        $1 - p_k$ (``docs/disasters.md``).

    Returns
    -------
    float
        The log of the expected number of individuals ever born by ``t``, at
        least 0 (it is exactly 0 at ``t = 0`` or when the birth rate is zero).

    Raises
    ------
    ValueError
        If a rate is invalid, the rate-likes differ in end time, ``terminal_time``
        is invalid or does not match the rates, or ``t`` is negative, not finite
        or beyond ``T``.

    """
    birth, death = _resolve(birth_rate, death_rate, t, terminal_time)
    resolved = _resolve_for(disasters, terminal_time)
    if resolved is None or resolved.times[0] > t:
        return _log_mean_cumulative_individuals(birth, death, t)
    times = np.array([t], dtype=np.float64)
    log_int = _log_scaled_integral_curve(birth, birth, death, times, resolved, sign=1.0)
    return float(np.logaddexp(0.0, log_int[0]))


def log_mean_cumulative_individuals_curve(
    birth_rate: RateInput,
    death_rate: RateInput,
    times: ArrayLike,
    terminal_time: float | None = None,
    *,
    disasters: Disasters | None = None,
) -> NDArray[np.float64]:
    r"""Return :func:`log_mean_cumulative_individuals` at every time in ``times``.

    The process starts from one individual at time 0, with per-individual birth
    rate $\lambda$ and death rate $\mu$, and is not conditioned on survival.
    Element $i$ is the log of

    $$
    1 + \int_0^{t_i} \lambda(s) e^{\Gamma(s)} ds, \quad
    \Gamma(s) = \int_0^s (\lambda - \mu),
    $$

    derived in ``docs/splitting.md``, section "Closed form and the mean number
    born".
    The panels of the quadrature are built once over ``[0, max(times)]`` with
    every time an edge, so the whole curve costs about one scalar call at the
    largest time; each element agrees with the scalar function to rounding.

    Parameters
    ----------
    birth_rate, death_rate
        Per-individual rates, as in :func:`log_mean_cumulative_individuals`.
    times
        One-dimensional array-like of finite, non-negative times, each at most
        ``T``, in any order; duplicates are allowed.
    terminal_time
        The horizon ``T``.
        When both rates are floats it defaults to ``max(times)``; otherwise it
        must be ``None`` or equal to the end time of the rate-likes.
    disasters
        As in :func:`log_mean_cumulative_individuals`.

    Returns
    -------
    numpy.ndarray
        Float array aligned with ``times``; each entry is at least 0, and
        exactly 0 at ``t = 0`` or when the birth rate is zero.

    Raises
    ------
    ValueError
        If ``times`` is empty or not one-dimensional, any time is negative, not
        finite or beyond ``T``, a rate is invalid, the rate-likes differ in end
        time, or ``terminal_time`` is invalid or does not match the rates.

    """
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or t.size == 0:
        msg = f"times must be a non-empty 1-D array, got shape {t.shape}"
        raise ValueError(msg)
    if not np.isfinite(t).all() or (t < 0.0).any():
        msg = "times must be finite and non-negative (t must lie in [0, T])"
        raise ValueError(msg)
    birth, death = _resolve(birth_rate, death_rate, float(t.max()), terminal_time)
    unique, inverse = np.unique(t, return_inverse=True)
    resolved = _resolve_for(disasters, terminal_time)
    if resolved is None or resolved.times[0] > float(unique[-1]):
        curve = _log_mean_cumulative_individuals_curve(birth, death, unique)
    else:
        log_int = _log_scaled_integral_curve(
            birth, birth, death, unique, resolved, sign=1.0
        )
        curve = np.logaddexp(0.0, log_int)
    return curve[inverse]


def _resolve_for(disasters: object, terminal_time: float | None) -> Disasters | None:
    """Check ``disasters`` against ``terminal_time`` (any finite time when ``None``)."""
    if disasters is None:
        return None
    horizon = terminal_time if terminal_time is not None else math.inf
    return resolve_disasters(disasters, horizon)
