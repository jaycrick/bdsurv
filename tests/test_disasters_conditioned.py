"""Test disasters in splitting, the conditioned contours and era conditioning."""

import itertools
import math

import numpy as np
import pytest
from scipy import integrate, stats

from bdsurv import (
    Disasters,
    PiecewiseConstant,
    SplittingConfig,
    build_target_ranges,
    compute_level_replicates,
    log_mean_cumulative_individuals,
    log_mean_cumulative_individuals_curve,
    log_survival_probability,
    sample_conditioned_survival_process,
    select_level_times_for_band,
    simulate_contour_given_ages,
    simulate_contour_given_population,
    simulate_contour_given_survival,
    simulate_survival_splitting,
)
from bdsurv._forward import ForwardState, build_dynamics
from bdsurv._seeding import root_rng
from bdsurv.contour_conditioned import _log_spine_weights
from bdsurv.rates import resolve_rates
from bdsurv.splitting import _advance_particle, _ParticleState

T = 8.0
TWO = Disasters.at([3.0, 6.0], [0.3, 0.6])
STEEP = Disasters.at([1.0, 5.0], [0.95, 0.5])


def _pulse_rates(
    lam: float, mu: float, disasters: Disasters, eps: float
) -> tuple[PiecewiseConstant, PiecewiseConstant]:
    """Return rates with each disaster replaced by a death pulse of width ``eps``."""
    times: list[float] = []
    deaths: list[float] = []
    for t_d, p_d in disasters:
        times += [t_d, t_d + eps]
        deaths += [mu, mu - math.log1p(-p_d) / eps]
    times.append(T)
    deaths.append(mu)
    ends = np.array(times)
    return (
        PiecewiseConstant(values=np.full(ends.size, lam), epoch_end_times=ends),
        PiecewiseConstant(values=np.array(deaths), epoch_end_times=ends),
    )


def _alive_ages(records: object) -> tuple[np.ndarray, np.ndarray]:
    """Return the (spine, non-spine) ages at ``T`` of a records table."""
    alive = records[records["survived"]]  # type: ignore[index]
    born = T - alive["creation_time"].to_numpy(np.float64)
    spine = alive["is_spine"].to_numpy(bool)
    return born[spine], born[~spine]


def _survivor_mean(lam: float, mu: float, disasters: Disasters, a: float, b: float):
    """Return E[# born in (a, b] (root if a < 0) alive at T], unconditioned."""

    def log_theta_between(s: float, e: float) -> float:
        return disasters.log_survival_between(s, e)

    def growth(s: float) -> float:
        return (lam - mu) * s + log_theta_between(-1.0, s)

    def survive(s: float) -> float:
        # A lifespan from s reaches T: no death and no disaster kill in (s, T).
        return math.exp(-mu * (T - s) + log_theta_between(s, T))

    points = [t for t in disasters.times if max(a, 0.0) < t < b]
    lo = max(a, 0.0)
    value, _ = integrate.quad(
        lambda s: lam * math.exp(growth(s)) * survive(s), lo, b, points=points or None
    )
    return value + (survive(0.0) if a < 0.0 else 0.0)


class TestDisastersConditioned:
    """Test the conditioned simulators and their helpers with disasters."""

    def test_levels_contain_disasters_without_clustering(self) -> None:
        lam, mu = 0.8, 1.0
        levels = select_level_times_for_band(
            birth_rate=lam, death_rate=mu, terminal_time=T, disasters=STEEP
        )
        assert {1.0, 5.0} <= set(levels.tolist())
        gaps = np.diff(levels)
        assert gaps.min() > 0.1
        # Every interval meets the lower band up to its left limit.
        for lo, hi in itertools.pairwise(levels):
            before = (
                Disasters.at(
                    [t for t in STEEP.times if t < hi],
                    [p for t, p in STEEP if t < hi],
                )
                if any(t < hi for t in STEEP.times)
                else None
            )
            left = log_survival_probability(lam, mu, hi, T, disasters=before)
            start = log_survival_probability(lam, mu, lo, T, disasters=STEEP)
            assert left - start >= -2.0 - 1e-9

    def test_levels_without_disasters_unchanged(self) -> None:
        plain = select_level_times_for_band(
            birth_rate=0.8, death_rate=1.0, terminal_time=T
        )
        none = select_level_times_for_band(
            birth_rate=0.8, death_rate=1.0, terminal_time=T, disasters=None
        )
        np.testing.assert_array_equal(plain, none)

    def test_replicates_use_survival_with_disasters(self) -> None:
        levels = [0.0, 1.0, 4.0, 5.0, T]
        reps = compute_level_replicates(
            birth_rate=0.8,
            death_rate=1.0,
            level_times=levels,
            terminal_time=T,
            disasters=STEEP,
        )
        log_cumulative = 0.0
        for i, t in enumerate(levels[1:]):
            needed = -(
                log_survival_probability(0.8, 1.0, t, T, disasters=STEEP)
                + log_cumulative
            )
            expected = max(2, math.ceil(math.exp(needed) - 1e-9))
            assert reps[i] == expected
            log_cumulative += math.log(expected)

    def test_level_at_disaster_kills_once_and_is_traced(self) -> None:
        birth, death, horizon = resolve_rates(1e-12, 1e-12, T)
        dynamics = build_dynamics(birth, death, horizon)
        n = 200
        forward = ForwardState(
            alive_ids=list(range(n)),
            creation_time=[0.0] * n,
            parent_id=[None, *[0] * (n - 1)],
            death_time=[None] * n,
        )
        particle = _ParticleState(
            particle_id=0,
            forward=forward,
            trace_times=[0.0],
            trace_populations=[200],
            rng=root_rng(3, "dynamics"),
        )
        disasters = Disasters.at(2.0, 0.5)
        _advance_particle(particle, dynamics, 2.0, disasters)
        after = len(particle.forward.alive_ids)
        assert 50 < after < 150
        assert particle.trace_times[-1] == 2.0
        assert particle.trace_populations[-1] == after
        _advance_particle(particle, dynamics, 4.0, disasters)
        assert len(particle.forward.alive_ids) == after

    @pytest.mark.slow
    def test_splitting_conditioned_size_matches_theory(self) -> None:
        lam, mu = 0.8, 1.0
        # Given survival Z_T is geometric with mean e^Gamma (1 + I).
        log_s = log_survival_probability(lam, mu, T, T, disasters=STEEP)
        gamma = (lam - mu) * T + sum(math.log1p(-p) for p in STEEP.probabilities)
        mean = math.exp(gamma - log_s)
        sizes = []
        for seed in range(400):
            result = simulate_survival_splitting(
                SplittingConfig(
                    birth_rate=lam,
                    death_rate=mu,
                    terminal_time=T,
                    n_particles=300,
                    random_seed=seed,
                    n_conditioned_trajectories=1,
                    max_restarts=1000,
                    disasters=STEEP,
                )
            )
            tree = result.conditioned_trajectories[0].process
            sizes.append(int(tree.records["survived"].sum()))
        z = np.asarray(sizes)
        assert abs(z.mean() - mean) < 4 * z.std() / math.sqrt(z.size)
        pi = 1.0 / mean
        assert abs(np.mean(z == 1) - pi) < 4 * math.sqrt(pi * (1 - pi) / z.size)

    def test_spine_weights_pulse_limit(self) -> None:
        lam, mu = 1.0, 0.5
        ages = [0.5, 1.5, 2.5, 4.0, 5.5, 7.5]
        birth, death, horizon = resolve_rates(lam, mu, T)
        exact = _log_spine_weights(birth, death, horizon, ages, TWO)
        for eps, tol in ((1e-3, 1e-3), (1e-5, 1e-5)):
            pb, pd = _pulse_rates(lam, mu, TWO, eps)
            rb, rd, rh = resolve_rates(pb, pd, None)
            pulse = _log_spine_weights(rb, rd, rh, ages)
            np.testing.assert_allclose(pulse, exact, atol=tol)

    def test_given_ages_honours_disasters(self) -> None:
        ages = [0.5, 2.0, 4.5, 7.0]
        tree = simulate_contour_given_ages(1.0, 0.5, ages, T, 5, disasters=TWO)
        spine, rest = _alive_ages(tree.records)
        np.testing.assert_allclose(
            np.sort(np.concatenate([spine, rest])), ages, atol=1e-9
        )

    def test_no_disasters_draw_as_before(self) -> None:
        for disasters in (None, Disasters.at(3.0, 0.0)):
            a = simulate_contour_given_population(
                1.0, 0.5, 4, T, 7, disasters=disasters
            )
            b = simulate_contour_given_population(1.0, 0.5, 4, T, 7)
            assert a.records.equals(b.records)

    @pytest.mark.slow
    def test_population_contour_directions_agree(self) -> None:
        # Pieces walked from T and reversed give the same law as pieces walked
        # from 0, with the stop-at-t_d rule on every upward jump.
        samples = {}
        for offset, direction in enumerate(("top", "bottom")):
            spine_ages, other_ages = [], []
            # Separate seeds: with a shared seed the T-to-T excursions, drawn
            # first, would be identical in both directions.
            for seed in range(offset * 10_000, offset * 10_000 + 1500):
                tree = simulate_contour_given_population(
                    1.0, 0.5, 3, T, seed, direction=direction, disasters=TWO
                )
                spine, rest = _alive_ages(tree.records)
                spine_ages.extend(spine.tolist())
                other_ages.extend(rest.tolist())
            samples[direction] = (np.asarray(spine_ages), np.asarray(other_ages))
        for k in range(2):
            result = stats.ks_2samp(samples["top"][k], samples["bottom"][k])
            assert float(result.pvalue) > 1e-3  # pyright: ignore[reportAttributeAccessIssue]

    def test_survival_contour_with_only_disaster_deaths(self) -> None:
        tree = simulate_contour_given_survival(1.0, 0.0, T, 2, disasters=TWO)
        dead = tree.records[~tree.records["survived"]]
        assert set(dead["death_time"].round(12)) <= set(TWO.times)

    def test_mean_born_pulse_limit_and_curve(self) -> None:
        lam, mu = 1.0, 0.5
        exact = log_mean_cumulative_individuals(lam, mu, T, T, disasters=TWO)
        pb, pd = _pulse_rates(lam, mu, TWO, 1e-6)
        assert abs(log_mean_cumulative_individuals(pb, pd, T) - exact) < 1e-5
        times = [1.0, 3.0, 5.0, 8.0, 3.0]
        curve = log_mean_cumulative_individuals_curve(lam, mu, times, T, disasters=TWO)
        scalar = [
            log_mean_cumulative_individuals(lam, mu, t, T, disasters=TWO) for t in times
        ]
        np.testing.assert_allclose(curve, scalar, atol=1e-12)
        assert log_mean_cumulative_individuals(
            lam, mu, 2.0, T, disasters=TWO
        ) == log_mean_cumulative_individuals(lam, mu, 2.0, T)

    def test_era_conditioning_zero_probability_draws_as_before(self) -> None:
        kwargs = {
            "n_samples": 3,
            "split_factor": 1,
            "n_initial": 3,
            "random_seed": 11,
        }
        ranges = build_target_ranges([0, 0], tolerance=10**6)
        plain = sample_conditioned_survival_process(
            [1.0, 1.0], [0.5, 0.5], [3.0, T], ranges, **kwargs
        )
        zero = sample_conditioned_survival_process(
            [1.0, 1.0],
            [0.5, 0.5],
            [3.0, T],
            ranges,
            disasters=Disasters.at(5.0, 0.0),
            **kwargs,
        )
        for a, b in zip(plain.samples, zero.samples, strict=True):
            np.testing.assert_array_equal(a.per_era_survivors, b.per_era_survivors)

    @pytest.mark.slow
    def test_era_conditioning_survivor_means(self) -> None:
        # With unbounded target ranges the sampler is the unconditioned
        # lifespan simulator, so the per-era survivor means follow theory.
        lam, mu, ends = 1.0, 0.5, [3.0, T]
        n = 3000
        ranges = build_target_ranges([0, 0], tolerance=10**6)
        result = sample_conditioned_survival_process(
            [lam, lam],
            [mu, mu],
            ends,
            ranges,
            n_samples=n,
            split_factor=1,
            n_initial=n,
            random_seed=4,
            disasters=TWO,
            # n_initial buffers of max_population slots each: the 200_000
            # default allocated ~3.4 GB here (3000 x 200_000 slots) and killed the CI runner.
            max_population=1024,
        )
        survivors = np.array([s.per_era_survivors for s in result.samples])
        expected = [
            _survivor_mean(lam, mu, TWO, -1.0, 3.0),
            _survivor_mean(lam, mu, TWO, 3.0, T),
        ]
        for k in range(2):
            se = survivors[:, k].std() / math.sqrt(n)
            assert abs(survivors[:, k].mean() - expected[k]) < 4 * se
