"""Test disasters in the forward, contour and lifespan simulators and survival."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bdsurv import (
    Disasters,
    PiecewiseConstant,
    log_survival_probability,
    simulate_birth_death,
    simulate_birth_death_lifespans,
    simulate_birth_death_lifespans_arrays,
    simulate_contour_given_survival,
)
from bdsurv._forward import ForwardState, apply_disaster
from bdsurv._seeding import jax_key, root_rng
from bdsurv.contour import Walker
from bdsurv.lifespans import _run, sample_piecewise_exponential_death_time
from bdsurv.rates import resolve_rates

LAM, MU, T = 1.0, 0.5, 6.0
TWO = Disasters.at([2.0, 4.0], [0.5, 0.3])


def _mean_size(lam: float, mu: float, disasters: Disasters) -> float:
    """Return E[Z_T] = exp(Gamma(T)), the atoms included."""
    log_theta = sum(math.log1p(-p) for p in disasters.probabilities)
    return math.exp((lam - mu) * T + log_theta)


class _UniformRng:
    """Return the scripted uniforms; exponentials are fixed."""

    def __init__(self, uniforms: list[float]) -> None:
        self.uniforms = list(uniforms)

    def random(self) -> float:
        return self.uniforms.pop(0)

    def exponential(self) -> float:
        return 10.0


class TestDisasters:
    """Test the Disasters type, the kernels and the simulators with disasters."""

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            Disasters((1.0, 2.0), (0.1,))
        with pytest.raises(ValueError, match="strictly increasing"):
            Disasters.at([2.0, 1.0], [0.1, 0.1])
        with pytest.raises(ValueError, match="finite and positive"):
            Disasters.at(0.0, 0.1)
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            Disasters.at(1.0, 1.0)
        with pytest.raises(ValueError, match="before the terminal time"):
            simulate_birth_death(LAM, MU, T, disasters=Disasters.at(T, 0.1))

    def test_between_and_log_survival(self) -> None:
        assert list(TWO.between(2.0, 5.0)) == [(4.0, 0.3)]
        assert TWO.log_survival_between(0.0, 4.0) == pytest.approx(
            math.log(0.5) + math.log(0.7)
        )

    def test_apply_disaster_kills_and_keeps_order(self) -> None:
        state = ForwardState.root()
        state.alive_ids = [0, 1, 2, 3]
        state.creation_time = [0.0] * 4
        state.parent_id = [None, 0, 0, 0]
        state.death_time = [None] * 4
        state.current_time = 1.5

        class _Rng:
            def random(self, n: int) -> np.ndarray:
                return np.array([0.9, 0.1, 0.9, 0.1])[:n]

        apply_disaster(state, 0.5, _Rng())  # type: ignore[arg-type]
        assert state.alive_ids == [0, 2]
        assert state.death_time == [None, 1.5, None, 1.5]

    def test_contour_up_stops_at_first_killing_disaster(self) -> None:
        birth, death, horizon = resolve_rates(LAM, 0.01, T)
        walker = Walker(birth, death, horizon, _UniformRng([0.9, 0.1]), TWO)  # type: ignore[arg-type]
        # The exponential draw of 10 at rate 0.01 passes T: capped at T, then
        # the disaster at 2 spares (0.9 >= 0.5) and the one at 4 kills.
        assert walker.up(1.0) == 4.0

    def test_lifespan_sampler_atom(self) -> None:
        # With no continuous hazard the lifespan ends at a disaster or survives.
        times = jnp.array([2.0, 4.0])
        probs = jnp.array([0.5, 0.3])
        keys = jax.random.split(jax_key(root_rng(0, "seeding")), 4000)
        draws = np.asarray(
            jax.vmap(
                lambda k: sample_piecewise_exponential_death_time(
                    jnp.float64(1.0),
                    jnp.array([0.0]),
                    jnp.array([T]),
                    jnp.float64(T),
                    k,
                    times,
                    probs,
                )
            )(keys)
        )
        assert set(np.unique(draws).tolist()) <= {2.0, 4.0, math.inf}
        assert np.mean(draws == 2.0) == pytest.approx(0.5, abs=0.04)
        assert np.mean(draws == 4.0) == pytest.approx(0.5 * 0.3, abs=0.03)

    def test_no_disasters_draw_as_before(self) -> None:
        empty = Disasters((), ())
        for simulate in (simulate_birth_death, simulate_contour_given_survival):
            a = simulate(LAM, MU, T, random_seed=3).records
            b = simulate(LAM, MU, T, random_seed=3, disasters=None).records
            c = simulate(LAM, MU, T, random_seed=3, disasters=empty).records
            assert a.equals(b)
            assert a.equals(c)
        a = simulate_birth_death_lifespans(LAM, MU, T, random_seed=3).records
        b = simulate_birth_death_lifespans(
            LAM, MU, T, random_seed=3, disasters=None
        ).records
        assert a.equals(b)

    def test_lifespan_count_alive_after_simultaneous_deaths(self) -> None:
        # A disaster kills many at one time; the count alive must stay exact.
        times = np.array([T])
        disasters = Disasters.at([2.0, 3.0], [0.6, 0.4])
        for seed in range(5):
            state = _run(
                np.array([1.2]),
                np.array([0.3]),
                times,
                jax_key(root_rng(seed, "seeding")),
                5000,
                caller="test",
                disasters=disasters,
            )
            n = int(state.n_born)
            assert int(state.n_alive) == int(
                np.sum(np.asarray(state.death_time_buf[:n]) > T)
            )

    def test_survival_probability_pure_disasters(self) -> None:
        log_p = log_survival_probability(0.0, 0.0, T, T, disasters=TWO)
        assert math.exp(log_p) == pytest.approx(0.5 * 0.7, rel=1e-12)
        # Only the disasters at or before t count.
        log_p = log_survival_probability(0.0, 0.0, 3.0, T, disasters=TWO)
        assert math.exp(log_p) == pytest.approx(0.5, rel=1e-12)

    def test_survival_probability_zero_probability_is_none(self) -> None:
        zero = Disasters.at([2.0, 4.0], [0.0, 0.0])
        assert log_survival_probability(LAM, MU, T, T, disasters=zero) == pytest.approx(
            log_survival_probability(LAM, MU, T, T), rel=1e-10
        )

    def test_survival_probability_matches_narrow_pulse(self) -> None:
        # A disaster is the limit of a death-rate pulse m / eps on a width eps.
        eps = 1e-6
        m = -math.log1p(-0.4)
        death = PiecewiseConstant([MU, MU + m / eps, MU], [3.0, 3.0 + eps, T])
        birth = PiecewiseConstant([LAM, LAM, LAM], [3.0, 3.0 + eps, T])
        pulse = log_survival_probability(birth, death, T)
        atom = log_survival_probability(LAM, MU, T, T, disasters=Disasters.at(3.0, 0.4))
        assert atom == pytest.approx(pulse, abs=1e-5)

    @pytest.mark.slow
    def test_simulators_agree_with_theory(self) -> None:
        n = 3000
        p_theory = math.exp(log_survival_probability(LAM, MU, T, T, disasters=TWO))
        se = math.sqrt(p_theory * (1 - p_theory) / n)
        forward = np.array(
            [
                int(
                    simulate_birth_death(
                        LAM, MU, T, random_seed=s, disasters=TWO
                    ).records.survived.sum()
                )
                for s in range(n)
            ]
        )
        lifespans = np.array(
            [
                int(
                    simulate_birth_death_lifespans_arrays(
                        LAM, MU, T, random_seed=s, disasters=TWO
                    ).survived.sum()
                )
                for s in range(n)
            ]
        )
        for z in (forward, lifespans):
            assert abs(np.mean(z > 0) - p_theory) < 4 * se
            mean = _mean_size(LAM, MU, TWO)
            assert abs(z.mean() - mean) < 4 * z.std() / math.sqrt(n)
        contour = np.array(
            [
                int(
                    simulate_contour_given_survival(
                        LAM, MU, T, random_seed=s, disasters=TWO
                    ).records.survived.sum()
                )
                for s in range(1500)
            ]
        )
        conditional_mean = _mean_size(LAM, MU, TWO) / p_theory
        assert abs(contour.mean() - conditional_mean) < 4 * contour.std() / math.sqrt(
            1500
        )
