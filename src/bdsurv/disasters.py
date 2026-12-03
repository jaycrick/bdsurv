r"""Disasters: fixed times at which every individual alive dies with a probability.

A disaster at time $t_d$ with probability $p_d$ kills each individual alive at
$t_d$ independently with probability $p_d$ (a binomial catastrophe, the mass
extinction event of Stadler (2011); see ``docs/references.md``).
For one individual it is an atom of mass $-\ln(1 - p_d)$ in the cumulative death
hazard, so the lifespan of an individual born at $b$ has survival function

$$
\Pr(L > t - b) = e^{-M(b, t)} \prod_{b < t_d \le t} (1 - p_d).
$$

For a population it is **not** an atom in the total hazard: all individuals alive
die independently at the same instant (``docs/disasters.md``).
The forward simulator, the contour walker and the lifespan-at-birth simulator
accept disasters, as does :func:`bdsurv.log_survival_probability`;
the rare-event methods (splitting, era conditioning and the population- and
age-conditioned contours) do not.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

__all__ = ["Disasters"]


@dataclass(frozen=True)
class Disasters:
    r"""Disaster times and the probability that each kills an individual alive.

    Parameters
    ----------
    times
        Disaster times, strictly increasing, finite and positive.
    probabilities
        Probability $p_d \in [0, 1)$ that the disaster at the same position
        kills each individual alive at that time.

    Raises
    ------
    ValueError
        If the lengths differ, a time is not finite and positive, the times are
        not strictly increasing, or a probability is outside ``[0, 1)``.

    Examples
    --------
    >>> Disasters.at(5.0, 0.1)
    Disasters(times=(5.0,), probabilities=(0.1,))

    """

    times: tuple[float, ...]
    probabilities: tuple[float, ...]

    def __post_init__(self) -> None:
        """Coerce the fields to tuples of floats and validate them."""
        times = tuple(float(t) for t in np.atleast_1d(np.asarray(self.times)))
        probs = tuple(float(p) for p in np.atleast_1d(np.asarray(self.probabilities)))
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "probabilities", probs)
        if len(times) != len(probs):
            msg = "times and probabilities must have the same length"
            raise ValueError(msg)
        if any(not (math.isfinite(t) and t > 0.0) for t in times):
            msg = f"disaster times must be finite and positive, got {times}"
            raise ValueError(msg)
        if any(b <= a for a, b in pairwise(times)):
            msg = f"disaster times must be strictly increasing, got {times}"
            raise ValueError(msg)
        if any(not (0.0 <= p < 1.0) for p in probs):
            msg = f"disaster probabilities must lie in [0, 1), got {probs}"
            raise ValueError(msg)

    @classmethod
    def at(
        cls, times: float | Sequence[float], probabilities: float | Sequence[float]
    ) -> Disasters:
        """Return the disasters at ``times`` with the given ``probabilities``."""
        return cls(
            tuple(np.atleast_1d(np.asarray(times, dtype=float)).tolist()),
            tuple(np.atleast_1d(np.asarray(probabilities, dtype=float)).tolist()),
        )

    def __len__(self) -> int:
        """Return the number of disasters."""
        return len(self.times)

    def __iter__(self) -> Iterator[tuple[float, float]]:
        """Iterate over ``(time, probability)`` pairs in time order."""
        return iter(zip(self.times, self.probabilities, strict=True))

    def between(self, start: float, end: float) -> Iterator[tuple[float, float]]:
        """Iterate over the disasters with ``start < time < end``, in time order."""
        return ((t, p) for t, p in self if start < t < end)

    def log_survival_between(self, start: float, end: float) -> float:
        r"""Return $\sum \ln(1 - p_d)$ over the disasters in ``(start, end]``."""
        return sum(math.log1p(-p) for t, p in self if start < t <= end)

    def check_before(self, terminal_time: float) -> None:
        """Raise ``ValueError`` unless every disaster is before ``terminal_time``.

        Raises
        ------
        ValueError
            If a disaster time is at or after ``terminal_time``.

        """
        if self.times and self.times[-1] >= terminal_time:
            msg = (
                f"disaster times must be before the terminal time {terminal_time}, "
                f"got {self.times}"
            )
            raise ValueError(msg)


def resolve_disasters(disasters: object, terminal_time: float) -> Disasters | None:
    """Return ``disasters`` checked against ``terminal_time``, or ``None`` if empty.

    Raises
    ------
    TypeError
        If ``disasters`` is neither ``None`` nor a :class:`Disasters`.
    ValueError
        If a disaster time is at or after ``terminal_time``.

    """
    if disasters is None:
        return None
    if not isinstance(disasters, Disasters):
        msg = f"disasters must be a Disasters or None, got {type(disasters).__name__}"
        raise TypeError(msg)
    disasters.check_before(terminal_time)
    return disasters if len(disasters) else None
