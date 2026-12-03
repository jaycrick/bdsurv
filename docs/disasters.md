# Disasters

## Overview

A disaster at time $t_d$ with probability $p_d$ kills each individual alive at $t_d$ independently with probability $p_d$.
It is the binomial catastrophe of the branching-process literature (Brockwell, Gani and Resnick 1982)
and the mass extinction event of Stadler (2011), whose sampling at past times it is.
Disasters are given as a `Disasters(times, probabilities)` object,
with times strictly increasing and strictly between 0 and the terminal time $T$,
and probabilities in $[0, 1)$.
A probability of 1 is excluded: it makes extinction certain.

Which simulators accept them:

| Function                                          | How                                                   |
| ------------------------------------------------- | ----------------------------------------------------- |
| `simulate_birth_death`                            | binomial kill at each $t_d$                           |
| `simulate_birth_death_lifespans(_arrays)`         | atom in each lifespan                                 |
| `simulate_contour_given_survival`                 | atom in each upward jump                              |
| `simulate_contour_given_population`, `_ages`      | atom in each upward jump; $I$ with atoms in the spine weights |
| `simulate_survival_splitting` (`SplittingConfig`) | binomial kill; levels at each $t_d$                   |
| `sample_conditioned_survival_process`, `_per_posterior` | atom in each lifespan                           |
| `log_survival_probability`, level and replicate helpers | the formula below                               |
| `log_mean_cumulative_individuals(_curve)`         | $e^{\Gamma}$ steps down by $\theta_d$                  |

With `disasters=None`, or a `Disasters` with no times, every simulator draws exactly as before.

## One individual: an atom in the death hazard

Let $\theta_d = 1 - p_d$ and $m_d = -\ln\theta_d$.
For one individual a disaster is an atom of mass $m_d$ in the cumulative death hazard.
The lifespan of an individual born at $b$ has survival function

$$
\Pr(L > t - b) = e^{-M(b, t)} \prod_{b < t_d \le t} \theta_d ,
$$

with $M(b, t) = \int_b^t \mu$ the continuous part.
Drawing $E \sim \mathrm{Exp}(1)$ and inverting the cumulative hazard with its jumps
gives the same law as drawing the continuous lifespan as usual
and then, for each disaster it passes in time order, killing it there with probability $p_d$:
given that $E$ has passed the hazard before $t_d$, the event $E \le H(t_d^-) + m_d$ has probability $1 - e^{-m_d} = p_d$,
and the excess over the jump is again $\mathrm{Exp}(1)$.
Both simulators below use the second form, so that a run without disasters keeps its draws.

## A population: not an atom in the total hazard

The forward simulator superposes the $n$ lifespans into one total death hazard $n\mu$.
An atom of mass $n m_d$ in that hazard would give **one** death at $t_d$ with probability $1 - \theta_d^n$,
whereas a disaster gives a $\mathrm{Binomial}(n, p_d)$ number of simultaneous deaths.
So `simulate_birth_death` advances the process to each $t_d$ (exact, by independent increments),
draws one uniform per individual alive, kills those below $p_d$ at $t_d$, and continues.
The survivors keep their order, so the spine is still the first individual alive.

## Lifespans

`sample_piecewise_exponential_death_time` draws the continuous death time as before,
then one uniform per disaster from the key left after $E$;
the death time is the earliest of the continuous one and the disaster times in $(b, \text{death})$ whose uniform is below $p_d$.
Several individuals then share a death time, so `advance_era` removes from the count alive
every death in $(t, t_{\text{new}}]$ at each step, not one.
This also counts a death that falls on an era boundary, which the earlier one-at-a-time count missed.

## Contour

An upward jump of the contour from level $y$ is the lifespan of an individual born at $y$.
`Walker.up` draws its continuous end $s$ as before (capped at $T$),
then for each disaster in $(y, s)$ in time order draws a uniform, and stops at the first $t_d$ whose uniform is below $p_d$.
The contour then goes down from $t_d$, as from any other death: births on the lifespan below $t_d$ are unaffected.
Lifespans stay independent given their birth times, so the contour is still that of the splitting tree.

The conditioned contours build some pieces by walking from $T$ (or from a valley $b$) and reversing them.
That stays exact, and the rule is the same in every piece: whichever way a piece is walked,
its upward jumps are lifespans and stop at a $t_d$ they pass with probability $p_d$.
The density of a path is a product over its upward jumps of $e^{-M}$ (and $\theta_d$ for each disaster crossed)
and over its downward jumps of $e^{-\Lambda}$, times the rates at the peaks and valleys
(and $p_d$ in place of $\mu$ at a peak on $t_d$).
Reversing a path swaps upward and downward intervals:
the step up from valley $v_k$ to peak $q_k$ and the step down from $q_k$ to $v_{k+1}$
become a step up from $v_{k+1}$ to $q_k$ and a step down from $q_k$ to $v_k$.
The exponent changes by $(M - \Lambda)$ plus the $-\ln\theta_d$ atoms over $(v_k, q_k)$ minus the same over $(v_{k+1}, q_k)$,
and the sum over $k$ telescopes to the same quantity between the first and last levels of the path
(between 0 and $T$, a factor $e^{M(0,T) - \Lambda(0,T)} \prod_d \theta_d^{-1}$).
The intervals are open at the peak, so a peak on $t_d$ (a disaster death) is counted the same way in both directions,
and a valley is a birth time, which is never a disaster time.
Peaks and valleys, and so the rates and the atoms $p_d$ at them, are unchanged.
The factor depends only on the end levels, which every piece fixes (0, $T$ or a given valley),
so a reversed piece has the law of the piece it stands for.

## Survival probability

With $\Gamma(t) = \int_0^t (\lambda - \mu)$ the continuous part, the survival probability is $1 / (1 + I(t))$, where

$$
I(t) = \int_0^t \mu(s)\, e^{-\Gamma(s)} \prod_{t_d \le s} \theta_d^{-1} \, ds
 + \sum_{t_d \le t} \frac{p_d}{\theta_d} \, e^{-\Gamma(t_d)} \prod_{t_k < t_d} \theta_k^{-1} .
$$

The second sum is the atom of $\mu$ at $t_d$ integrated against $e^{-\Gamma}$, which jumps there.
It is the exact Stieltjes integral, $\int e^{-\Lambda}\, d e^{M}$ across the jump, and not $m_d$ times the integrand,
which would only be right to first order in $p_d$.
Equivalently, with $W = 1 + \int_0^t \lambda e^{\Gamma(s, t]} ds$ written as $W' = \lambda W - \mu (W - 1)$,
a disaster multiplies $W - 1$ by $\theta_d$: $W(t_d^+) = \theta_d W(t_d^-) + p_d$.
With no rates the survival probability is $\prod_d \theta_d$,
and a disaster is the limit of a death-rate pulse $m_d / \varepsilon$ on a width $\varepsilon \to 0$;
both are tested in `tests/test_disasters.py`.

## Conditioned contours

`simulate_contour_given_population` and `simulate_contour_given_ages` give the walker the disasters,
so every piece (top and bottom excursions, the runs up from each non-spine valley, the spine piece and the last piece) uses the rule above.
Two formulas change, both through the survival curve.

- **Spine choice given ages.**
  The spine is chosen with weight $(I(T) - I(b)) / (1 + I(b))$, $b = T - a$, with $I$ including the atoms.
  This is the ratio of the spine to the non-spine age density, so it agrees with the likelihood with disasters;
  it is also the limit of the weights for a death-rate pulse $m_d / \varepsilon$ as $\varepsilon \to 0$.
  Both are tested (`tests/test_disasters_conditioned.py`, and the density ratio in `bdpinf`).
- **Direction rule.**
  The end pieces are drawn from the end with the larger survival probability,
  $S_\mathrm{rev} = S_\mathrm{fwd}\, e^{-\Gamma(T)}$ with $\Gamma(T)$ including $\sum_d \ln\theta_d$.
  This only sets the cost: `direction="top"` and `"bottom"` give the same law, which is tested with disasters.

## Splitting

`SplittingConfig(disasters=...)` stops each particle at every $t_d$ for a binomial kill (as `simulate_birth_death`),
and its survival curve $\Pr(t) = 1 / (1 + I(t))$ includes the atoms.
That curve sets the levels, the replicate counts and the restart cap, but not the law of the kept trajectories:
every survivor at a level is copied the same number of times, so the trajectories alive at $T$ are equally weighted whatever the grid.

$\Pr(t)$ drops at each $t_d$, by the factor $(1 + I(t_d^-)) / (1 + I(t_d))$, which no level placement can split.
Without special handling, the band refinement bisects an interval containing $t_d$
until the bisection runs into floating-point resolution
(for an early disaster with $p_d = 0.95$: 45 levels within $10^{-3}$ of $t_d$, two of them $10^{-16}$ apart).
So every $t_d$ is a level, never removed when coarsening,
and an interval ending at $t_d$ is judged by its ratio up to $t_d^-$.
The drop is absorbed by the replicate count of the next interval,
which is chosen so that the expected number of lines alive at each level stays at least one,
and a level on $t_d$ sees the population after the kill, so clones are made of the survivors.

## Era conditioning

The era sampler draws every lifespan at birth with the atoms (as `simulate_birth_death_lifespans`),
and filters particles on the number born in each era that survive to $T$.
The filter does not use the survival curve, so nothing else changes.

## Mean number born

$\mathbb E[\text{born by } t] = 1 + \int_0^t \lambda(s) e^{\Gamma(s)} ds$,
with $e^{\Gamma}$ the mean population, which is multiplied by $\theta_d$ at each $t_d$;
there is no atom, as a disaster kills but does not give birth.
