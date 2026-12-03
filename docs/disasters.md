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

| Function                                          | Disasters | How                                         |
| ------------------------------------------------- | --------- | ------------------------------------------- |
| `simulate_birth_death`                            | yes       | binomial kill at each $t_d$                 |
| `simulate_birth_death_lifespans(_arrays)`         | yes       | atom in each lifespan                       |
| `simulate_contour_given_survival`                 | yes       | atom in each upward jump                    |
| `log_survival_probability`                        | yes       | the formula below                           |
| splitting, era conditioning, conditioned contours | no        | their survival formulas have no disasters   |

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

The survival-conditioned contour reverses the first top excursion that ends at 0 to form the spine.
That stays exact.
The density of a path is a product over its upward jumps of $e^{-M}$ (and $\theta_d$ for each disaster crossed)
and over its downward jumps of $e^{-\Lambda}$, times the rates at the peaks and valleys
(and $p_d$ in place of $\mu$ at a peak on $t_d$).
Reversing a path from 0 to $T$ swaps upward and downward intervals.
At every level in $(0, T)$ a path from 0 to $T$ has exactly one more upward than downward crossing,
so the swap changes the density only by the constant factor $e^{M(0,T) - \Lambda(0,T)} \prod_d \theta_d^{-1}$.
Peaks and valleys, and so the atoms at peaks, are unchanged.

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
