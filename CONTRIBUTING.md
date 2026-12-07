# Contributing

## Setup

```bash
uv sync --group dev
uv run pre-commit install  # lint/format hooks and the commit-message check
```

The README lists the test, lint and type-check commands.

## Maths shared with bdpinf

`bdpinf` implements some of the same formulas in JAX: piecewise-constant and piecewise-linear rates, the closed-form extinction probability, the log-space Gauss-Legendre integral, the extinction odds $I(t)$ with disasters, the disaster log-sum, the spine weights, and the logistic, power, log-logistic, Lomax and spline rates.
`bdsurv` never imports `bdpinf`, so the two copies are kept in agreement by one table of equivalence tests, `tests/test_bdsurv_equivalence.py` in the `bdpinf` repository.
Any maths implemented in both packages needs a row there; add it in a `bdpinf` pull request alongside the `bdsurv` change.
At a disaster time itself, `bdsurv` takes the right limit of $I(t)$ and `bdpinf` the left limit (`bdpinf` issue #14).
