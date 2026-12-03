# The vector autoregression behind the second paper's inputs

*Risks and Uncertainty in Monetary Policy* takes two of its inputs from the forecasts of a large
Bayesian vector autoregression: the correlation of the copula that ties growth to inflation, and
the quantiles with which a distribution for CPI inflation is converted into one for core PCE
inflation. The model is the one of Giannone, Lenza and Primiceri (2015): a vector
autoregression with a Minnesota prior, a sum-of-coefficients prior and a single-unit-root prior,
whose tightness is not fixed in advance but estimated, with the marginal likelihood of the data
as its likelihood.

The model is in the package; its data are not. The authors estimate it on 34 quarterly series
from a commercial database, so the inputs of the second paper come with the package as numbers
([`ScenarioSynthesis.RisksAndUncertainty`](@ref)), and what follows runs on simulated data. The
specification, the settings of the authors' run and how the package compares with their results
are in `docs/method/bvar.md` in the repository.

## An example

Three variables that follow a vector autoregression with two lags, 120 periods:

```@example bvar
using ScenarioSynthesis, Random, Statistics

function simulate(rng, periods)
    A1 = [0.6 0.1 0.0; 0.0 0.5 0.1; 0.1 0.0 0.7]
    constant = [1.0, 0.5, -0.3]
    y = fill(5.0, periods + 50, 3)
    for t in 3:(periods + 50)
        y[t, :] = constant + A1 * y[t - 1, :] + 0.2 * y[t - 2, :] + randn(rng, 3)
    end
    return y[51:end, :]
end
data = simulate(Xoshiro(1), 120)

fit = fit_bvar(data; lags = 2)
```

`fit_bvar` finds the mode of the hyperparameters: `lambda`, the overall tightness of the
Minnesota prior, `mu` and `delta`, those of the two priors on the long run, and the scale `psi`
of the prior on the residual covariance.

```@example bvar
fit.hyperparameters
```

At that mode the coefficients have a closed form: one row for the constant, then one for each
variable at each lag; one column an equation.

```@example bvar
round.(fit.coefficients; digits = 2)
```

[`bvar_draws`](@ref) samples the hyperparameters around the mode and, for each, the coefficients
and the residual covariance; [`bvar_forecast`](@ref) simulates the model forward from the end
of the sample, one path a draw. The result has horizons in rows, variables in columns and draws
in the third dimension.

```@example bvar
draws = bvar_draws(fit, 4_000; rng = Xoshiro(2))
paths = bvar_forecast(draws, 8; rng = Xoshiro(3))
size(paths)
```

What the second paper takes from such paths: a correlation between two variables at a horizon,
and quantiles.

```@example bvar
ahead = paths[4, :, :]                      # four periods ahead: variables × draws
cor(ahead[1, :], ahead[2, :])
```

```@example bvar
[round(quantile(ahead[1, :], p); digits = 2) for p in (0.05, 0.15, 0.50, 0.85, 0.95)]
```

For a large model the draws of the coefficients are many numbers (a gigabyte for 34 variables,
5 lags and 20,000 draws). `bvar_forecast(fit, horizon; draws)` samples and simulates without
keeping them, and returns the paths with the acceptance rate of the sampler.

## Conditional forecasts

A forecast can be made conditional on a linear combination of the path: `condition = weights =>
target`. The weights are a matrix with one column a variable; its last rows are the periods of
the forecast, and rows before them the last observations of the sample. Here the combination is
the growth of the first variable in annual averages: the average of the next four periods less
the average of the last four.

```@example bvar
weights = zeros(8, 3)
weights[1:4, 1] .= -1 / 4                   # the last four observations
weights[5:8, 1] .= 1 / 4                    # the four periods of the forecast
average_growth(p) = [sum(p[1:4, 1, i]) / 4 - sum(data[end-3:end, 1]) / 4 for i in axes(p, 3)]

free = bvar_forecast(draws, 4; rng = Xoshiro(3))
round.(quantile(average_growth(free), [0.15, 0.50, 0.85]); digits = 2)
```

With a number as target every draw meets it, and the other variables follow as the model says
they would:

```@example bvar
given = bvar_forecast(draws, 4; rng = Xoshiro(3), condition = weights => 1.0)
extrema(average_growth(given))
```

```@example bvar
round.([mean(free[4, 2, :]), mean(given[4, 2, :])]; digits = 2)      # the second variable, at the end
```

With a distribution as target the combination is made to follow it: each draw is given the
quantile at the rank it has among the draws. This is how the second paper turns two forecast
distributions for growth in annual averages, the New York Fed's Blackbook and the Survey of
Professional Forecasters of December 2007, into distributions for growth over the four
quarters of the year: the annual average is moved to the published distribution, and growth
over the four quarters is read off the same paths.

```@example bvar
published = SkewT(0.5, 1.0, -2.0, 10.0)     # a view on annual-average growth, skewed down
moved = bvar_forecast(draws, 4; rng = Xoshiro(3), condition = weights => published)
round.(quantile(average_growth(moved), [0.15, 0.50, 0.85]); digits = 2)
```

```@example bvar
round.([quantile(published, p) for p in (0.15, 0.50, 0.85)]; digits = 2)
```

```@example bvar
over_four = moved[4, 1, :] .- data[end, 1]                           # growth over the four periods
round.(quantile(over_four, [0.15, 0.50, 0.85]); digits = 2)
```

The histograms the paper starts from are in
[`ScenarioSynthesis.RisksAndUncertainty`](@ref) (`dec2007.annual_average`), and
[`ScenarioSynthesis.RisksAndUncertainty.histogram_percentiles`](@ref) puts one in the form
[`fit_skewt`](@ref) takes.

## Reference

```@docs
fit_bvar
BVARFit
bvar_draws
BVARDraws
bvar_forecast
```
