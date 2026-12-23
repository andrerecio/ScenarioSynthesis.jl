# Building blocks

[`synthesize`](@ref) does the whole analysis in one call. Its parts can be used on their own, and
this page goes through them. The examples use the December 2007 inputs.

```@example guide
using ScenarioSynthesis, Distributions

tb = ScenarioSynthesis.Tealbook.dec2007
reference = fit_skewt(tb.outlook_at_risk).distribution
baseline = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution
nothing # hide
```

## Scenarios

A [`Scenario`](@ref) is a name and what is known about it.

```@example guide
Scenario("Credit crunch"; median = -0.35)                         # a point forecast, taken as the median
```

```@example guide
Scenario("Credit crunch"; median = -0.35, band = (0.15, 0.85))    # plus the baseline's 70% band around it
```

```@example guide
Scenario("Credit crunch"; percentiles = [0.15, 0.5, 0.85] => [-1.6, -0.35, 0.9])
```

```@example guide
Scenario("Model B", Normal(1.2, 1.5))                             # a full predictive density
```

```@example guide
Scenario("Deep recession"; score = y -> y < 0, target = 0.8)      # an expected value: here a probability
```

```@example guide
Scenario("Credit crunch"; median = -0.35, method = :shift)        # the baseline moved to the forecast, not tilted
```

A scenario that is not a density becomes one only when the baseline is known, with
[`scenario_density`](@ref); [`synthesize`](@ref) does it for you. Moving the baseline is the
construction of the authors' second paper: see
[The second paper: location shifts and two variables](risks_and_uncertainty.md).

## Entropic tilting

A scenario known by a few percentiles gets the density closest to the baseline, in
Kullback–Leibler divergence, that has those percentiles: the baseline rescaled piecewise.
[`tilt`](@ref) returns it as a distribution.

```@example guide
crunch = tilt(baseline, 0.5 => -0.35)
median(crunch), quantile(crunch, 0.85)
```

[`tilting_ess`](@ref) says how far the tilt has gone: 1 is no tilt at all, and a value near 0 a
scenario the baseline considers almost impossible.

```@example guide
tilting_ess(crunch)
```

A tilt has moments when its baseline has them. Here the median was moved from 1.3 to −0.35, and
the mean much less: half of the probability is still spread over the upper part of the baseline.

```@example guide
mean(crunch), std(crunch), mean(baseline), std(baseline)
```

The same works for the expected value of any function of the outcome — a *score* — with the tilt
found by Newton's method instead of a formula.

```@example guide
risk = tilt(baseline, (y -> y < 0) => 0.8)       # four chances in five of a contraction
cdf(risk, 0.0), cdf(baseline, 0.0), tilting_ess(risk)
```

On a baseline with normal tails a tilt on the mean is a shift of location:

```@example guide
shifted = tilt(Normal(1.3, 1.1), identity => 0.5)
quantile.(shifted, [0.025, 0.5, 0.975]), quantile.(Normal(0.5, 1.1), [0.025, 0.5, 0.975])
```

On the baseline of the paper it does not exist, and the package says so instead of returning a
number:

```@example guide
try
    tilt(baseline, identity => 0.5)
catch err
    showerror(stdout, err)
end
```

A tilt on the mean alone needs a baseline with light tails: with Student-``t`` tails the tilted
density cannot be normalised. A mean given together with a variance does have a tilt there. The
second score is the square of the outcome, whose expected value is the variance plus the square of
the mean:

```@example guide
spread = tilt(baseline, (identity, abs2) => (0.5, 1.0 + 0.5^2))     # mean 0.5, variance 1
mean(spread), var(spread), tilting_ess(spread)
```

Percentiles always work, and so do other bounded scores, such as probabilities, except in the
extreme cases listed in the docstring of [`tilt`](@ref).

## The backstop

[`backstop`](@ref) builds the wide scenario that the method adds to the set: the lowest 15th
percentile of the scenarios, the median of their medians and their highest 85th percentile.

```@example guide
wide = backstop(baseline, tb.scenarios)
quantile.(wide, [0.15, 0.5, 0.85])
```

## Redundant scenarios

Two scenarios with the same point forecast, or a scenario whose forecast is the baseline's, have
the same density, and their weights are not separately meaningful. [`redundant`](@ref) lists such
pairs; nothing is dropped for you. Here the scenario the paper leaves out of December 2007 is put
back:

```@example guide
everything = [tb.scenarios; [Scenario(name; median = m) for (name, m) in tb.excluded]]
redundant(baseline, everything)
```

`redundant(result)` does the same for a finished synthesis, and the printed result names such
pairs.

## The skew-``t`` distribution

[`SkewT`](@ref) is the Azzalini–Capitanio skew-``t`` — location, scale, shape, degrees of freedom
— as a [Distributions.jl](https://github.com/JuliaStats/Distributions.jl) univariate
distribution. It is the family the paper uses for the reference and the baseline.

```@example guide
cdf(reference, 0.0)                      # probability of negative growth
```

```@example guide
quantile.(reference, [0.10, 0.50, 0.90])
```

```@example guide
baseline + 0.5                           # a shift of location is still a SkewT
```

## Fitting to percentiles

[`fit_skewt`](@ref) finds the skew-``t`` whose quantiles are closest to a few published
percentiles, and reports how well they determine it.

```@example guide
fit = fit_skewt([0.10, 0.25, 0.50, 0.75, 0.90] => [-1.69, 0.23, 1.84, 3.31, 4.80])
```

```@example guide
fit.rmse, fit.dof_interval
```

Parameters can be fixed. Three percentiles say nothing about the tails, so the degrees of freedom
are given; an interval that is not symmetric around the median gives a skewed density.

```@example guide
fit_skewt([0.15, 0.5, 0.85] => [1.2, 2.4, 3.9]; fixed = (dof = 50,)).distribution
```

## Concordance

[`emr`](@ref) and [`ess`](@ref) measure how close a density is to the reference: the expected
misclassification rate (0.5 when the two coincide) and the effective sample size (1 when they
coincide). They are computed by deterministic quadrature, with no simulation noise.

```@example guide
emr(reference, baseline), ess(reference, baseline)
```

For several densities against one reference, [`discretize`](@ref) evaluates them once, and any
mixture of them is then a matter of arithmetic.

```@example guide
design = discretize(reference, [baseline, crunch])
emr(design), emr(design, [0.7, 0.3])
```

## Monte Carlo

The paper evaluates everything on a large sample from the reference, with importance weights.
[`MonteCarlo`](@ref) does the same, wherever a `method` is accepted. For one variable,
quadrature is exact and faster.

```@example guide
using Random
emr(reference, baseline; method = MonteCarlo(200_000; rng = Xoshiro(1)))
```

A sample from the reference cannot see what a density does where the reference has no mass.
[`captured_mass`](@ref) shows it:

```@example guide
captured_mass(discretize(Uniform(0, 1), [Uniform(0, 2)], MonteCarlo(10_000; rng = Xoshiro(1))))
```

## Weights

[`synthesis_weights`](@ref) finds the weights that make the mixture as close as possible to the
reference, on any design.

```@example guide
mode = synthesis_weights(design)                         # posterior mode, the paper's default
mode.weights, mode.emr, 1 - mode.ess
```

```@example guide
synthesis_weights(design; epsilon = 0).weights           # maximum likelihood: typically sparse
```

```@example guide
synthesis_weights(design; modal_baseline = false).weights    # the baseline may be outweighed
```

## Scenarios without a baseline

A set of scenarios need not have a central projection among its members. The Monetary Policy
Report of the Bank of England of April 2026 had three scenarios and none, and Bank staff applied
the method to them by removing the requirement that the central projection weighs at least as
much as every scenario
([Brignone, Goel, Lloyd, Mantoan, Raviraj and Renzetti, 2026](https://www.bankofengland.co.uk/bank-insights/2026/making-scenarios-add-up-spanning-risks-with-scenario-synthesis)).
[`synthesize`](@ref) without a baseline does that: each scenario is a density of its own, and
none is set apart. The numbers below are invented.

```@example guide
outlook = fit_skewt([0.10, 0.25, 0.50, 0.75, 0.90] => [2.0, 2.6, 3.2, 3.9, 4.8]).distribution
a, b, c = SkewT(4.2, 0.8, 0.0, 50.0), SkewT(2.6, 0.6, 0.0, 50.0), SkewT(3.3, 0.6, 0.0, 50.0)
alone = synthesize(outlook, [Scenario("A", a), Scenario("B", b), Scenario("C", c)])
```

The table has no distance from a baseline, and the set has no backstop: both are built from
one. The weights do not depend on the order of the scenarios. With the first of them in the
place of a baseline they would: the requirement holds "A", which the reference favours least,
at the weight of the heaviest.

```@example guide
held = synthesize(outlook, a, [Scenario("B", b), Scenario("C", c)]; backstop = false)
round.(alone.mode.weights; digits = 2), round.(held.mode.weights; digits = 2)
```

A scenario known only by a point forecast has no density here: there is no baseline to tilt or
to move. It can be given one, a distribution of one's own choice moved to the forecast.

```@example guide
Scenario("B", location_shift(SkewT(0.0, 0.6, 0.0, 50.0), 2.6))
```

[`plot_synthesis`](@ref) draws such a result without a baseline, and [`plot_scenarios`](@ref)
draws each scenario over the reference.
