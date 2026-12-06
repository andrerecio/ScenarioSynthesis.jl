# The second paper: location shifts and two variables

The same authors come back to the method in *Risks and Uncertainty in Monetary Policy* (2026,
[arXiv:2606.16708](https://arxiv.org/abs/2606.16708)). The criterion and the weights are those of
the first paper. Three things change:

- a scenario known by its point forecast is the baseline **moved** to that forecast, where the
  first paper tilts it;
- the baseline is symmetric around the staff forecast, and there is no backstop;
- growth and core inflation are analysed **jointly**, with a Gaussian copula over the densities
  of each variable.

This page goes through the paper's analysis with the package. The inputs are in
[`ScenarioSynthesis.RisksAndUncertainty`](@ref); the formulas, and where the paper and its
replication files differ, are in the [method](methodology.md), sections 12 to 14.

## December 2007, against two references

```@example risks
using ScenarioSynthesis, Distributions, CairoMakie

ru = ScenarioSynthesis.RisksAndUncertainty.dec2007
ru.description
```

The baseline is the staff forecast with the bounds of its 70% interval. The paper keeps the
width of the interval and centres it on the forecast: location at the forecast, no skewness, 50
degrees of freedom, and the scale left to the fit.

```@example risks
symmetric(target) =
    fit_skewt(target; fixed = (location = last(target)[2], shape = 0, dof = 50)).distribution

baseline = symmetric(ru.baseline)
```

The scenarios are the six of the Greenbook, each defined by its forecast and by
`method = :shift`:

```@example risks
ru.scenarios
```

The first paper measures these scenarios against the New York Fed's Outlook-at-Risk, of which
there are no estimates made at the time. This one uses two assessments that existed in December
2007: the judgmental distribution of the
New York Fed's Blackbook and the Survey of Professional Forecasters. Both come with the package
as skew-``t`` distributions, with the parameters of the authors' replication files; they cannot
be rebuilt from published numbers.

```@example risks
plot_densities("Blackbook" => ru.blackbook, "Survey of Professional Forecasters" => ru.spf,
               "Baseline" => baseline; limits = (-6, 8))
```

The two disagree about the downside. The probability of negative growth in 2008:

```@example risks
cdf(ru.blackbook, 0.0), cdf(ru.spf, 0.0), cdf(baseline, 0.0)
```

One in four for the Blackbook, one in fourteen for the survey, one in eight around the staff
forecast. The synthesis against each, without a backstop as in the paper:

```@example risks
blackbook = synthesize(ru.blackbook, baseline, ru.scenarios; backstop = false)
```

```@example risks
survey = synthesize(ru.spf, baseline, ru.scenarios; backstop = false)
```

These are the two halves of the paper's table for December 2007. The scenario that tells the references
apart is the credit crunch: against the Blackbook it has the weight of the baseline, against the
survey almost none.

```@example risks
[blackbook.names round.(blackbook.mode.weights; digits = 3) round.(survey.mode.weights; digits = 3)]
```

How far each synthesis remains from its reference is the **residual divergence**, the distance
of its misclassification rate from one half, next to the incompleteness measure of the first
paper:

```@example risks
residual_divergence(blackbook), residual_divergence(survey)
```

```@example risks
1 - blackbook.mode.ess, 1 - survey.mode.ess
```

```@example risks
plot_synthesis(blackbook; limits = (-6, 8))
```

## Moved or tilted

Both constructions give a scenario the median of its forecast, and from there they part. Moving
the baseline moves every percentile by the same amount. Tilting it keeps the density proportional
to the baseline on each side of the forecast, so the tails stay where the baseline has them.

```@example risks
moved = location_shift(baseline, -0.35)
tilted = tilt(baseline, 0.5 => -0.35)
plot_densities("Baseline" => baseline, "Credit crunch, moved" => moved,
               "Credit crunch, tilted" => tilted; limits = (-5, 5))
```

```@example risks
quantile.(moved, [0.15, 0.5, 0.85]), quantile.(tilted, [0.15, 0.5, 0.85])
```

The moved scenario says that growth above 0.85 has fifteen chances in a hundred; the tilted one
still gives fifteen chances in a hundred to growth above 2. The tilt is the density closest to
the baseline among those with that median, and the shift is further from it:

```@example risks
ess(baseline, moved), tilting_ess(tilted)
```

The choice is made scenario by scenario, so the two can be mixed in one set. With the same
forecasts tilted, the synthesis is further from the Blackbook than with the forecasts moved:

```@example risks
tilts = [Scenario(s.name; median = median(scenario_density(baseline, s))) for s in ru.scenarios]
tilted_set = synthesize(ru.blackbook, baseline, tilts; backstop = false)
tilted_set.mode.emr, blackbook.mode.emr
```

## December 2018: growth

```@example risks
ru18 = ScenarioSynthesis.RisksAndUncertainty.dec2018
ru18.description
```

For growth alone the paper has two references, as the first paper does: the Outlook-at-Risk and
the Tealbook's own assessment of risk. The degrees of freedom of the second are not pinned down
by five percentiles printed to one decimal. The value used here is the one the paper prints, 30.8,
and it is part of the inputs. The authors' code refits at 30, which would put three more of the
table's numbers on the printed digit ([methodology](methodology.md), §13.2).

```@example risks
growth_baseline = symmetric(ru18.baseline)
outlook = fit_skewt(ru18.outlook_at_risk).distribution
tealbook = fit_skewt(ru18.tealbook_risk; fixed = (dof = ru18.tealbook_risk_dof,)).distribution

synthesize(outlook, growth_baseline, ru18.scenarios; backstop = false)
```

```@example risks
own = synthesize(tealbook, growth_baseline, ru18.scenarios; backstop = false)
```

Against the Tealbook's own assessment the baseline alone is closer than any mixture: the
maximum-likelihood weights put everything on it, and the prior moves an eighth of the weight to
scenarios that do not help.

```@example risks
own.mle.weights
```

## Growth and inflation together

A scenario of the Tealbook is a path for every variable. Two scenarios with the same growth
forecast — "Supply constraints" has that of the baseline — differ in inflation, and a joint
analysis can tell them apart.

```@example risks
ru18.joint_scenarios
```

A joint distribution is built from a density for each variable and a
[`GaussianCopulaDistribution`](@ref), which ties them together with the dependence of a normal
vector and leaves each variable exactly its own density. The baseline:

```@example risks
baseline18 = GaussianCopulaDistribution(
    [symmetric(ru18.baseline), symmetric(ru18.baseline_inflation)], ru18.correlation)
```

The correlation is that of growth and inflation in the forecasts of the authors' vector
autoregression; it is close to zero, and the same for reference, baseline and scenarios.

For the reference, the Outlook-at-Risk gives percentiles of CPI inflation, and the Tealbook
forecasts core PCE inflation. The paper converts the first into the second: the spread of the
percentiles is scaled by the ratio of the spreads of the two inflation rates in the model, and
their asymmetry is kept.

```@example risks
probs, cpi = ru18.outlook_at_risk_cpi
core = ScenarioSynthesis.RisksAndUncertainty.core_pce_percentiles(
    cpi, ru18.var_quantiles.cpi, ru18.var_quantiles.core_pce)
```

```@example risks
inflation = fit_skewt(probs => core; fixed = (dof = ru18.inflation_dof,)).distribution
reference18 = GaussianCopulaDistribution([outlook, inflation], ru18.correlation)
nothing # hide
```

[`synthesize`](@ref) takes joint distributions like any others. A scenario with a forecast for
each variable moves each density of the baseline and keeps its copula.

```@example risks
joint = synthesize(reference18, baseline18, ru18.joint_scenarios;
                   backstop = false, variables = ru18.variables)
```

This is the paper's table for the joint analysis. "Foreign slowdown", with lower growth and
lower inflation than the baseline, is held at the weight of the baseline; "Supply constraints",
with higher inflation at the same growth, gets almost nothing, because the reference sees
inflation below the staff forecast, not above it.

The computation is exact, on a grid of the two variables, and takes about a second. The paper
works on a million draws from the reference; [`MonteCarlo`](@ref) does the same, in any number
of variables:

```@example risks
using Random
sampled = synthesize(reference18, baseline18, ru18.joint_scenarios; backstop = false,
                     method = MonteCarlo(20_000; rng = Xoshiro(1)))
[joint.names round.(joint.mode.weights; digits = 3) round.(sampled.mode.weights; digits = 3)]
```

## Plots of two variables

[`plot_contours`](@ref) draws, for each distribution, the smallest regions that hold given
probabilities — by default one half and nine tenths.

```@example risks
plot_contours("Reference" => reference18, "Baseline" => baseline18,
              "Synthesis" => mixture(joint);
              axis = (; xlabel = ru18.variables[1], ylabel = ru18.variables[2]))
```

[`plot_synthesis`](@ref) puts the same regions next to the densities of each variable:

```@example risks
plot_synthesis(joint)
```

And [`plot_scenarios`](@ref) draws each scenario over the baseline, with its weight:

```@example risks
plot_scenarios(joint; ncols = 3)
```

## Replication scripts

Two scripts in the repository reproduce the published material of this paper in full. They are
not part of the package.

- `scripts/replicate_risks.jl` prints the paper's tables next to two computations of them:
  exact, and on draws from the reference as in the paper, repeated several times, which shows
  how much of a published digit is sampling error.
- `scripts/risks_figures.jl` redraws Figures 3 to 9, those of the case study.

```
julia --project=. scripts/replicate_risks.jl
julia --project=docs scripts/risks_figures.jl
```

## How close the replication is

The three result tables of the paper have five panels, one for each reference, and print 100
numbers. The package gives 80 of them to the printed digit and 12 more within one unit of the
last digit, the distance being that between the published number and the exact value before
rounding. The other eight are in two panels. Against the Tealbook's own assessment, four
effective sample sizes are lower here by one to four tenths of a point and one misclassification
rate is 0.1359 for 0.137: the published numbers are estimates on draws, and that reference is the
one whose tails are known least. In the joint analysis three effective sample sizes are a little
more than a tenth of a point away.

Four things are needed for this agreement that the text of the paper does not give, and they are
in the [method](methodology.md), section 14: the strength of the prior is `0.005 / K`, the
default here, and not the 0.05 of the text; the two references of 2007 are used at the precision
of the replication files, not with the one decimal of the printed table; the inflation reference
is fitted to the *converted* percentiles, although the figure of the paper prints the parameters
of the unconverted ones; and the degrees of freedom of two references are given as inputs, 30.8 as
the paper prints it for the Tealbook's assessment and 30 for inflation (methodology, §13.2 and
§13.3).
