# A new forecast round: November 2019

The package ships the inputs of a third Tealbook, prepared in November 2019 for the December
meeting of the Federal Open Market Committee, with forecasts of growth in 2020. They are in the
authors' replication files, but the paper does not analyse them, so there is no published table
to compare with. This page treats them as one would treat a new forecast round: look at the
inputs, check the scenario set, run the synthesis, and ask what it leaves out.

## Inputs

```@example y2019
using ScenarioSynthesis, Distributions, CairoMakie

tb = ScenarioSynthesis.Tealbook.dec2019
tb.description
```

The staff's baseline forecast with the bounds of its 70% interval, and six alternative
scenarios, each known by its point forecast:

```@example y2019
tb.baseline
```

```@example y2019
tb.scenarios
```

Two statistical assessments of risk made at the same date can serve as reference: the New York
Fed's Outlook-at-Risk, and the Tealbook's own.

```@example y2019
tb.outlook_at_risk
```

```@example y2019
tb.tealbook_risk
```

## Three views of 2020

```@example y2019
baseline = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution
reference = fit_skewt(tb.outlook_at_risk).distribution
own = fit_skewt(tb.tealbook_risk).distribution

plot_densities("Outlook-at-Risk" => reference, "Tealbook risk" => own, "Baseline" => baseline;
               limits = (-5, 7))
```

```@example y2019
views = ("Baseline" => baseline, "Outlook-at-Risk" => reference, "Tealbook risk" => own)
[(view = name, median = round(median(d); digits = 2), std = round(std(d); digits = 2),
  contraction = round(cdf(d, 0); digits = 3)) for (name, d) in views]
```

The two references disagree with the baseline in opposite directions. The Outlook-at-Risk is
centred half a point below the staff forecast and is much wider: it gives a contraction one
chance in six, where the baseline gives it about 4%. The Tealbook's own assessment is centred a
little above the forecast and is narrower, with almost no probability of a contraction.

## Checking the scenario set

Before any weights are computed, [`redundant`](@ref) says whether two scenarios are the same
density, in which case their weights would mean nothing separately.

```@example y2019
redundant(baseline, tb.scenarios)
```

None are identical. With a looser tolerance one pair appears. For a scenario against the
baseline, `1e-3` is about the authors' rule of thumb; for two scenarios, how far apart it lets
their forecasts be depends on where they are (see [`redundant`](@ref)).

```@example y2019
redundant(baseline, tb.scenarios; atol = 1e-3)
```

"Weaker labor demand" and "Lower long-run equilibrium federal funds rate" have forecasts of 1.8
and 1.9, and their densities are almost impossible to tell apart: the expected
misclassification rate between them is 0.4992, against 0.5 for identical densities. Nothing is
dropped. A rule that drops scenarios less than a tenth apart would have to decide this case on
whether `1.9 - 1.8` is smaller than `0.1`, which in floating-point arithmetic it happens to be.
The two stay in, and their weights are read together below.

## Against the Outlook-at-Risk

```@example y2019
result = synthesize(reference, baseline, tb.scenarios)
```

```@example y2019
plot_synthesis(result; limits = (-5, 7))
```

Three things stand out.

- **The weight goes to the scenarios below the baseline.** "Weaker labor demand" and "Foreign
  slowdown" are held at the weight of the baseline, and the three scenarios above it get almost
  nothing. The reference sits lower than the staff forecast, and the synthesis follows it as far
  as the scenarios allow.
- **How the near-identical pair shares its weight means little.** Under maximum likelihood
  "Weaker labor demand" takes 0.33 and its twin exactly zero; under the posterior mode they get
  0.25 and 0.12. A reference can hardly say how to divide a weight between two densities this
  close, and the division changes with the estimator. Their sum is what to read.
- **About 13% of the reference is covered by no scenario, and the backstop does not help.** In
  December 2007 the backstop took as much weight as the baseline: the scenarios lacked
  dispersion. Here it gets 0.07. What is missing is not dispersion around the forecast but the
  lower tail:

```@example y2019
f = mixture(result)
map(d -> round(cdf(d, 0); digits = 3), (reference = reference, baseline = baseline, synthesis = f))
```

The reference gives a contraction 16%. The synthesis gives it 5.5%, barely more than the
baseline: no scenario of this Tealbook describes a recession.

## Against the Tealbook's own assessment

```@example y2019
result_own = synthesize(own, baseline, tb.scenarios)
```

The reading reverses. Against this reference it is "Positive hysteresis" that is held at the
weight of the baseline, "Easing of trade tensions" comes next, and the scenarios below the
baseline get almost nothing. The scenario set is the same; the weights are statements about a
scenario set relative to a reference, and a different reference gives different weights.

This reference is known less precisely than the other: its percentiles are published to one
decimal. Moving the outer ones by 0.04 either way, within that rounding, shows what depends on
it.

```@example y2019
probs, values = tb.tealbook_risk
map((-0.04, 0.04)) do widening
    moved = fit_skewt(probs => values .+ widening .* [-1, -1, 0, 1, 1]).distribution
    r = synthesize(moved, baseline, tb.scenarios)
    (widening = widening, synthesis_ess = round(r.mode.ess; digits = 3),
     weights = round.(r.mode.weights[[1, 3, 7]]; digits = 2))
end
```

The effective sample size of the synthesis moves between 78% and 87%. The weights do not: the
baseline and "Positive hysteresis" stay tied, and "Easing of trade tensions" stays close to a
quarter. With a reference published to one decimal, the weights are the result to rely on.

## When the baseline need not weigh most

All the results above require that no scenario outweighs the baseline, as in the paper. Without
that requirement:

```@example y2019
free = synthesize(reference, baseline, tb.scenarios; modal_baseline = false)
(names = result.names[[1, 2, 6]], constrained = round.(result.mle.weights[[1, 2, 6]]; digits = 2),
 free = round.(free.mle.weights[[1, 2, 6]]; digits = 2))
```

Under maximum likelihood the baseline gets no weight at all: against the Outlook-at-Risk the
staff forecast is not among the views that match best, and it is the requirement that keeps it
in the mixture. The cost of the requirement is small.

```@example y2019
(constrained = round(result.mle.emr; digits = 4), free = round(free.mle.emr; digits = 4))
```

## A scenario of one's own

The synthesis lacks a lower tail. A scenario can be added to the set to see how much of the gap
it fills, and it need not come with a point forecast: here, one known only by a probability,
four chances in five of a contraction.

```@example y2019
recession = Scenario("Recession"; score = y -> y < 0, target = 0.8)
result_wider = synthesize(reference, baseline, [tb.scenarios; recession])
```

```@example y2019
map(x -> round(x; digits = 3), (contraction = cdf(mixture(result_wider), 0),
                                incompleteness = 1 - result_wider.mode.ess, emr = result_wider.mode.emr))
```

The new scenario gets a weight of 0.07, and the backstop, whose lower end is now that of the
recession scenario, rises from 0.07 to 0.14. The probability of a contraction in the synthesis
goes from 5.5% to 12%, the share of the reference left uncovered from 13% to 10%, and the
expected misclassification rate from 0.474 to 0.482. Whether such a scenario belongs in the set
is a judgment about the economy. What the method adds is a measure of the gap it would fill.
