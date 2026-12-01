# The case study of the paper

The paper applies the method to two Tealbooks of the Federal Reserve Board: December 2007, on the
eve of the financial crisis, and December 2018. This page goes through the analysis with the
package, from the published numbers to the tables and figures. The inputs are in
[`ScenarioSynthesis.Tealbook`](@ref).

## Inputs

```@example study
using ScenarioSynthesis, Distributions, CairoMakie

tb = ScenarioSynthesis.Tealbook.dec2007
tb.description
```

Three things are known. The staff's baseline forecast of GDP growth, with the bounds of its 70%
interval:

```@example study
tb.baseline
```

Six alternative scenarios, each known only by its point forecast:

```@example study
tb.scenarios
```

And a statistical assessment of risk made at the same date with no reference to the scenarios,
here five percentiles of the New York Fed's Outlook-at-Risk:

```@example study
tb.outlook_at_risk
```

## From percentiles to densities

The reference and the baseline become skew-``t`` densities by matching the published percentiles.
For the reference all four parameters are free. For the baseline three percentiles cannot
determine the tails, and the paper fixes the degrees of freedom at 50, close to a normal.

```@example study
reference_fit = fit_skewt(tb.outlook_at_risk)
```

```@example study
reference = reference_fit.distribution
baseline = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution
```

The reference is much wider than the baseline and leans to the left: at the end of 2007 the
statistical model saw far more risk, on the downside above all, than the interval around the
staff forecast.

```@example study
plot_densities("Reference" => reference, "Baseline" => baseline; limits = (-6, 8))
```

## Scenario densities

A scenario's point forecast is taken as its median. Its density is the one closest to the
baseline among those with that median: the baseline, scaled up on one side of the forecast and
down on the other. The **backstop** is one more scenario, built from the others to be wide: it
takes the lowest of their 15th percentiles, the median of their medians and the highest of their
85th percentiles.

```@example study
plot_scenarios(baseline, [tb.scenarios; Scenario("Backstop", backstop(baseline, tb.scenarios))];
               limits = (-6, 8))
```

"Credit crunch", with a forecast of −0.35, is the one far from the baseline; the others move the
median by a few tenths.

## The synthesis

```@example study
result = synthesize(reference, baseline, tb.scenarios)
```

This is the December 2007 panel of Table 4 of the paper. For each component:

- `P15`, `P50`, `P85` are the percentiles of its density.
- `ET%` is its effective sample size relative to the baseline: 100 for the baseline itself, low
  for a scenario far from it.
- `IS%` and `EMR` measure how close it is, on its own, to the reference: the effective sample size
  (100 when they coincide) and the expected misclassification rate (0.5 when they coincide).
- `MLE` and `Mode` are the weights: maximum likelihood, which sets several to zero, and the
  posterior mode under a weak prior, which is the paper's headline result.

The two rows at the bottom are the synthesis itself. Its `IS%` is the measure of how complete the
scenario set is: here 71%, so that 29% of the risk in the reference is covered by no scenario.
The backstop gets as much weight as the baseline, which says the same thing: what is missing is
dispersion, not a particular story.

```@example study
plot_synthesis(result; limits = (-6, 8))
```

The numbers of the table are available as columns, and the weights with their diagnostics as
fields:

```@example study
table = summary_table(result)
keys(table)
```

```@example study
result.names[result.mode.weights .> 0.05]     # the components that carry the synthesis
```

The synthesis is a distribution, with its moments. It is wider than the baseline, and still much
narrower than the reference:

```@example study
f = mixture(result)
(synthesis = std(f), baseline = std(baseline), reference = std(reference))
```

## More than a median

With only a median, a scenario keeps the shape of the baseline on each side of it. The paper also
gives each scenario the baseline's 70% band, moved to the scenario's median, by tilting on three
percentiles (its Table 6).

```@example study
forecast(s) = median(scenario_density(baseline, s))
banded = [Scenario(s.name; median = forecast(s), band = (0.15, 0.85)) for s in tb.scenarios]
result3 = synthesize(reference, baseline, banded)
```

## December 2018

In December 2018 the baseline's interval is not symmetric, and there are two references: the
Outlook-at-Risk and the Tealbook's own assessment of risk.

```@example study
tb18 = ScenarioSynthesis.Tealbook.dec2018
baseline18 = fit_skewt(tb18.baseline; fixed = (dof = 50,)).distribution
result18 = synthesize(fit_skewt(tb18.outlook_at_risk).distribution, baseline18, tb18.scenarios)
```

Against the Tealbook's own risk assessment the baseline alone is, to the second decimal, the
best synthesis: its maximum-likelihood weight is 0.999, printed as 1.00 in Table 5 of the paper.

```@example study
own = synthesize(fit_skewt(tb18.tealbook_risk).distribution, baseline18, tb18.scenarios)
round.(own.mle.weights; digits = 3)
```

Two scenarios of that Tealbook are not in the analysis, because their point forecast is the
baseline's. Put back, they cannot be told apart from it, and [`redundant`](@ref) says so:

```@example study
everything = [tb18.scenarios; [Scenario(name; median = m) for (name, m) in tb18.excluded]]
redundant(baseline18, everything)
```

## Replication scripts

Two scripts in the repository reproduce the published material in full. They are not part of the
package.

- `scripts/replicate_paper.jl` prints Tables 4 to 6 next to three computations of them: exact, on
  draws from the reference, and by the authors' own sampling procedure repeated several times,
  which shows how much of a published digit is sampling error.
- `scripts/paper_figures.jl` redraws Figures 1 to 5.

```
julia --project=. scripts/replicate_paper.jl
julia --project=docs scripts/paper_figures.jl
```

What agrees with the paper and what does not, and why, is in the
[method page](@ref "10. Case study: inputs and replication targets").
