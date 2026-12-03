# Reference

```@docs
ScenarioSynthesis
```

## The synthesis

```@docs
synthesize
SynthesisResult
summary_table
mixture
residual_divergence
```

## Scenarios

```@docs
Scenario
scenario_density
backstop
redundant
```

## Location shift and several variables

```@docs
location_shift
GaussianCopulaDistribution
```

## Entropic tilting

```@docs
tilt
PercentileTilt
ScoreTilt
tilting_ess
```

## The skew-t distribution

```@docs
SkewT
fit_skewt
SkewTFit
```

## Concordance and evaluation

```@docs
emr
ess
discretize
EvaluationDesign
captured_mass
EvaluationMethod
Quadrature
MonteCarlo
```

## Weights

```@docs
synthesis_weights
SynthesisWeights
default_epsilon
```

## Plots

```@docs
plot_synthesis
plot_scenarios
plot_densities
plot_densities!
plot_cdfs
plot_cdfs!
plot_contours
plot_contours!
```

## Data

```@docs
ScenarioSynthesis.Tealbook
ScenarioSynthesis.RisksAndUncertainty
ScenarioSynthesis.RisksAndUncertainty.core_pce_percentiles
ScenarioSynthesis.RisksAndUncertainty.histogram_percentiles
```

## The vector autoregression

[`fit_bvar`](@ref), [`bvar_draws`](@ref) and [`bvar_forecast`](@ref) are documented on
[their own page](bvar.md).
