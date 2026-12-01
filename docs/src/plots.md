# Plots

The plotting functions are in a package extension, loaded when a
[Makie](https://docs.makie.org) backend is: CairoMakie for files, GLMakie for windows, WGLMakie
for the browser. Makie is not a dependency of the package and is installed separately.

```@example plots
using ScenarioSynthesis, Distributions
using CairoMakie

tb = ScenarioSynthesis.Tealbook.dec2007
reference = fit_skewt(tb.outlook_at_risk).distribution
baseline = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution
result = synthesize(reference, baseline, tb.scenarios)
nothing # hide
```

Each function returns a Makie `Figure`, which is displayed, or saved with
`save("file.png", figure)` (also `.pdf` and `.svg` with CairoMakie).

## A synthesis against its reference

[`plot_synthesis`](@ref) draws the result of [`synthesize`](@ref): the reference, the baseline,
and the synthesis under both sets of weights, as densities and as cumulative distribution
functions.

```@example plots
plot_synthesis(result; limits = (-6, 8))
```

The teeth of the synthesis are real: a scenario known by its median is the baseline scaled up on
one side of the median and down on the other, with a jump in between.

## The scenarios against the baseline

[`plot_scenarios`](@ref) draws one panel for each scenario, headed by its weight.

```@example plots
plot_scenarios(result; limits = (-6, 8))
```

It also works before any synthesis, from a baseline and a collection of scenarios:

```@example plots
plot_scenarios(baseline, tb.scenarios[1:3]; ncols = 3, limits = (-4, 6))
```

## Any distributions

[`plot_densities`](@ref) and [`plot_cdfs`](@ref) draw any continuous univariate distributions. A
pair `label => distribution` puts the curve in the legend.

```@example plots
crunch = tilt(baseline, 0.5 => -0.35)
plot_cdfs("Reference" => reference, "Baseline" => baseline, "Credit crunch" => crunch;
          limits = (-6, 8))
```

Without `limits` the range runs from the 1st to the 99th percentile of the distributions, the
widest over all of them.

## Figures of one's own

[`plot_densities!`](@ref) and [`plot_cdfs!`](@ref) draw into an existing axis, and pass their
keywords to Makie's `lines!`, so a figure can be composed and styled freely: one call for each
curve that needs a style of its own.

```@example plots
fig = Figure(; size = (700, 380))
ax = Axis(fig[1, 1]; xlabel = "Real GDP growth in 2008, percent", ylabel = "Density")
plot_densities!(ax, "Reference" => reference; limits = (-6, 8), color = :black, linestyle = :dash)
plot_densities!(ax, "Synthesis" => mixture(result); limits = (-6, 8), color = :firebrick)
vlines!(ax, 0; color = :gray, linewidth = 1)
axislegend(ax; framevisible = false)
fig
```
