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

## Two variables

For joint distributions of two variables, [`plot_contours`](@ref) draws the outlines of the
regions of highest density: the smallest region that holds half of the probability, and the
smallest that holds nine tenths of it.

```@example plots
growth = SkewT(2.4, 1.29, 0.0, 50.0)
inflation = SkewT(2.0, 0.76, 0.0, 50.0)
joint = GaussianCopulaDistribution([growth, inflation], 0.3)
recession = location_shift(joint, [-0.7, 1.9])
plot_contours("Baseline" => joint, "Recession" => recession; probs = (0.5, 0.9),
              axis = (; xlabel = "GDP growth", ylabel = "Core inflation"))
```

The range holds the regions whole. By default it runs from the 1st to the 99th percentile of
each variable and is widened where a region goes beyond it, as the region of 95 percent of a
normal distribution does, with as many more points as it is wider. It grows to ten times its
width at most: the region of 99 percent of a distribution with tails as heavy as Cauchy's goes
further, and is refused. A range given in `limits` that cuts a region is refused.

The grid has a point on each side of every jump of a density, as at the percentiles of a tilt,
and more points where a region would cover fewer than 1000 cells, as that of a distribution
much narrower than the others drawn with it: up to 2000 in each direction. A region that still
covers fewer is refused, and so is a grid whose cells add up to more than the whole distribution,
or to less than its range holds: then give a narrower range, or raise `npoints`.

[`plot_synthesis`](@ref) and [`plot_scenarios`](@ref) take the result of a synthesis of two
variables as they take one of a single variable, and draw these regions; `limits` is then a
range for each variable, `((low, high), (low, high))`. Examples are on the page of
[the second paper](risks_and_uncertainty.md). [`plot_contours!`](@ref) draws into an axis of
one's own.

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
