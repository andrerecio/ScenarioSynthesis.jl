# ScenarioSynthesis.jl

[![CI](https://github.com/andrerecio/ScenarioSynthesis.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/andrerecio/ScenarioSynthesis.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/andrerecio/ScenarioSynthesis.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/andrerecio/ScenarioSynthesis.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![Documentation, stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/)
[![Documentation, dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://andrerecio.github.io/ScenarioSynthesis.jl/dev/)

A Julia library implementing the **Scenario Synthesis** of Adrian, Giannone, Luciani and West
(*Scenario Synthesis and Macroeconomic Risk*, 2025): a way to connect the two tools policy institutions
use to describe macroeconomic risk — narrative *scenarios*, which come without probabilities, and
statistical *predictive distributions*, which come without narratives.

It implements both papers the authors have written on the method: the one above, and *Risks and
Uncertainty in Monetary Policy* (2026), which builds the scenario densities in another way and
analyses growth and inflation jointly: see [Two papers](#two-papers).

> **Status: version 0.3.0.** The method of the first paper works end to end for one outcome
> variable, from published percentiles to the result table: skew-$t$ densities fitted to percentiles, scenario
> densities from point forecasts, the backstop scenario, the concordance measures and the optimal
> weights, by deterministic quadrature or, as in the paper, on draws from the reference. The tables
> of the paper are reproduced from its raw inputs, which have been checked against the documents
> and series they come from. Scenarios can also be defined by other features
> — a mean, a probability, any expected value — and scenarios that cannot be told apart are
> reported. Results are plotted with Makie. Since 0.2.0 the method of the second paper works
> too — scenarios as the baseline moved to a point forecast, and several variables at once
> through a Gaussian copula — with its tables reproduced. Since 0.3.0 the package also has the
> Bayesian vector autoregression with which that paper prepares its inputs, without its data. The
> methodology is fully specified in [`docs/method/methodology.md`](docs/method/methodology.md) and
> the build plan, with what is done and what is not, is in
> [`docs/method/implementation.md`](docs/method/implementation.md). What each version brought is in
> [`CHANGELOG.md`](CHANGELOG.md).

Documentation: <https://andrerecio.github.io/ScenarioSynthesis.jl/stable/> — a walk through the
paper's case study, a guide to each part, the plots, the method and the reference of every
function, the method applied to a Tealbook the paper does not cover, that of November 2019, the
analysis of the second paper, and the vector autoregression behind its inputs.
The pages for the code on `main` are under
[`/dev/`](https://andrerecio.github.io/ScenarioSynthesis.jl/dev/).

## Installation

The package is not registered. From the Julia package prompt (`]`):

```
pkg> add https://github.com/andrerecio/ScenarioSynthesis.jl#v0.3.0
```

Without `#v0.3.0` you get the current state of `main`.

Julia 1.10 or later. Plots need a [Makie](https://docs.makie.org) backend such as CairoMakie,
installed separately.

## Quick start

The December 2007 Tealbook: a baseline forecast of GDP growth in 2008 with its 70% interval, six
alternative scenarios known only by their point forecasts, and five percentiles of the New York
Fed's predictive distribution as reference.

```julia
using ScenarioSynthesis, Distributions

tb = ScenarioSynthesis.Tealbook.dec2007      # inputs of the paper's case study, shipped with the package
tb.outlook_at_risk                           # [0.1, 0.25, 0.5, 0.75, 0.9] => [-1.69, 0.23, 1.84, 3.31, 4.8]
tb.baseline                                  # [0.15, 0.5, 0.85] => [0.1, 1.3, 2.5]
tb.scenarios                                 # Scenario("Credit crunch"; median = -0.35), ...

# Densities from the published percentiles.
reference = fit_skewt(tb.outlook_at_risk).distribution               # SkewT(2.68, 2.17, -0.51, 3.39)
baseline  = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution # SkewT(1.3, 1.146, 0.0, 50.0)

result = synthesize(reference, baseline, tb.scenarios)
```

```
Scenario synthesis: 8 components against the reference SkewT(2.683366464509734, 2.165890535013677, -0.5147642753066809, 3.3927067319280786)
                                        P15     P50     P85     ET%     IS%     EMR     MLE    Mode
 0  Baseline                           0.10    1.30    2.50   100.0    62.6   0.409   0.308   0.272
 1  Greater housing correction        -0.10    0.95    2.33    94.3    57.4   0.399   0.000   0.015
 2  Credit crunch                     -1.04   -0.35    1.98    28.8    30.9   0.363   0.076   0.083
 3  Stronger domestic demand           0.29    1.70    2.73    92.6    65.3   0.416   0.000   0.043
 4  With better export performance     0.37    1.90    2.85    84.2    65.2   0.419   0.308   0.272
 5  Greater cost pressure              0.05    1.20    2.45    99.5    61.3   0.406   0.000   0.017
 6  Market-based federal funds rate    0.22    1.55    2.64    97.0    64.7   0.414   0.000   0.026
 7  Backstop                          -1.04    1.38    2.85    56.4    67.1   0.432   0.308   0.272

    Synthesis (maximum likelihood)    -0.23    1.41    2.70            71.5   0.431
    Synthesis (posterior mode)        -0.22    1.40    2.69            71.2   0.430

ET%: effective sample size relative to the baseline; IS%: relative to the reference;
EMR: expected misclassification rate; MLE, Mode: maximum-likelihood and posterior-mode weights.
Scenario-set incompleteness (100 − IS% of the synthesis, posterior mode): 28.8%
Held at the weight of the baseline: With better export performance, Backstop
```

This is Table 4 of the paper. Of its 74 numbers, 67 are here to the printed digit, 6 within one
unit of the last digit, and one, the backstop's IS% (67.07 against 67.2), is 1.3 units away,
within the sampling error of the authors' simulation (see the methodology, §10.5). The `Mode`
column is the answer: the weights that make the mixture of baseline and scenarios closest to the
reference. The large weight
on the backstop — a synthetic, over-dispersed scenario — and the 28.8% say that the scenarios of
December 2007 left almost 30% of the risks in the reference uncovered.

```julia
result.mode.weights                    # posterior-mode weights, in the order of the table
1 - result.mode.ess                    # scenario-set incompleteness: 0.288
summary_table(result)                  # the table as columns, ready for DataFrame(...)

f = mixture(result)                    # the synthesis as a distribution
cdf(f, 0.0)                            # probability of negative growth: 0.18 (reference 0.22, baseline 0.13)
```

Options: `backstop = false`, `modal_baseline = false` (let scenarios outweigh the baseline),
`epsilon` (strength of the prior), `probs` (percentiles to report).

With a Makie backend loaded, the result is drawn in one call:

```julia
using CairoMakie
plot_synthesis(result)                 # reference, baseline and synthesis: densities and c.d.f.s
plot_scenarios(result)                 # each scenario's density over the baseline's, with its weight
save("synthesis.png", plot_synthesis(result; limits = (-6, 8)))
```

## Two papers

*Risks and Uncertainty in Monetary Policy* (2026) uses the same mixture, the same measure of
closeness and the same weights. What it changes is how a scenario known by its point forecast
becomes a density — the baseline **moved** to the forecast, where the first paper tilts it — and
the number of variables: growth and core inflation together, joined by a Gaussian copula. This
part came with version 0.2.0.

```julia
ru = ScenarioSynthesis.RisksAndUncertainty.dec2007     # the inputs of the second paper
ru.scenarios                                           # Scenario("Credit crunch"; median = -0.35, method = :shift), ...

# The baseline of that paper: the 70% interval centred on the staff forecast.
symmetric(target) = fit_skewt(target; fixed = (location = last(target)[2], shape = 0, dof = 50)).distribution
baseline = symmetric(ru.baseline)                      # SkewT(1.3, 1.146, 0.0, 50.0)

# Against the New York Fed's Blackbook of December 2007, without a backstop: the paper's first table.
result = synthesize(ru.blackbook, baseline, ru.scenarios; backstop = false)
residual_divergence(result)                            # 0.070: how far the synthesis stays from the reference

location_shift(baseline, -0.35)                        # the credit crunch: SkewT(-0.35, 1.146, 0.0, 50.0)
```

Two variables: a density for each and a correlation make a joint distribution, and `synthesize`
takes joint distributions like any others.

```julia
ru = ScenarioSynthesis.RisksAndUncertainty.dec2018
baseline = GaussianCopulaDistribution([symmetric(ru.baseline), symmetric(ru.baseline_inflation)],
                                      ru.correlation)
ru.joint_scenarios                                     # Scenario("Foreign slowdown"; median = [1.6, 1.7], method = :shift), ...

growth = fit_skewt(ru.outlook_at_risk).distribution
probs, cpi = ru.outlook_at_risk_cpi                    # the reference has CPI inflation, the Tealbook core PCE
core = ScenarioSynthesis.RisksAndUncertainty.core_pce_percentiles(cpi, ru.var_quantiles.cpi, ru.var_quantiles.core_pce)
inflation = fit_skewt(probs => core; fixed = (dof = ru.inflation_dof,)).distribution
reference = GaussianCopulaDistribution([growth, inflation], ru.correlation)

result = synthesize(reference, baseline, ru.joint_scenarios; backstop = false, variables = ru.variables)
plot_synthesis(result)                                 # regions of highest density, and each variable
plot_contours("Reference" => reference, "Synthesis" => mixture(result))
```

For two variables the computation is exact, on a grid, in about a second; `method =
MonteCarlo(n)` works on draws from the reference, as the paper does, in any number of variables.
The paper's three result tables have five panels, one for each reference, and print 100 numbers:
the package gives 80 to the printed digit and 12 more within one unit of the last digit. The
other eight, against the Tealbook reference of 2018 and in the joint analysis, are seven effective
sample sizes a tenth to four tenths of a point away and one misclassification rate, 0.137 for
0.1359. What the text of the paper leaves out or states differently from its own
computations — the strength of the prior above all, 0.05 in the text and `0.005 / K` in the
tables — is listed in the methodology, §14.

## Building blocks

**Scenarios.** A scenario is a name and what is known about it.

```julia
Scenario("Credit crunch"; median = -0.35)                         # a point forecast, taken as the median
Scenario("Credit crunch"; median = -0.35, band = (0.15, 0.85))    # plus the baseline's 70% band around it
Scenario("Credit crunch"; percentiles = [0.15, 0.5, 0.85] => [-1.6, -0.35, 0.9])
Scenario("Model B", Normal(1.2, 1.5))                             # a full predictive density
Scenario("Deep recession"; score = y -> y < 0, target = 0.8)      # an expected value: here a probability
Scenario("Credit crunch"; mean = -0.35)                           # a point forecast, taken as the mean
Scenario("Credit crunch"; median = -0.35, method = :shift)        # the baseline moved, not tilted (on main)
```

**Entropic tilting.** A scenario known by a few percentiles gets the density closest to the baseline
(in Kullback–Leibler divergence) that has those percentiles: the baseline rescaled piecewise.

```julia
crunch = tilt(baseline, 0.5 => -0.35)    # a distribution: pdf, cdf, quantile, rand
median(crunch)                           # -0.35
quantile(crunch, 0.85)                   # 1.98
tilting_ess(crunch)                      # 0.29: far from the baseline (1 would be no tilt at all)
mean(crunch), std(crunch)                # 0.29 and 1.43: a tilt on the median moves the mean much less
backstop(baseline, tb.scenarios)         # the backstop: lowest P15, median P50, highest P85 of the scenarios
```

The same works for the expected value of any function of the outcome — a *score* — with the tilt
found by Newton's method instead of a formula.

```julia
risk = tilt(baseline, (y -> y < 0) => 0.8)       # four chances in five of a contraction
cdf(risk, 0.0)                                   # 0.8 (0.13 under the baseline)
tilting_ess(risk)                                # 0.20

shifted = tilt(Normal(1.3, 1.1), identity => 0.5)    # a mean: here the same as Normal(0.5, 1.1)
tilt(baseline, identity => 0.5)                      # error: no such tilt exists
```

The last line fails on purpose. A tilt on the mean needs a baseline with light tails; for one with
Student-$t$ tails, like the baselines of the paper, the tilted density cannot be normalised, and a
number computed from a sample would be an artefact of its largest draws. Percentiles always
work. Other bounded scores, such as probabilities, always have a tilt, though quadrature cannot
always reach it (targets very far from what the baseline gives, some baselines whose density is
infinite at an end of their support), and the tilt is then refused.

**Redundant scenarios.** Two scenarios with the same point forecast, or a scenario whose forecast
is the baseline's, have the same density, and their weights are not separately meaningful.
`redundant` lists such pairs; nothing is dropped for you.

```julia
tb18 = ScenarioSynthesis.Tealbook.dec2018
baseline18 = fit_skewt(tb18.baseline; fixed = (dof = 50,)).distribution
everything = [tb18.scenarios; [Scenario(name; median = m) for (name, m) in tb18.excluded]]
redundant(baseline18, everything)
# (first = "Baseline", second = "Supply constraints", emr = 0.5)
# (first = "Baseline", second = "Lower oil prices", emr = 0.5)
# (first = "Supply constraints", second = "Lower oil prices", emr = 0.5)
```

These are the two scenarios the paper leaves out of its December 2018 analysis: both have the
baseline's point forecast. `redundant(result)` does the same for a finished synthesis, and the
printed result names such pairs.

**Skew-$t$ distribution.** `SkewT(ξ, ω, α, ν)` is the Azzalini–Capitanio skew-$t$ — location, scale,
shape, degrees of freedom — as a [Distributions.jl](https://github.com/JuliaStats/Distributions.jl)
univariate distribution. It is the family the paper uses for the reference and the baseline.

```julia
cdf(reference, 0.0)                      # probability of negative growth: 0.22
quantile.(reference, [0.10, 0.50, 0.90])
rand(reference, 5)
baseline + 0.5                           # location shift: still a SkewT
```

**Fitting to percentiles.** `fit_skewt` finds the skew-$t$ whose quantiles are closest to a few
published percentiles, and reports how well they determine it.

```julia
fit = fit_skewt([0.10, 0.25, 0.50, 0.75, 0.90] => [-1.69, 0.23, 1.84, 3.31, 4.80])
fit.distribution                         # SkewT(2.68, 2.17, -0.51, 3.39)
fit.rmse                                 # 0.0009: the five percentiles are reproduced to the third decimal
fit.dof_interval                         # degrees of freedom that fit within the tolerance: tails identified?

fit_skewt([0.15, 0.5, 0.85] => [1.2, 2.4, 3.9]; fixed = (dof = 50,))    # near-normal tails, skewed if the interval is
fit_skewt(probs => values; fixed = (shape = 0, dof = Inf))              # a normal distribution
```

**Concordance.** `emr` and `ess` measure how close a density is to the reference: the expected
misclassification rate (0.5 when the two coincide) and the importance-sampling effective sample size
(1 when they coincide). They are computed by deterministic quadrature, with no simulation noise.

```julia
emr(reference, baseline)                 # 0.409
ess(reference, baseline)                 # 0.626

# Several densities against one reference: discretise once, then evaluate any mixture.
design = discretize(reference, [baseline, crunch])
emr(design)                              # each density on its own
emr(design, [0.7, 0.3])                  # a mixture of them
```

**Monte Carlo.** The paper evaluates everything on a large sample from the reference, with
importance weights. `MonteCarlo` does the same, wherever a `method` is accepted. It is there to
compare with the paper and for problems quadrature cannot handle; for one variable, quadrature is
exact and faster.

```julia
using Random
draws = MonteCarlo(10^6; rng = Xoshiro(1))
emr(reference, baseline; method = draws)                 # about 0.4086; 0.4085 by quadrature
result = synthesize(reference, baseline, tb.scenarios; method = MonteCarlo(10^6; rng = Xoshiro(1)))

# What a sample cannot see: mass a density has where the reference has none.
captured_mass(discretize(Uniform(0, 1), [Uniform(0, 2)], MonteCarlo(10^4)))    # [0.5]
```

**Weights.** `synthesis_weights` finds the weights that make the mixture as close as possible to the
reference, on any design.

```julia
mode = synthesis_weights(design)                         # posterior mode (the paper's default)
mode.weights, mode.emr, 1 - mode.ess
synthesis_weights(design; epsilon = 0)                   # maximum likelihood: typically sparse
synthesis_weights(design; modal_baseline = false)        # the baseline may be outweighed
```

**Plots.** `plot_densities` and `plot_cdfs` draw any distributions, with the jumps of tilted
densities as vertical steps; the versions ending in `!` draw into a Makie axis of your own.

```julia
using CairoMakie
plot_densities("Reference" => reference, "Baseline" => baseline, "Credit crunch" => crunch)
plot_scenarios(baseline, tb.scenarios)                   # before any synthesis
```

## The method in brief

A policy institution has a **baseline** forecast $p_0(y)$, a set of **alternative scenarios**
$p_1(y),\dots$, and a statistical **reference** predictive density $p(y)$ (for example from a
Growth-at-Risk model). The synthesis is the mixture

$$
f(y\mid\alpha)=\sum_{j=0}^{J}\alpha_j\,p_j(y),\qquad \alpha_j\ge 0,\quad \sum_j\alpha_j=1 .
$$

Closeness to the reference is measured by the **expected misclassification rate** — how often an
optimal classifier confuses a draw from one density with a draw from the other:

$$
\pi_{pf}(\alpha)=\int\frac{f(y\mid\alpha)\,p(y)}{f(y\mid\alpha)+p(y)}\,dy\ \in\ (0,\,0.5],
$$

equal to 0.5 only when the two densities coincide. The weights are the posterior mode under a weak
Dirichlet prior,

$$
\alpha^*=\arg\max_{\alpha}\ \Big[\log\pi_{pf}(\alpha)+\epsilon\sum_{j=0}^{J}\log\alpha_j\Big],
$$

optionally requiring that no scenario outweighs the baseline. The weights quantify how concordant each
scenario is with the reference, relative to the others.

Scenarios are usually published only as point forecasts. Their densities are then obtained by
**entropic tilting**: the density closest to the baseline, in Kullback–Leibler divergence, that has
the scenario's median (or a set of percentiles). A synthetic, over-dispersed **backstop** scenario is
added to detect *scenario-set incompleteness* — risks the reference supports but no scenario covers —
and the effective sample size of the synthesis measures how incomplete the set is.

## Roadmap

In version 0.1.0, with a further page of documentation in 0.1.1:

- the skew-$t$ distribution and its fit to published percentiles;
- scenario densities from medians or sets of percentiles by entropic tilting, and from means,
  probabilities or other expected values, with their moments; the backstop; a diagnostic for
  redundant scenarios;
- the expected misclassification rate and the effective sample size, by deterministic quadrature
  and by Monte Carlo importance sampling;
- optimal weights: maximum likelihood and posterior mode, with or without the constraint that no
  scenario outweighs the baseline;
- the one-call synthesis and its table;
- plots as a Makie extension;
- the inputs of the paper's case study, the replication of its Tables 3 to 6 from them, and its
  Figures 1 to 5 redrawn;
- a documentation site, and tests on Julia 1.10 and the current release at every change.

How close the replication is: of the 264 numbers printed in the paper's Tables 4 to 6, the
package gives 226 to the printed digit and 26 more within one unit of the last digit. The other
12 are within the sampling error of the authors' own simulation. (For both papers the distance is
that between the published number and the exact value before rounding: half a unit of the last
printed digit or less, one unit or less, more.) One group is deliberately not
matched: the effective sample sizes of Table 5, which the paper's Monte Carlo estimate overstates
(by ten points for the baseline; see the methodology, §10.5).

In version 0.2.0 — the method of *Risks and Uncertainty in Monetary Policy*:

- scenarios as the baseline moved to a point forecast, and the residual divergence;
- joint distributions of several variables from a density for each and a Gaussian copula;
- the synthesis of several variables, on draws in any number of them and exactly for two;
- contour plots, and the plots of a synthesis for two variables;
- the inputs of that paper's case study, the replication of its tables, and its Figures 3 to 9
  redrawn.

In version 0.3.0 — the model behind the inputs of that paper:

- the Bayesian vector autoregression with which the second paper prepares its inputs (the
  correlation of its copula, the quantiles for its conversion of CPI into core PCE inflation):
  the priors of Giannone, Lenza and Primiceri (2015), with `fit_bvar`, `bvar_draws` and
  `bvar_forecast`. The package ships no data for it; its specification is
  [`docs/method/bvar.md`](docs/method/bvar.md);
- conditional forecasts of that model, on a linear combination of the path, given as a number
  or as a distribution: the second paper's conversion of forecast distributions for growth in
  annual averages into distributions for growth over four quarters.

Not implemented, and not planned for the moment:

- Entropic tilting of a joint density on percentiles of its variables, which the first paper
  describes and neither applies.

The order of work and the acceptance criteria are in
[`docs/method/implementation.md`](docs/method/implementation.md); what each release contains is
in [`CHANGELOG.md`](CHANGELOG.md).

## Development

Requires Julia 1.10 or later.

```bash
julia --project=. -e 'using Pkg; Pkg.test()'                 # whole suite
TI_TAGS=skewt julia --project=. -e 'using Pkg; Pkg.test()'   # test items with a given tag
TI_NAME=Aqua julia --project=. -e 'using Pkg; Pkg.test()'    # test items whose name matches
```

`scripts/replicate_paper.jl` prints the paper's Tables 4 to 6 next to three computations of them:
exact, on draws, and by the authors' own sampling procedure repeated several times.

```bash
julia --project=. scripts/replicate_paper.jl                 # 10^6 draws, 8 runs: about two minutes
```

`scripts/replicate_risks.jl` does the same for the second paper: its tables next to the exact
computation and to the paper's own, on draws from the reference, repeated.

```bash
julia --project=. scripts/replicate_risks.jl                 # 10^6 draws, 4 runs: about ten minutes
julia --project=. scripts/replicate_risks.jl 100000 3        # draws, runs: under a minute
```

`scripts/paper_figures.jl` redraws the first paper's Figures 1 to 5 and `scripts/risks_figures.jl`
the second paper's Figures 3 to 9. They and the documentation site use the environment in
`docs/`, which has the plotting packages. That environment needs Julia 1.11 or later. It finds
the package through its `[sources]` entry, which 1.10 does not read: there `Pkg.instantiate()`
stops with "expected package `ScenarioSynthesis` to be registered".

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'       # once
julia --project=docs scripts/paper_figures.jl                # PNG files into ./figures
julia --project=docs scripts/risks_figures.jl                # PNG files into ./figures
julia --project=docs docs/make.jl                            # the site, into docs/build
```

## Reference

Adrian, T., Giannone, D., Luciani, M. and West, M. (2025). *Scenario Synthesis and Macroeconomic Risk.*
[arXiv:2505.05193](https://arxiv.org/abs/2505.05193). Also Finance and Economics Discussion Series
2025-036, Board of Governors of the Federal Reserve System, <https://doi.org/10.17016/FEDS.2025.036>.

Adrian, T., Giannone, D., Luciani, M. and West, M. (2026). *Risks and Uncertainty in Monetary Policy.*
[arXiv:2606.16708](https://arxiv.org/abs/2606.16708). Also Finance and Economics Discussion Series
2026-061, Board of Governors of the Federal Reserve System.

Giannone, D., Lenza, M. and Primiceri, G. E. (2015). Prior selection for vector autoregressions.
*Review of Economics and Statistics* 97(2), 436–451.

This package is an independent implementation and is not affiliated with the authors or their
institutions.

## License

MIT — see [`LICENSE`](LICENSE).
