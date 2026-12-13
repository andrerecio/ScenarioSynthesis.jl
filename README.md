# ScenarioSynthesis.jl

[![CI](https://github.com/andrerecio/ScenarioSynthesis.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/andrerecio/ScenarioSynthesis.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/andrerecio/ScenarioSynthesis.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/andrerecio/ScenarioSynthesis.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![Documentation, stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/)
[![Documentation, dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://andrerecio.github.io/ScenarioSynthesis.jl/dev/)

A Julia library implementing the **Scenario Synthesis** of Adrian, Giannone, Luciani and West: a
way to connect the two tools policy institutions use to describe macroeconomic risk — narrative
*scenarios*, which come without probabilities, and statistical *predictive distributions*, which
come without narratives.

Given a reference predictive distribution, a baseline forecast and a set of alternative
scenarios, the package finds the weights on the baseline and the scenarios that make their
mixture as close as possible to the reference, and measures how much of the risk in the
reference no scenario covers.

It implements two of the authors' papers on the method:

- *Scenario Synthesis and Macroeconomic Risk* (2025): scenarios as the baseline tilted to a
  point forecast, one variable;
- *Risks and Uncertainty in Monetary Policy* (2026): scenarios as the baseline moved to a point
  forecast, and growth and inflation jointly.

The tables of both are reproduced from their raw inputs, which are shipped with the package. A
third paper, *Predictive Concordance for Parameter Optimisation and Mixture Synthesis* (2026),
treats the measure of closeness and the weights in general, for any family of distributions with
parameters. The package's measure and weights are the same; that paper's example is not
reproduced.

**Documentation:** <https://andrerecio.github.io/ScenarioSynthesis.jl/stable/>

## Installation

The package is not registered. From the Julia package prompt (`]`):

```
pkg> add https://github.com/andrerecio/ScenarioSynthesis.jl#v0.4.0
```

Without `#v0.4.0` you get the current state of `main`. Julia 1.10 or later. Plots need a
[Makie](https://docs.makie.org) backend such as CairoMakie, installed separately.

## Quick start

The December 2007 Tealbook: a baseline forecast of GDP growth in 2008 with its 70% interval, six
alternative scenarios known only by their point forecasts, and five percentiles of the New York
Fed's predictive distribution as reference.

```julia
using ScenarioSynthesis, Distributions

tb = ScenarioSynthesis.Tealbook.dec2007      # the inputs of the paper's case study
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
within the sampling error of the authors' simulation.

The `Mode` column is the answer: the weights that make the mixture of baseline and scenarios
closest to the reference. The large weight on the backstop — a synthetic, over-dispersed
scenario — and the 28.8% say that the scenarios of December 2007 left almost 30% of the risks in
the reference uncovered.

```julia
result.mode.weights                    # posterior-mode weights, in the order of the table
1 - result.mode.ess                    # scenario-set incompleteness: 0.288
summary_table(result)                  # the table as columns, ready for DataFrame(...)

f = mixture(result)                    # the synthesis as a distribution
cdf(f, 0.0)                            # probability of negative growth: 0.18 (reference 0.22, baseline 0.13)

using CairoMakie
plot_synthesis(result)                 # reference, baseline and synthesis: densities and c.d.f.s
plot_scenarios(result)                 # each scenario's density over the baseline's, with its weight
```

Options of `synthesize`: `backstop = false`, `modal_baseline = false` (let scenarios outweigh the
baseline), `epsilon` (strength of the prior), `probs` (percentiles to report), `method =
MonteCarlo(n)` (on draws from the reference, as the papers do, instead of quadrature).

A set of scenarios with no baseline among them, such as the three of the Bank of England's
Monetary Policy Report of April 2026, is synthesised by `synthesize(reference, scenarios)`: the
scenarios are distributions, none is set apart, and there is neither the requirement on the
baseline nor a backstop.

## The second paper

*Risks and Uncertainty in Monetary Policy* uses the same mixture, the same measure of closeness
and the same weights. It changes how a point forecast becomes a density — the baseline **moved**
to the forecast, where the first paper tilts it — and takes growth and core inflation together,
joined by a Gaussian copula.

```julia
ru = ScenarioSynthesis.RisksAndUncertainty.dec2007     # the inputs of the second paper
ru.scenarios                                           # Scenario("Credit crunch"; median = -0.35, method = :shift), ...

# The baseline of that paper: the 70% interval centred on the staff forecast.
symmetric(target) = fit_skewt(target; fixed = (location = last(target)[2], shape = 0, dof = 50)).distribution
baseline = symmetric(ru.baseline)                      # SkewT(1.3, 1.146, 0.0, 50.0)

# Against the New York Fed's Blackbook of December 2007, without a backstop: the paper's first table.
result = synthesize(ru.blackbook, baseline, ru.scenarios; backstop = false)
residual_divergence(result)                            # 0.070: how far the synthesis stays from the reference
```

For two variables, a density for each and a correlation make a joint distribution, and
`synthesize` takes joint distributions like any others:

```julia
ru = ScenarioSynthesis.RisksAndUncertainty.dec2018
baseline = GaussianCopulaDistribution([symmetric(ru.baseline), symmetric(ru.baseline_inflation)],
                                      ru.correlation)
# `reference`: built the same way from the reference of each variable (see the documentation)
result = synthesize(reference, baseline, ru.joint_scenarios; backstop = false, variables = ru.variables)
plot_contours("Reference" => reference, "Synthesis" => mixture(result))
```

The computation is exact for two variables, on a grid, and on draws in any number of them.

## What else is in the package

Each part can be used on its own. The
[guide](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/guide/) shows them one by one.

```julia
# Scenarios: a name and what is known about it.
Scenario("Credit crunch"; median = -0.35)                         # a point forecast, taken as the median
Scenario("Credit crunch"; percentiles = [0.15, 0.5, 0.85] => [-1.6, -0.35, 0.9])
Scenario("Deep recession"; score = y -> y < 0, target = 0.8)      # a probability, or any expected value
Scenario("Model B", Normal(1.2, 1.5))                             # a full predictive density

# Entropic tilting: the density closest to the baseline that has the given features.
crunch = tilt(baseline, 0.5 => -0.35)                             # a distribution: pdf, cdf, quantile, rand
risk   = tilt(baseline, (y -> y < 0) => 0.8)                      # four chances in five of a contraction

# Concordance with the reference, and the weights, on any set of densities.
emr(reference, baseline)                                          # expected misclassification rate: 0.409
ess(reference, baseline)                                          # effective sample size: 0.626
design = discretize(reference, [baseline, crunch])
synthesis_weights(design)                                         # posterior mode; `epsilon = 0` for maximum likelihood

redundant(baseline, tb.scenarios)                                 # scenarios that cannot be told apart
```

Also: the Bayesian vector autoregression with which the second paper prepares its inputs
(`fit_bvar`, `bvar_draws`, `bvar_forecast`, with forecasts given a condition), without its data.

In the documentation:

| Page | What it covers |
|---|---|
| [The case study of the paper](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/case_study/) | the first paper step by step, with its tables and figures |
| [A new forecast round: November 2019](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/tealbook_2019/) | the method on a Tealbook the paper does not cover |
| [The second paper](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/risks_and_uncertainty/) | location shifts and two variables, with its tables |
| [Building blocks](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/guide/) | scenarios, tilting, the skew-$t$ distribution, concordance, weights |
| [The vector autoregression](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/bvar/) | estimation, forecasts, forecasts given a condition |
| [Plots](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/plots/) | the plotting functions |
| [Method](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/methodology/) | formulas, inputs, published tables, and what differs between each paper and its code |
| [Reference](https://andrerecio.github.io/ScenarioSynthesis.jl/stable/api/) | every exported name |

## The method in brief

A policy institution has a **baseline** forecast $p_0(y)$, **alternative scenarios**
$p_1(y),\dots$, and a statistical **reference** predictive density $p(y)$, for example from a
Growth-at-Risk model. The synthesis is the mixture

$$
f(y\mid\alpha)=\sum_{j=0}^{J}\alpha_j\,p_j(y),\qquad \alpha_j\ge 0,\quad \sum_j\alpha_j=1 ,
$$

with the weights that bring it closest to the reference. Closeness is the **expected
misclassification rate**, the expected posterior probability of the wrong density for a draw
from one of the two, each equally likely a priori:

$$
\pi_{pf}(\alpha)=\int\frac{f(y\mid\alpha)\,p(y)}{f(y\mid\alpha)+p(y)}\,dy\ \in\ (0,\,0.5],
$$

equal to 0.5 only when the two coincide. The weights are the posterior mode under a weak
Dirichlet prior,

$$
\alpha^*=\arg\max_{\alpha}\ \Big[\log\pi_{pf}(\alpha)+\epsilon\sum_{j=0}^{J}\log\alpha_j\Big],
$$

optionally with no scenario outweighing the baseline.

Scenarios are usually published only as point forecasts. Their densities come from **entropic
tilting** — the density closest to the baseline, in Kullback–Leibler divergence, that has the
scenario's median — or, in the second paper, from moving the baseline to the forecast. A
synthetic, over-dispersed **backstop** scenario detects *scenario-set incompleteness*: risks the
reference supports and no scenario covers.

## Replication

| Paper | Printed numbers | To the printed digit | Within one unit of the last digit | Further away |
|---|---|---|---|---|
| *Scenario Synthesis and Macroeconomic Risk*, Tables 4 to 6 | 264 | 226 | 26 | 12 |
| *Risks and Uncertainty in Monetary Policy*, three result tables | 100 | 80 | 12 | 8 |

The distance is that between the published number and the package's exact value before
rounding. The published tables are computed on simulated draws: the twelve of the first paper are
within the sampling error of the authors' simulation; the eight of the second are seven
effective sample sizes a tenth to four tenths of a point away and one misclassification rate,
0.137 for 0.1359. The
[method](docs/method/methodology.md) gives the details (§10.5, §13.5) and lists what each paper
states differently from its own computations (§11, §14).

Not implemented: entropic tilting of a joint density on percentiles of its variables, which the
first paper describes and neither applies.

## Development

```bash
julia --project=. -e 'using Pkg; Pkg.test()'                 # whole suite
TI_TAGS=skewt julia --project=. -e 'using Pkg; Pkg.test()'   # test items with a given tag
TI_NAME=Aqua julia --project=. -e 'using Pkg; Pkg.test()'    # test items whose name matches

julia --project=. scripts/replicate_paper.jl                 # the first paper's tables: about two minutes
julia --project=. scripts/replicate_risks.jl                 # the second paper's tables: about ten minutes
```

The figures and the documentation site use the environment in `docs/`, which needs Julia 1.11
or later:

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'       # once
julia --project=docs scripts/paper_figures.jl                # the first paper's Figures 1 to 5, into ./figures
julia --project=docs scripts/risks_figures.jl                # the second paper's Figures 3 to 9
julia --project=docs docs/make.jl                            # the site, into docs/build
```

The specification of the method is in [`docs/method/`](docs/method/), and what each release
contains in [`CHANGELOG.md`](CHANGELOG.md).

## References

Adrian, T., Giannone, D., Luciani, M. and West, M. (2025). *Scenario Synthesis and Macroeconomic Risk.*
[arXiv:2505.05193](https://arxiv.org/abs/2505.05193). Also Finance and Economics Discussion Series
2025-036, Board of Governors of the Federal Reserve System, <https://doi.org/10.17016/FEDS.2025.036>.
The authors' MATLAB replication files are on
[Matteo Luciani's site](https://sites.google.com/site/lucianimatteo/matlab-codes).

Adrian, T., Giannone, D., Luciani, M. and West, M. (2026). *Predictive Concordance for Parameter
Optimisation and Mixture Synthesis.* [arXiv:2606.14382](https://arxiv.org/abs/2606.14382).

Adrian, T., Giannone, D., Luciani, M. and West, M. (2026). *Risks and Uncertainty in Monetary Policy.*
[arXiv:2606.16708](https://arxiv.org/abs/2606.16708). Also Finance and Economics Discussion Series
2026-061, Board of Governors of the Federal Reserve System, <https://doi.org/10.17016/FEDS.2026.061>.
The authors' MATLAB replication package is
[on GitHub](https://github.com/matteoluciani81/RiskAndUncertaintyInMonetaryPolicy---Replication-Files).

Giannone, D., Lenza, M. and Primiceri, G. E. (2015). Prior selection for vector autoregressions.
*Review of Economics and Statistics* 97(2), 436–451.

This package is an independent implementation and is not affiliated with the authors or their
institutions. It contains none of the papers, of the authors' code or of the Federal Reserve
documents it is compared with: the method cites them, and its
[first section](docs/method/methodology.md#1-sources-and-notation) gives where each is published.

## License

MIT — see [`LICENSE`](LICENSE).
