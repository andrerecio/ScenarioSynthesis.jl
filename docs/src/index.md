# ScenarioSynthesis.jl

A Julia library implementing the **Scenario Synthesis** of Adrian, Giannone, Luciani and West
(*Scenario Synthesis and Macroeconomic Risk*, 2025,
[arXiv:2505.05193](https://arxiv.org/abs/2505.05193)): a way to connect the two tools policy
institutions use to describe macroeconomic risk — narrative *scenarios*, which come without
probabilities, and statistical *predictive distributions*, which come without narratives.

Given a reference predictive distribution, a baseline forecast and a set of alternative scenarios,
the package finds the weights on the baseline and the scenarios that make their mixture as close
as possible to the reference, and measures how much of the risk in the reference no scenario
covers.

It also implements the authors' second paper on the method, *Risks and Uncertainty in Monetary
Policy* (2026, [arXiv:2606.16708](https://arxiv.org/abs/2606.16708)): scenarios as the baseline
moved to a point forecast, and the joint analysis of growth and inflation.

A third paper, *Predictive Concordance for Parameter Optimisation and Mixture Synthesis* (2026,
[arXiv:2606.14382](https://arxiv.org/abs/2606.14382)), treats the measure of closeness and the
weights in general, for any family of distributions with parameters. The package's measure and
weights are the same; that paper's example is not reproduced.

## Installation

The package is not registered. From the Julia package prompt:

```
pkg> add https://github.com/andrerecio/ScenarioSynthesis.jl
```

It requires Julia 1.10 or later. Plots need a [Makie](https://docs.makie.org) backend, such as
CairoMakie, installed separately.

## Quick start

The December 2007 Tealbook of the Federal Reserve Board: a baseline forecast of GDP growth in 2008
with its 70% interval, six alternative scenarios known only by their point forecasts, and five
percentiles of the New York Fed's predictive distribution as reference. These inputs are shipped
with the package.

```@example quick
using ScenarioSynthesis, Distributions

tb = ScenarioSynthesis.Tealbook.dec2007
reference = fit_skewt(tb.outlook_at_risk).distribution               # from five percentiles
baseline  = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution # from the forecast and its interval

result = synthesize(reference, baseline, tb.scenarios)
```

This is Table 4 of the paper. Of its 74 numbers, 67 are here to the printed digit, 6 within one
unit of the last digit, and one, the backstop's IS% (67.07 against 67.2), is 1.3 units away,
within the sampling error of the authors' simulation ([method](methodology.md), section 10.5).
The `Mode` column is the answer: the weights that make the mixture of baseline and scenarios
closest to the reference. The large weight
on the backstop — a synthetic, over-dispersed scenario added by the method — and the 28.8% in the
last lines say that the scenarios of December 2007 left almost 30% of the risks in the reference
uncovered.

```@example quick
using CairoMakie
plot_synthesis(result; limits = (-6, 8))
```

The synthesis is a distribution like any other:

```@example quick
f = mixture(result)
cdf(f, 0.0), cdf(reference, 0.0), cdf(baseline, 0.0)    # probability of negative growth
```

## The method in brief

A policy institution has a **baseline** forecast ``p_0(y)``, a set of **alternative scenarios**
``p_1(y),\dots``, and a statistical **reference** predictive density ``p(y)``, for example from a
Growth-at-Risk model. The synthesis is the mixture

```math
f(y\mid\alpha)=\sum_{j=0}^{J}\alpha_j\,p_j(y),\qquad \alpha_j\ge 0,\quad \sum_j\alpha_j=1 .
```

Closeness to the reference is measured by the **expected misclassification rate** — the
expected posterior probability of the wrong density for a draw from one of the two, each equally
likely a priori:

```math
\pi_{pf}(\alpha)=\int\frac{f(y\mid\alpha)\,p(y)}{f(y\mid\alpha)+p(y)}\,dy\ \in\ (0,\,0.5],
```

equal to 0.5 only when the two densities coincide. The weights are the posterior mode under a
weak Dirichlet prior,

```math
\alpha^*=\arg\max_{\alpha}\ \Big[\log\pi_{pf}(\alpha)+\epsilon\sum_{j=0}^{J}\log\alpha_j\Big],
```

optionally requiring that no scenario outweighs the baseline. A set of scenarios with no
baseline among them is synthesised in the same way, without that requirement
([Scenarios without a baseline](@ref)).

Scenarios are usually published only as point forecasts. Their densities are then obtained by
**entropic tilting**: the density closest to the baseline, in Kullback–Leibler divergence, that
has the scenario's median, or a set of percentiles, or any other expected value. A synthetic,
over-dispersed **backstop** scenario is added to detect *scenario-set incompleteness* — risks the
reference supports but no scenario covers — and the effective sample size of the synthesis
measures how incomplete the set is.

The second paper builds the scenario densities differently — each is the baseline **moved** to
the scenario's forecast, with its width and tails unchanged — and takes ``y`` to be a pair,
growth and inflation, with joint densities made of a density for each variable and a Gaussian
copula. Mixture, criterion and weights are the same.

## Where to go next

- [The case study of the paper](case_study.md): the first paper's analysis step by step, with
  its tables and figures.
- [A new forecast round: November 2019](tealbook_2019.md): the method on a Tealbook the paper
  does not cover.
- [The second paper](risks_and_uncertainty.md): location shifts, and growth and inflation
  jointly, with its tables.
- [Building blocks](guide.md): scenarios, tilting, the skew-``t`` distribution, concordance and
  weights, each on its own.
- [The vector autoregression](bvar.md): the model behind the second paper's inputs, on simulated
  data.
- [Plots](plots.md): the plotting functions.
- [Method](methodology.md): the formulas, the inputs and the published tables of both papers.
- [Reference](api.md): every exported name.

## Citation

Adrian, T., Giannone, D., Luciani, M. and West, M. (2025). *Scenario Synthesis and Macroeconomic
Risk.* [arXiv:2505.05193](https://arxiv.org/abs/2505.05193). Also Finance and Economics
Discussion Series 2025-036, Board of Governors of the Federal Reserve System,
<https://doi.org/10.17016/FEDS.2025.036>. The authors' MATLAB replication files are on
[Matteo Luciani's site](https://sites.google.com/site/lucianimatteo/matlab-codes).

Adrian, T., Giannone, D., Luciani, M. and West, M. (2026). *Predictive Concordance for Parameter
Optimisation and Mixture Synthesis.* [arXiv:2606.14382](https://arxiv.org/abs/2606.14382).

Adrian, T., Giannone, D., Luciani, M. and West, M. (2026). *Risks and Uncertainty in Monetary
Policy.* [arXiv:2606.16708](https://arxiv.org/abs/2606.16708). Also Finance and Economics
Discussion Series 2026-061, Board of Governors of the Federal Reserve System,
<https://doi.org/10.17016/FEDS.2026.061>. The authors' MATLAB replication package is
[on GitHub](https://github.com/matteoluciani81/RiskAndUncertaintyInMonetaryPolicy---Replication-Files).

This package is an independent implementation and is not affiliated with the authors or their
institutions. It contains none of the papers, of the authors' code or of the Federal Reserve
documents it is compared with: the [method](methodology.md) cites them, and its first section
gives where each is published.
