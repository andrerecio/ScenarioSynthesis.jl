# ScenarioSynthesis.jl

A Julia library implementing the **Scenario Synthesis** of Adrian, Giannone, Luciani and West
(*Scenario Synthesis and Macroeconomic Risk*, 2025): a way to connect the two tools policy institutions
use to describe macroeconomic risk — narrative *scenarios*, which come without probabilities, and
statistical *predictive distributions*, which come without narratives.

> **Status: work in progress.** The method of the paper works end to end for one outcome variable:
> scenario densities from point forecasts, the backstop scenario, the concordance measures, the
> optimal weights and the result table, all by deterministic quadrature. Not implemented yet:
> fitting the skew-$t$ densities to published percentiles (they are entered with their parameters
> for now), the Monte Carlo evaluator, plots, and several variables at once. The methodology is
> fully specified in [`docs/method/methodology.md`](docs/method/methodology.md) and the build plan,
> with what is done and what is not, is in
> [`docs/method/implementation.md`](docs/method/implementation.md).

## Quick start

The December 2007 Tealbook: a baseline forecast of GDP growth in 2008, six alternative scenarios
known only by their point forecasts, and the New York Fed's predictive distribution as reference.

```julia
using ScenarioSynthesis, Distributions

tb = ScenarioSynthesis.Tealbook.dec2007      # inputs of the paper's case study, shipped with the package
reference = tb.published.reference           # SkewT(2.7, 2.2, -0.5, 3.4)
baseline  = tb.published.baseline            # SkewT(1.3, 1.1, 0.0, 50.0)
tb.scenarios                                 # Scenario("Credit crunch"; median = -0.35), ...

result = synthesize(reference, baseline, tb.scenarios)
```

```
Scenario synthesis: 8 components against the reference SkewT(2.7, 2.2, -0.5, 3.4)
                                        P15     P50     P85     ET%     IS%     EMR     MLE    Mode
 0  Baseline                           0.15    1.30    2.45   100.0    59.5   0.398   0.305   0.271
 1  Greater housing correction        -0.05    0.95    2.29    93.8    54.6   0.390   0.000   0.015
 2  Credit crunch                     -1.00   -0.35    1.95    26.0    29.3   0.356   0.086   0.092
 3  Stronger domestic demand           0.34    1.70    2.68    92.0    62.1   0.406   0.000   0.040
 4  With better export performance     0.41    1.90    2.81    83.0    62.0   0.409   0.305   0.271
 5  Greater cost pressure              0.09    1.20    2.40    99.5    58.3   0.396   0.000   0.016
 6  Market-based federal funds rate    0.27    1.55    2.59    96.8    61.6   0.404   0.000   0.024
 7  Backstop                          -1.00    1.38    2.81    53.0    64.6   0.424   0.305   0.271

    Synthesis (maximum likelihood)    -0.20    1.41    2.65            68.8   0.423
    Synthesis (posterior mode)        -0.20    1.40    2.64            68.5   0.422

ET%: effective sample size relative to the baseline; IS%: relative to the reference;
EMR: expected misclassification rate; MLE, Mode: maximum-likelihood and posterior-mode weights.
Scenario-set incompleteness (100 − IS% of the synthesis, posterior mode): 31.5%
Held at the weight of the baseline: With better export performance, Backstop
```

This is Table 4 of the paper, up to the rounding of the published parameters (the tests reproduce
the table itself, with the baseline scale that the published percentiles imply). The `Mode` column
is the answer: the weights that make the mixture of baseline and scenarios closest to the
reference. The large weight on the backstop — a synthetic, over-dispersed scenario — and the
31.5% say that the scenarios of December 2007 left a third of the risks in the reference uncovered.

```julia
result.mode.weights                    # posterior-mode weights, in the order of the table
1 - result.mode.ess                    # scenario-set incompleteness: 0.315
summary_table(result)                  # the table as columns, ready for DataFrame(...)

f = mixture(result)                    # the synthesis as a distribution
cdf(f, 0.0)                            # probability of negative growth: 0.18 (reference 0.22, baseline 0.12)
```

Options: `backstop = false`, `modal_baseline = false` (let scenarios outweigh the baseline),
`epsilon` (strength of the prior), `probs` (percentiles to report).

## Building blocks

**Scenarios.** A scenario is a name and what is known about it.

```julia
Scenario("Credit crunch"; median = -0.35)                         # a point forecast, taken as the median
Scenario("Credit crunch"; median = -0.35, band = (0.15, 0.85))    # plus the baseline's 70% band around it
Scenario("Credit crunch"; percentiles = [0.15, 0.5, 0.85] => [-1.6, -0.35, 0.9])
Scenario("Model B", Normal(1.2, 1.5))                             # a full predictive density
```

**Entropic tilting.** A scenario known by a few percentiles gets the density closest to the baseline
(in Kullback–Leibler divergence) that has those percentiles: the baseline rescaled piecewise.

```julia
crunch = tilt(baseline, 0.5 => -0.35)    # a distribution: pdf, cdf, quantile, rand
median(crunch)                           # -0.35
quantile(crunch, 0.85)                   # 1.95
tilting_ess(crunch)                      # 0.26: far from the baseline (1 would be no tilt at all)
backstop(baseline, tb.scenarios)         # the backstop: lowest P15, median P50, highest P85 of the scenarios
```

**Skew-$t$ distribution.** `SkewT(ξ, ω, α, ν)` is the Azzalini–Capitanio skew-$t$ — location, scale,
shape, degrees of freedom — as a [Distributions.jl](https://github.com/JuliaStats/Distributions.jl)
univariate distribution. It is the family the paper uses for the reference and the baseline.

```julia
cdf(reference, 0.0)                      # probability of negative growth: 0.22
quantile.(reference, [0.10, 0.50, 0.90])
rand(reference, 5)
baseline + 0.5                           # location shift: still a SkewT
```

**Concordance.** `emr` and `ess` measure how close a density is to the reference: the expected
misclassification rate (0.5 when the two coincide) and the importance-sampling effective sample size
(1 when they coincide). They are computed by deterministic quadrature, with no simulation noise.

```julia
emr(reference, baseline)                 # 0.398
ess(reference, baseline)                 # 0.595

# Several densities against one reference: discretise once, then evaluate any mixture.
design = discretize(reference, [baseline, crunch])
emr(design)                              # each density on its own
emr(design, [0.7, 0.3])                  # a mixture of them
```

**Weights.** `synthesis_weights` finds the weights that make the mixture as close as possible to the
reference, on any design.

```julia
mode = synthesis_weights(design)                         # posterior mode (the paper's default)
mode.weights, mode.emr, 1 - mode.ess
synthesis_weights(design; epsilon = 0)                   # maximum likelihood: typically sparse
synthesis_weights(design; modal_baseline = false)        # the baseline may be outweighed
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

Done: the skew-$t$ distribution; EMR and effective sample size by deterministic quadrature; optimal
weights (maximum likelihood and posterior mode, with or without the constraint that no scenario
outweighs the baseline); scenario densities from medians or sets of percentiles by entropic tilting;
the backstop; the one-call synthesis and its table; the inputs of the paper's case study; and the
replication of the paper's Tables 4 and 6 from the published parameters.

Still to come:

- Fit of the skew-$t$ to a handful of published percentiles, and with it the replication of the
  paper's tables from the raw percentiles.
- Monte Carlo importance sampling, the paper's own evaluator (any dimension).
- Entropic tilting on general scores, and a diagnostic for redundant scenarios.
- Plots as a Makie extension; documentation site.
- Several outcome variables at once.

The order of work and the acceptance criteria are in
[`docs/method/implementation.md`](docs/method/implementation.md).

## Development

Requires Julia 1.10 or later.

```bash
julia --project=. -e 'using Pkg; Pkg.test()'                 # whole suite
TI_TAGS=skewt julia --project=. -e 'using Pkg; Pkg.test()'   # test items with a given tag
TI_NAME=Aqua julia --project=. -e 'using Pkg; Pkg.test()'    # test items whose name matches
```

## Reference

Adrian, T., Giannone, D., Luciani, M. and West, M. (2025). *Scenario Synthesis and Macroeconomic Risk.*
[arXiv:2505.05193](https://arxiv.org/abs/2505.05193). Also Finance and Economics Discussion Series
2025-036, Board of Governors of the Federal Reserve System, <https://doi.org/10.17016/FEDS.2025.036>.

This package is an independent implementation and is not affiliated with the authors or their
institutions.

## License

MIT — see [`LICENSE`](LICENSE).
