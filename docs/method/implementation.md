# Implementation requirements and build plan

What is needed to write the complete `ScenarioSynthesis.jl`, and in which order. The method itself is
specified in [`methodology.md`](methodology.md); section and equation numbers below (§, (x.y)) refer to
it, and [P], [M] are the sources defined in its §1: the paper *Scenario Synthesis and Macroeconomic
Risk* (arXiv:2505.05193 / FEDS 2025-036) and the authors' MATLAB replication files. [P2] and [M2]
are the second paper by the same authors, *Risks and Uncertainty in Monetary Policy*
(arXiv:2606.16708 / FEDS 2026-061), and its replication package; the package implements both
papers, by the author's decision of 2 December 2026 (until then the second was not a source).

**Status: milestones M1 (the skew-$t$ distribution), M2 (evaluation design, quadrature evaluator,
EMR and ESS), M3 (the weight optimiser) and M4 (entropic tilting on percentiles, backstop, scenario
interface, one-call synthesis and result table, case-study inputs), M5 (skew-$t$ fit to
percentiles; [P] Tables 3–6 from the raw inputs) and M6 (Monte Carlo evaluator; the authors'
sample-based procedure as a replication script) and M7 (entropic tilting on general scores; the
redundancy diagnostic) and M8 (plots as a Makie extension, the figures of [P], the documentation
site, continuous integration) are implemented and tested; the method of [P] runs end to end in one
dimension, from published percentiles to the result table and its figures, by quadrature or on
draws. M10 (scenarios as the baseline moved to a point forecast, the residual divergence, the
inputs of [P2] and its two result tables for one variable), M11 (joint distributions from marginals
and a Gaussian copula, the Monte Carlo evaluator in any number of variables, the synthesis of
several variables), M12 (a deterministic evaluator for two variables; the bivariate table of
[P2]), M13 (contour plots and the two-variable forms of the figures) and M14 (replication
scripts for the tables and the figures of [P2]) are implemented and
tested: the method of [P2] runs end to end and reproduces its three result tables. M9 is not
started, and is on hold by the author's decision of 3 December 2026. The vector autoregression
behind the inputs of [P2] was added in 0.3.0 (the author's decision of 3 December 2026): M15 and M16,
its estimation and its predictive simulation, are implemented and tested; M17, the objects
of [P2] for December 2018, has been run locally on the authors' data and agrees in spreads and
correlations but not in the centre of three forecasts (bvar §12.1); M18, conditional forecasts,
is implemented and tested, and the conversion of the references of December 2007 that uses
them has been run locally: the shape of the authors' references, 0.12 and 0.06 lower (bvar
§12.2). The authors' own code, run on the same data, gives the package's numbers in both cases:
the differences are between their saved results and their shipped code (bvar §12.3). Its specification is a
document of its own, [`bvar.md`](bvar.md).** API names for the remaining milestones are *planned* and may change.

This plan merges two independent designs: the one drafted while writing the methodology, and a separate
design review. Where they disagreed, the choice and the reason are in
[§9](#9-design-choices-and-alternatives-considered).

## Contents

1. [Scope](#1-scope)
2. [Components](#2-components)
3. [Planned public API](#3-planned-public-api)
4. [Numerical methods](#4-numerical-methods)
5. [Dependencies](#5-dependencies)
6. [Layout](#6-layout)
7. [Data](#7-data)
8. [Tests and replication targets](#8-tests-and-replication-targets)
9. [Design choices and alternatives considered](#9-design-choices-and-alternatives-considered)
10. [Milestones](#10-milestones)
11. [Open questions](#11-open-questions)

---

## 1. Scope

A general-purpose library for the method of [P], not a port of the MATLAB script:

- **Any** reference, baseline and scenario densities supplied by the user.
- Scenario densities from partial information by entropic tilting of the baseline (medians, sets of
  percentiles, general scores); fully specified scenario densities used as they are.
- Backstop scenario.
- Concordance (EMR, ESS), optimal weights (maximum likelihood and posterior mode, with or without the
  modal-baseline constraint), incompleteness diagnostics.
- Replication of the case study of [P]: Tables 1–6 and Figures 1–5.

The paper's application is univariate. The core (evaluation design, concordance, optimiser, Monte
Carlo evaluator) is written so that it does not assume a scalar outcome; multivariate tilting on
per-dimension percentiles (methodology §9) comes last and has no published target.

And for the method of [P2] (methodology §12–§14):

- Scenario densities as the baseline moved to a point forecast, next to tilting and selectable
  scenario by scenario.
- Joint distributions of several variables from any marginals and a Gaussian copula; scenarios
  as point forecasts for each variable.
- The synthesis of several variables: on draws from the reference in any dimension, as in [P2],
  and deterministically for two.
- The residual divergence.
- Replication of the case study of [P2]: its three result tables, five panels with one reference each.

Before the synthesis [P2] prepares inputs with a large Bayesian vector autoregression: the copula
correlation and the conversions of methodology §12.7. Until 3 December 2026 that was out of
scope and its results were inputs. The model is now part of the package
([`bvar.md`](bvar.md), milestones M15–M18); its data are not, so the inputs stay shipped as the
authors' numbers. On the authors' data the model matches the authors' shipped code, which does
not reproduce their saved results (bvar §12): the package's own correlation and conversions
would cost the tables their digits. Still out of scope: the reading of the Blackbook chart.

## 2. Components

| # | Component | Purpose | Spec |
|---|---|---|---|
| C1 | Skew-$t$ distribution | density, c.d.f., quantile, sampling, moments; $\nu=\infty$ skew-normal | §5.1 |
| C2 | Quantile-matching fit | skew-$t$ from a few published percentiles, with fixable parameters | §5.2 |
| C3 | Entropic tilting | closed form for percentile regions; Newton for general scores; tilted density with c.d.f. and quantiles | §6.2–6.3 |
| C4 | Backstop and redundancy | backstop from scenario percentiles; redundancy diagnostic | §6.4, §7 |
| C5 | Evaluation design | nodes, base probabilities, component masses — by quadrature (1-D) or Monte Carlo (any dimension) | §8 |
| C6 | Concordance | EMR, ESS, captured mass, per-component values | §3 |
| C7 | Weight optimiser | objective (4.2)–(4.3), derivatives (4.5)–(4.7), any $\epsilon\ge 0$, optional modal constraint | §4 |
| C8 | Front end and results | scenario description, one-call `synthesize`, result object, paper-style table | §8, §10.4 |
| C9 | Data | Tealbook inputs and published parameters | §10.1–10.3 |
| C10 | Plots | density / c.d.f. comparisons as in [P, Fig. 1–4] (Makie extension) | — |
| C11 | Replication | scripts and tests for [P] Tables 3–6 | §10.4 |
| C12 | Multivariate tilting | per-dimension percentile scores by Newton | §9 |
| C13 | Location shift | a scenario as the baseline moved to its point forecast; residual divergence | §12.2–12.3 |
| C14 | Joint distributions | marginals and a Gaussian copula: density, draws, moving every marginal | §12.4 |
| C15 | Evaluation of several variables | Monte Carlo in any dimension; a grid for two variables; the synthesis, its table and backstop | §12.5–12.6 |
| C16 | Data and replication of [P2] | inputs, the CPI-to-core-PCE conversion, the three result tables | §12.7, §13 |
| C17 | Plots of two variables | regions of highest density; the synthesis and the scenarios for two variables | — |

## 3. Planned public API

Signatures only; names provisional.

```julia
# C1–C2  distributions                              (built, M1 and M5)
SkewT(ξ, ω, α, ν)                                   # <: ContinuousUnivariateDistribution
fit_skewt(probs => quantiles; fixed = (;), lower = (;), upper = (;), tolerance = 0.005)
                                                    # -> SkewTFit: distribution, fitted, residuals, rmse, fixed,
                                                    #    at_bound, profile, dof_interval, converged
                                                    # parameter names: location, scale, shape, dof

# C3–C4  scenarios                                  (built, M4)
Scenario(name, dist)                                # fully specified density (a continuous univariate distribution)
Scenario(name; median = m)                          # point forecast as median  -> entropic tilt of the baseline
Scenario(name; median = m, band = (0.15, 0.85))     # median with the baseline's band around it, (6.5)
Scenario(name; percentiles = probs => values)       # several percentiles       -> entropic tilt of the baseline
scenario_density(baseline, scenario)                # the density of a scenario given the baseline
tilt(baseline, probs => values)                     # -> PercentileTilt: pdf, cdf, quantile, rand
tilting_ess(tilted)                                 # (6.7)
backstop(baseline, scenarios; probs = (0.15, 0.5, 0.85))

# C3–C4  general scores, redundancy                 (built, M7)
Scenario(name; mean = m)                            # point forecast as mean    -> entropic tilt by Newton
Scenario(name; score, target, breakpoints = [])     # expected values of functions of the outcome
tilt(baseline, score => target; breakpoints = [])   # -> ScoreTilt: pdf, cdf, quantile, rand; also scores => targets
redundant(baseline, scenarios; atol = 1e-6, method = Quadrature())  # diagnostic: reports pairs (first, second, emr), never drops
redundant(result; atol);  redundant(design; atol)   # the same for a finished synthesis or a design

# C5–C6  evaluation, concordance                    (built, M2 and M6)
Quadrature(; rtol = 1e-10, order = 12, breakpoints = [])   # 1-D, deterministic
MonteCarlo(n; rng = default_rng(), normalize = true)       # draws from the reference: the paper's method
design = discretize(reference, components, method)  # nodes, base probabilities β, mass matrix M, cross moments C
EvaluationDesign(nodes, β, M; captured)             # a design from masses computed elsewhere
emr(design, α);  ess(design, α)                     # a mixture with weights α
emr(design, j);  ess(design, j)                     # component j alone;  emr(design), ess(design): all of them
emr(p, f);       ess(p, f)                          # two densities
captured_mass(design)

# C7  weights                                       (built, M3)
synthesis_weights(design; epsilon = default_epsilon(design), modal_baseline = true, baseline = 1)
                                                    # -> SynthesisWeights: weights, emr, ess, tied, zero,
                                                    #    multiplier, residual, iterations, converged, unique
default_epsilon(K)                                  # 0.005 / K

# C8  front end                                     (built, M4)
result = synthesize(reference, baseline, scenarios;
                    backstop = true, method = Quadrature(), epsilon = default_epsilon(K),
                    modal_baseline = true, probs = (0.15, 0.5, 0.85), baseline_name = "Baseline")
summary_table(result)                               # NamedTuple of columns, layout of [P, Table 4]
mixture(result; weights = :mode)                    # the synthesis as a MixtureModel

# C9  data                                          (built, M4)
ScenarioSynthesis.Tealbook.dec2007, .dec2018, .dec2019

# C10  plots, with a Makie backend loaded           (built, M8)
plot_synthesis(result; limits = nothing, npoints = 400)          # -> Figure
plot_scenarios(result; ncols = 2)                                # or (baseline, scenarios)
plot_densities(items...; limits, axis = (;), figure = (;))       # items: d or "label" => d
plot_cdfs(items...)
plot_densities!(ax, items...; kwargs...)                         # into an axis; kwargs to lines!
plot_cdfs!(ax, items...; kwargs...)

# C13  location shift, residual divergence          (built, M10)
location_shift(baseline, median)                    # the baseline moved; a SkewT stays a SkewT
Scenario(name; median = m, method = :shift)         # the same forecast, by moving and not by tilting
residual_divergence(result; weights = :mode)        # 0.5 - EMR of the synthesis, (12.3)

# C14  joint distributions                          (built, M11)
GaussianCopulaDistribution(marginals, correlation)  # <: ContinuousMultivariateDistribution; a matrix,
                                                    #    or one number for two variables
location_shift(joint, medians)                      # every marginal moved, the copula unchanged
Scenario(name; median = [m1, m2], method = :shift)  # a point forecast for each variable

# C15  several variables                            (built, M11 and M12)
discretize(reference, components, MonteCarlo(n))    # any joint distributions with rand and logpdf
discretize(reference, components, Quadrature())     # two variables, copula distributions and mixtures
synthesize(reference, baseline, scenarios; variables = ["growth", "inflation"], ...)
summary_table(result)                               # percentile columns for each variable: P50_growth, ...
backstop(joint_baseline, scenarios)                 # variable by variable, with the copula of the baseline

# C16  data of [P2]                                 (built, M10)
ScenarioSynthesis.RisksAndUncertainty.dec2007, .dec2018
ScenarioSynthesis.RisksAndUncertainty.core_pce_percentiles(cpi, var_cpi, var_core; shift = 0)

# C17  plots of two variables                       (built, M13)
plot_contours(items...; probs = (0.5, 0.9), limits = nothing, npoints = 200)
plot_contours!(ax, items...; kwargs...)             # kwargs to contour!
plot_synthesis(result); plot_scenarios(result)      # joint panel and marginals; one panel a scenario
```

`SynthesisResult` carries: component names and densities; the reference; the design; the two
`SynthesisWeights` `mode` ($\alpha^*$) and `mle` ($\hat\alpha$), each with the EMR and ESS of its
synthesis (hence the incompleteness measure $100-\mathrm{ESS}$), which modal constraints bind, the
first-order residual and a convergence flag; the tilting ESS of each component. `mixture(result)`
returns the synthesis as a mixture, so its quantiles come from the mixture c.d.f., not from
resampling. `summary_table(result)` returns a `NamedTuple` of columns — usable directly as a table
by DataFrames/PrettyTables without depending on Tables.jl — and `show` prints the table in the
layout of [P, Table 4].

`discretize` is separate from the optimiser so that $\epsilon$-paths, ML versus posterior mode, and the
constraint on/off cost nothing once the masses exist.

## 4. Numerical methods

### 4.1 Skew-t (C1)

- **Density** in logs: `log 2 − log ω + log t_ν(z) + log T_{ν+1}(·)`.
- **C.d.f.** by the one-dimensional integral (5.4): finite range, positive bounded integrand, valid
  for any real $\nu>0$, no cancellation in either tail, and the skew-normal limit shares the code.
  Verified numerically (methodology §5.1). Not the bivariate-$t$ route of [M], and not integration of
  the density from $-\infty$. Watch convergence near $\theta=\pi/2$, where the integrand behaves like
  $\cos^\nu\theta$, for small non-integer $\nu$.
- **Quantile** by safeguarded Newton inside the exact bracket
  $[T_\nu^{-1}(u/2),\,T_\nu^{-1}((1+u)/2)]$ (the two half-$t$ limits), solved on the smaller tail, with
  an iteration cap and a tight tolerance. [M] uses $10^{-6}$ and no cap.
- **Sampling** by the stochastic representation (5.2): exact and fast.
- **Moments** from (5.5), returning `NaN`/error when $\nu$ is too small for the moment to exist.

**As built (M1, `src/distributions/skewt.jl`).**

- The c.d.f. integral (5.4) is evaluated after the substitutions $\varphi=\pi/2-\theta$ and
  $u=\cot\varphi$, with the factor $(1+z^2/\nu)^{-\nu/2}$ taken out and kept in logs:
  $P(Z\le z)=(1+z^2/\nu)^{-\nu/2}\,\pi^{-1}\int_\alpha^\infty(1+cu^2)^{-\nu/2}(1+u^2)^{-1}du$ with
  $c=z^2/(\nu+z^2)$. The integrand is largest at $u^*=\max(\alpha,0)$; it is divided by its value
  there, which joins the leading factor in logs, and integrated in $s=(u-u^*)/\sigma$, $\sigma$
  the scale on which it falls off at $u^*$. `logcdf` and `logccdf` are then accurate as far into
  the tails as the logarithm can be represented. The upper tail uses the reflection.
  Until December 2026 the integral was taken in $\varphi$, on $[0,\bar\varphi]$ with
  $\bar\varphi=\pi/2-\arctan\alpha$, and not divided by its peak: on the light side of a skewed
  distribution the peak, $(1+c\alpha^2)^{-\nu/2}$, underflowed, and $\log P(Z\le-8)$ for
  $\alpha=5$, $\nu=\infty$, which is $-842$, was $-\infty$ (the first $-\infty$ came at
  $\log F$ of about $-3630$ for $\alpha=0.5$ and $-735$ for $\alpha=50$); on the heavy side far
  out the peak, at $\varphi=\pi/2$, was narrower than the first nodes, and $\log P(Z\le-1500)$
  for $\alpha=-2$, $-1.1\times10^6$, was $-\infty$ too.
- Within $10^{-5}/(1+|\alpha|)$ of the location the c.d.f. is $P(Z\le0)=\bar\varphi/\pi$ less
  the integral of the density from $z$ to 0. There the integral above misses the change of its
  integrand near $u=1/\sqrt c$: until December 2026 the c.d.f. was flat within about $5\times
  10^{-8}$ of the location ($0.49999999999999295$ at $z=-10^{-8}$ for $\alpha=0$, $\nu=3$,
  against $0.499999996324474$), and quantiles near $P(Z\le0)$ converged to the edge of the flat
  stretch ($2.05\times10^{-8}$ for $2.7\times10^{-10}$).
- The density takes $\log t_\nu$ as $-\log B(\nu/2,1/2)-\tfrac12\log\nu-\tfrac{\nu+1}2\log(1+z^2/\nu)$,
  and the constant of the moments as $b_\nu=\sqrt\nu\,B(\frac{\nu-1}2,\frac12)/\pi$. Both were
  differences of log-gamma values (StatsFuns' `tdistlogpdf` for the first), which lose a digit
  for every factor of ten in $\nu$ beyond about $10^5$: until December 2026 the density at
  $\nu=10^{14}$ integrated to 1.18, and at $10^{15}$ the mean of $\alpha=1$ was 1.42 for 0.564
  and the variance $-1.02$. Where `tdistlogcdf` of StatsFuns in the density is below $-600$, near
  its underflow (it was $-\infty$ at $\alpha=50$, $z=-1$ for $\nu$ from $10^4$ to $10^6$), the
  Student-$t$ c.d.f. is the skew-$t$'s own with $\alpha=0$.
- The quantile is Newton on $\log F(x)-\log p$ (not on $F$: far better conditioned in the tails),
  with bisection as safeguard, solved on the smaller tail. If the half-$t$ bracket turns out not to
  contain the root it is widened and the solve repeated. The library's $T_\nu^{-1}(p/2)$ can be
  $-\infty$ where the root is finite: in `Float64` at the smallest $p$, where $p/2$ underflows,
  and in `Float32` from about $p=10^{-20}$ for $\nu=1$ and $p=10^{-30}$ for $\nu=1.5$ (for
  $\alpha=0$, $\nu=1$ the root is then $-3\times10^{19}$); `Float32` quantiles are solved in
  `Float64`, below. Neither Newton nor bisection can start there, so the bracket is then widened
  from its upper end, doubling the step. The ends stop at the largest finite number of the type,
  and a root beyond it gives $\mp\infty$. In `Float64` these quantiles were $-\infty$ until
  December 2026, and so were those beyond about $9\times10^{307}$, where the widened bracket or
  its midpoint overflowed.
- Accuracy, as tested: the c.d.f. agrees to $10^{-14}$ with three closed forms (Student-$t$,
  $\Phi(z)^2$ for the skew-normal with $\alpha=1$, and the skew-Cauchy for $\nu=1$) and with
  quadrature of the density in both tails; quantile round trips hold to $10^{-11}$ relative to the
  smaller tail probability down to $p=10^{-12}$; moments match the four cumulant rows quoted in [M]
  and numerical integration.
- **Library caveat found.** The Student-$t$ c.d.f. of StatsFuns (2.3) loses relative accuracy in the
  far tail, about $\epsilon_{\text{mach}}\,s^2/\nu$ at argument $s$ ($2\times10^{-5}$ at $s=-10^6$,
  $\nu=3$). It is used only inside the density, where $|s|\le|\alpha|\sqrt{\nu+1}$, so the density is
  accurate to about $\epsilon_{\text{mach}}\alpha^2$ ($10^{-13}$ for $|\alpha|\le30$). Do not use it as
  a reference for tail tests; the tests use closed forms instead.
- Timings (Apple silicon, one thread): density 0.3 µs, c.d.f. about 20 µs, quantile about 135 µs,
  $10^6$ draws in 0.02 s, when first written; in December 2026 the c.d.f. takes 2.3–3.7 µs and
  a quantile 14–56 µs (four shapes, below). The integral in $u$ costs about a third more than
  the one in $\varphi$ did: on 2,000 random points with $|\alpha|\le2$, $3\le\nu\le50$, the
  c.d.f. 5.6 µs on average for 4.1, a quantile 38 µs for 35, the density 0.54 µs for 0.46. The
  c.d.f. costs 200–600 integrand evaluations at relative tolerance $10^{-13}$. When first written
  it also allocated at every evaluation, which made it about eight times slower than now: the
  cause, a boxed variable, was found and removed later (§4.7). It is not on the critical path:
  the evaluators need densities, the tilt a handful of c.d.f. values, and a quantile fit (§4.2)
  a few thousand quantiles, 0.05–0.06 s.
- **Element types.** Each function of the outcome is computed in the type of the parameters
  widened to that of its argument, as for `Normal`, when that wider type is `Float32` or
  `Float64`; otherwise in the type of the parameters, with $z=(x-\xi)/\omega$ (or the
  probability) rounded to it. The package evaluates at `Float64` points, so a `SkewT{Float32}`
  gives there exactly the values of the same parameters as `Float64`, and so do its tilts, its
  shifts, draws from a copula with it as a marginal and a synthesis by quadrature. Until
  December 2026 its quantiles threw (a `Float64` starting point for a `Float32` Newton
  iteration), and its distribution function returned the masses of a tilt as `Float32`, which
  `PercentileTilt` refused. For `Float64` every conversion is the identity: the results are the
  same to the last bit, and the compiled code is the same.
  A first version of this widened to any type. `Float64` parameters at a `BigFloat` point then
  reached the Student-t functions of StatsFuns in `BigFloat`, which have no methods for it: the
  density and the quantiles threw, and with them those of a tilt, a mixture or a truncation at
  such a point; the c.d.f. ran a `BigFloat` quadrature, 1.5 ms instead of 4 µs, to the same
  tolerance.
- At `Float32` points $z=(x-\xi)/\omega$ is computed in `Float32`. The distribution function
  and the quantiles are then computed in `Float64` and rounded once; the density is computed in
  `Float32`. Measured against the `Float64` values of the same parameters at the same points
  ($\alpha\in\{0,\pm0.1,\pm0.5,\pm1,\pm2,\pm3,\pm5,\pm10,\pm20,\pm30\}$,
  $\nu\in\{1,1.5,3.4,10,50,\infty\}$; 2,611 points from $-10^{12}$ to $10^{12}$, every 0.02 on
  $[-20,20]$; 2,166 probabilities from $1.4\times10^{-45}$ to 0.9995): with $\xi=0$ and
  $\omega=1$, where $z$ is the point itself, probabilities, their logarithms and quantiles are
  the `Float64` values rounded, within $6\times10^{-8}$ in relative terms (quantiles: relative
  to $1+|z|$). With $\xi=0.4$ and $\omega=1.3$ the rounding of $z$ costs digits in the tails:
  probabilities to $3.3\times10^{-6}$ where above $10^{-10}$ and $1.3\times10^{-5}$ down to
  $10^{-38}$ (`Normal{Float32}` with the same parameters: $4.8\times10^{-6}$ and
  $2\times10^{-5}$), quantiles to $1.4\times10^{-7}\,\omega(1+|z|)$. The density is accurate to
  $5\times10^{-5}$ for $|\alpha|\le10$ and $4\times10^{-4}$ for $|\alpha|$ of 20 and 30 (the
  library caveat above, with the $\epsilon_{\text{mach}}$ of `Float32`). Where the density
  falls below the smallest normal `Float32` ($1.2\times10^{-38}$) `logpdf` loses digits (up to
  0.02 in the logarithm), and below the smallest subnormal ($1.4\times10^{-45}$) it can be
  $-\infty$ though the logarithm is representable (e.g. $\log f=-106.7$ for $\alpha=-30$,
  $\nu=50$, $z=1.78$). `logcdf` and `logccdf` stayed finite at every point of the grid.
  Quantiles beyond `floatmax(Float32)`, $3.4\times10^{38}$, are $\mp\infty$; in `Float64` the
  limit is $1.8\times10^{308}$.
  Until December 2026 the distribution function at `Float32` points was computed in `Float32`,
  as in v0.3.0, with QuadGK at a relative tolerance of $100\,\epsilon_{\text{mach}}$,
  $1.2\times10^{-5}$. QuadGK met it after its first 15 nodes with an error estimate a hundred
  times too small: near the location of a skewed skew-$t$ the probability was off by up to
  $7\times10^{-3}$ in relative terms ($\alpha=-20$, $\nu=10$, $z=-0.1$), and by $10^{-5}$ for
  the normal itself. Far out the integrand underflowed, and `logccdf` was $-\infty$ at
  $\log(1-F)=-105.4$ ($\alpha=-30$, $\nu=50$, $z=1.62$). A tighter tolerance in `Float32` kept
  the underflow and risked stalling on rounding. `Float32` quantiles (they threw in v0.3.0)
  had these errors, up to $5\times10^{-4}\,\omega(1+|z|)$ on the grid, and stopped
  $1.2\times10^{-5}\,\omega(1+|z|)$ short of a root on the end of their bracket ($\alpha=-30$,
  $\nu=3.4$, $p=0.0015$, where the tail is that of the half-$t$). The cost: a `Float32` c.d.f.
  or quantile now takes what a `Float64` one does, 2.3–3.7 µs for the c.d.f. (0.45–0.75 µs
  before) and 14–56 µs for a quantile (3–12 µs before), for four shapes with $\xi=0.4$,
  $\omega=1.3$. `Float64` costs do not change.
- `BigFloat` parameters get the distribution function, the density, the moments and draws, and
  with $\nu=\infty$ every function of the distribution. For a finite $\nu$ the quantile needs
  `tdistinvcdf` of StatsFuns, which has no `BigFloat` method from StatsFuns 2 on (StatsFuns 1
  gives one in `Float64` through Rmath, from which the quantile is found in `BigFloat`, to
  $3\times10^{-48}$ in probability); the density takes the Student-$t$
  c.d.f. from the skew-$t$'s own with $\alpha=0$ (until December 2026 it threw too).
  `tilt` throws a `MethodError` for a `BigFloat` skew-t whatever $\nu$, and so does `synthesize`
  with one as baseline when a scenario is a tilt or the backstop (a tilt) is on. A `BigFloat`
  skew-normal can be shifted, and be the baseline of a synthesis with shifted scenarios and no
  backstop, the reference, or a scenario.
- Quantiles so extreme that $z^2$ overflows are computed: $p=10^{-300}$ with $\alpha=0$, $\nu=1$
  gives $-3.1830988618377\times10^{299}$, the Cauchy value to $10^{-13}$. For $\nu<1$, $z^2/\nu$
  overflows before $z^2$ and gave $\log F=-\infty$ until December 2026, so that $p=10^{-100}$
  with $\nu=0.5$ came out as $-9.5\times10^{153}$ for every $\alpha$. The root is
  $-1.0\times10^{199}$ for $\alpha=0$, and from $-4.1\times10^{199}$ to $-1.2\times10^{194}$ for
  $\alpha$ from $-30$ to $30$.

### 4.2 Quantile-matching fit (C2)

- $Q_{ST}(\tau;\theta)=\xi+\omega\,Q_0(\tau;\alpha,\nu)$ is **linear in $(\xi,\omega)$**: solve those by
  linear least squares and search only over $(\alpha,\nu)$, on a grid in $1/\nu$ with both signs of
  $\alpha$ as starts. Bounds of [M] as defaults (§5.2).
- `fixed = (ν = 50,)` gives the baseline fit of [P], which is exactly identified (three parameters,
  three percentiles) and has the closed form (5.7) for a symmetric interval.
- The reference fit is **weakly identified in $\nu$** (methodology §5.2). Return the profile over
  $\nu$, the active bounds and a flag when the profile is flat. Never assert published parameters in
  tests; assert that our objective value is no worse than that of the published parameters.

**As built (M5, `src/distributions/quantile_fit.jl`).**

- **Inner step.** For given $(\alpha,\nu)$ the location and scale are the least-squares solution,
  within their bounds, of $q_k=\xi+\omega z_k$ with $z_k$ the standardised quantiles.
- **Outer step.** Levenberg–Marquardt on the residuals as a function of $(\alpha,1/\nu)$, with the
  Jacobian by central differences. $1/\nu$ rather than $\nu$: the quantiles are smooth in it down
  to the skew-normal at zero. Two rules came from the review of December 2026, on percentiles
  that a skew-$t$ fits badly:
  - A variable on a bound whose gradient points out of the box is held there, and the step is
    solved for the other (an active set). Solved for both and then cut back to the bound, the
    step in $1/\nu$ could point uphill when the shape sat at $\pm30$: the search stopped short,
    once with `converged = true` and a residual 17% above the constrained optimum.
  - The length of an accepted step is corrected by the parabola through the sum of squares, its
    slope and its value at the end of the step, when that does better. Gauss–Newton leaves out
    the second derivatives of the residuals; where these are large its step in $\alpha$ was
    twice too long, and the search zigzagged to the minimum, 2% closer an iteration, past its 100
    iterations.

  On 100 noisy sets of five percentiles (noise 0.25) the fit is now at the optimum of a search of
  its own (a grid, refined by golden sections) in all 100; before, 12 were off it at the shape
  bound, one of them silently, and 10 at the optimum were flagged. It takes about 0.1 s a fit
  instead of 0.4. With $\nu$ held at 1, 3, 30 or 50, 3 of the 400 searches over $\alpha$ did not
  converge, and none does now. The case-study fits move by less than $10^{-7}$ of their values.
  Not addressed: the search over $\alpha$ from $\pm1$ can end in a local minimum; one of those
  400 ended at $\alpha=-3.07$ where the best is on the bound, with a residual 0.6% higher.
- **Starts.** First a profile over $\nu$ on a grid (1, 1.5, 2, 3, 4, 6, 8, 12, 20, 30, 50, within
  the bounds), each point solved for $\alpha$ from both signs; then the joint search from the best
  point. With $\nu$ fixed, the search over $\alpha$ from both signs.
- **Parameters by name**, in ASCII: `location`, `scale`, `shape`, `dof`, for `fixed`, `lower`,
  `upper`. Default bounds: `shape` in $[-30,30]$ and `dof` in $[1,50]$ as in [M]; location and
  scale are left unrestricted (the bounds of [M], $[-20,20]$ and $[0.01,50]$, are specific to
  growth rates in percent and never bind in the case study).
- **Symmetry.** Near $\alpha=0$ the shape acts like a shift of location (the asymmetry of the
  quantiles grows with $\alpha^3$), so symmetric percentiles are fitted to $10^{-14}$ by any
  $|\alpha|\lesssim10^{-5}$. When $\alpha=0$ fits as well, it is returned: the Dec-2007 baseline
  is exactly $\mathrm{ST}(1.3,\,1.1458,\,0,\,50)$, the closed form (5.7).
- **Diagnostics.** `at_bound`; the profile (`dof`, `shape`, `rmse`); `dof_interval`, the range of
  profile values of $\nu$ whose root-mean-square residual is within `tolerance`, or within
  `tolerance` of the best fit's when the best fit itself misses it. `show` says so when that
  range spans a factor of two or more. Until December 2026 a best fit outside the tolerance
  gave the interval of its own $\nu$ alone: the Tealbook reference of 2018 (residual 0.027 at
  the default 0.005) had $(50, 50)$, which read as sharp identification of a flat profile; it
  has $(20, 50)$ now.
- **A shape on its bound.** Next to $\pm30$ the objective can be flat to rounding, and the search
  stopped at $-29.999998$ with nothing in `at_bound`. The bound is taken when its residual is no
  larger (within $10^{-10}$ of the scale of the percentiles), as $\alpha=0$ is. `converged` is that of the search whose result
  is returned: the joint search, or with $\nu$ fixed the search over $\alpha$. The points of the
  profile are only starts; until December 2026 one slow point far from the optimum marked the
  whole fit not converged.
- **What the profile shows for the case study** — a correction to the expectation above. The
  three Outlook-at-Risk references (two-decimal percentiles) are *well* identified: the residual
  is 0.001 at $\hat\nu\approx3.0$–$3.4$ against 0.014–0.019 one grid step away ($\nu=3$ or $4$)
  and 0.04–0.08 at $\nu=2$ or $6$. The Tealbook reference (one-decimal percentiles) is the weakly identified
  one: it ends at the bound $\nu=50$ and any $\nu\ge8$ fits within 0.05.
- **Table 3.** All five published rows are reproduced to their one decimal (every fitted
  parameter within 0.05 of the printed one), and the fit reproduces the percentiles better than
  the printed parameters do (0.001 for the Outlook-at-Risk references, 0.027 for the Tealbook
  one, exact for the baselines, against 0.04–0.08 with the printed parameters).
- **Tables 4–6 from the raw percentiles.** With fitted densities every column of Table 4 (both
  dates) and Table 6 agrees to about the printed digit: of their 206 numbers, 180 to the printed
  digit, 20 within one unit of the last digit and 6 further away (by `agreement`, the distance
  before rounding). Outside the backstops IS% is within 0.12 (it was a point low with the
  one-decimal parameters), ET% within 0.14, EMR within 0.006, weights within 0.005; synthesis
  ESS 71.5 / 71.2 and 91.4 / 90.9 exactly as published. The six, all understood: four backstop entries,
  among them the Dec-2018 IS% (39.8 against 37.9; in [M] its targets are sample percentiles of a
  tilt with ET-ESS 0.6%), and two Dec-2018 entries of tilts that [M] estimates on a sample. The
  IS% column of Table 5 is not a target (methodology §10.5).
- Cost: 0.33 s for a reference (a few thousand skew-$t$ quantiles), 0.07 s for a baseline, when
  first written; in December 2026, after the c.d.f. was made faster (§4.1 and §4.7), 0.05–0.06 s
  for each of the three references and 3 ms for a baseline.

### 4.3 Entropic tilting (C3)

- **Percentile regions** (the two cases of [P]): closed form (6.6)–(6.7) through the baseline c.d.f.
  No iteration, no baseline sample. The tilted density is piecewise the baseline, so its c.d.f. and
  quantile function are also closed-form; it is discontinuous at the targets, and quadrature must
  place breakpoints there.
- **General scores**: minimise $\log E_0\exp\{\tau'(s-m)\}$ by damped Newton with backtracking and
  log-sum-exp, stopping on the constraint residual. Guards: diverging $\tau$ (infeasible target) throws;
  collinear scores are detected; **unbounded scores on a heavy-tailed baseline are refused**, with
  no option to force them, because the tilt does not exist (methodology §6.3) even though a
  sample-based solve returns a number.
- An opt-in "sample" mode reproduces [M]'s procedure ($\tau$ from a baseline sample, applied on the
  reference sample; percentiles by resampling) for like-for-like comparison with the published digits.
  As built (M6) it is a script rather than an option of the package: see §4.4.

**As built (M7): general scores** (`src/distributions/score_tilt.jl`, `test/test_scores.jl`).

- `ScoreTilt` is a Distributions.jl distribution holding the baseline, the scores, the targets,
  the tilting vector and the log normaliser. `tilt(baseline, scores => targets)` chooses between
  it and `PercentileTilt` by what is on the left of the pair: numbers or functions.
- The tilting vector minimises $K$ of methodology (6.4a) by Newton's method, on integrals
  computed by `quadgk` over the support cut at quantiles of the baseline (the mesh of the
  quadrature evaluator), at the user's `breakpoints` and at the jumps of the scores. One
  integration returns $K$, its gradient and its Hessian. The Hessian is factorised in units of
  the scores' standard deviations, so linear dependence is a test on correlations.
- **The integrals.** Between the knots they are taken in the outcome; beyond the outermost knot
  towards an infinite end in $u$, with the outcome written as knot $\pm w(e^u-1)$, $w$ the last
  gap between knots, as the moments are (`_stretched_side`), out to $10^{140}$ and the rest from
  the rate of decay there. Each term is formed in logarithms relative to the largest exponent at
  the knots. A tail that falls like a small power of the outcome falls exponentially in $u$; in
  the outcome, or in QuadGK's own map of an infinite interval, the bounded scores on TDist(0.5)
  (knots at $\pm10^{20}$, which that map sends to its ends exactly) and $\log(1+y^2)$ on TDist(5)
  near the end of its domain, $\tau<2.5$, from $\tau=2.22$ on, missed their tolerance. Each tail
  is held to the tolerance relative to the whole: relative to its own small value it took three
  times the evaluations. A tail that does not fall where it is cut has an infinite integral;
  that, and the tail test below, is the only "infinite"; a tolerance missed is "could not
  compute", and the two refusals say different things (version 0.3.0 read both as non-existence).
- **The covariance**, about the target in the same pass, cancels when a score's mean under the
  tilt is many of its standard deviations from the target: for $\mathbb 1\{y<-9\}$ on a normal
  baseline, variance $10^{-19}$, target 0.2, it came out $-1.4\times10^{-17}$, and the score was
  called constant. When the variance is below a thousandth of the second moment about the target
  it is computed again about the mean, in a pass of its own, held to $10^{-3}$ of itself: next to
  the pole at 1 of Beta(0.8, 0.8) the variance $5\times10^{-8}$ of the indicator of its last
  $10^{-9}$ keeps an error of $5\times10^{-14}$ that no cut removes.
- **The step.** It goes no further than to change $\tau's(y)$ by a reach over the knots, the
  middle of each gap between them and up to a finite end, and one span of them beyond the
  outermost ones, and is halved until $K$ falls by a
  tenth of what its quadratic model predicts. The reach starts at 100 and grows fourfold each
  time a step cut to it is taken whole with three quarters of the predicted fall: a tilt far
  narrower than its baseline needs long steps ($y^2$ on a normal baseline to $10^{-3}$, at
  $\tau=-499.5$). The test it replaces (Armijo with $10^{-4}$) took, from $\tau=0$ towards
  $P(y>4)=0.8$ on a normal baseline (probability $3\times10^{-5}$), a step to $\tau=49$, where
  the event held all but $10^{-17}$ of the mass; the next step was too long for halving to
  recover, and the tilt was refused as at the edge. Once within the tolerance, one more Newton
  step is taken and kept if it lowers the residual: the search stops anywhere below $10^{-10}$
  standard deviations while its integrals are good to about $10^{-13}$, and a tilt a hundred
  times narrower than its normal baseline was $4\times10^{-8}$ off seven standard deviations out
  ($6\times10^{-12}$ with the extra step; $8.5\times10^{-10}$ in 0.3.0).
- **The edge.** A score that varies under the tilt by less than a millionth of its standard
  deviation under the baseline means a target at or beyond its largest or smallest value, or too
  close to it to compute (methodology §6.3): an indicator of probability 1/2 below
  $2.5\times10^{-13}$, $y^2$ on a normal below $10^{-6}$, the mean of Gamma(2, 1) below
  $2\times10^{-6}$. The search refuses when it meets that at a solution, or twice running with
  the score varying less each time; once may be a step that went too far.
- **Inference.** A tilt is built through a function held in a `Ref{Any}`, which inference does not
  follow. Built inside the integrand of another quadrature, its own dozen quadratures were
  inferred again, with the types widened for the recursion: the first call of such an integral
  spent half a minute in inference before the tails were stretched, four minutes after.
- **Jumps are found, not asked for.** An adaptive rule does not see a jump that falls between its
  nodes close to an end of a piece: the median of a tilt on an indicator came out wrong by
  $2\times10^{-4}$ before this. Each gap between two knots is looked at in 64 steps, from just
  inside its ends. A stretch across which a score changes is halved down to two neighbouring
  numbers; a change that has not shrunk is a jump. The stretches halved are the eighths of the
  gap (one jump each, however small next to a smooth change) and the steps whose change is more
  than four times a neighbour's (the jumps that stand out, one in each step). With eighths alone,
  the two ends of an interval in one eighth (0.13 baseline scales) went unseen, and the
  distribution function was wrong by 0.12. Over 574 intervals of widths 0.001–0.1 on a normal and
  on the Dec-2007 baseline, 61 came out wrong without a word before this, 1 after (narrower than
  a step, 0.016 scales, and starting $2\times10^{-15}$ above a knot); the others are right or
  refused. Two jumps in one step whose values at its ends differ (a staircase) are found one at a
  time: the search is repeated over the gaps next to the jumps it has just found, until it finds
  none. With one pass, the second step of a staircase $\mathbb 1\{y>0.5\}+\mathbb 1\{y>0.505\}$
  on the Dec-2007 baseline was not found, and the distribution function between the two was
  wrong by $4\times10^{-4}$ without a word. The repeats stop at eight passes and a thousand knots
  added, and a search that still finds jumps there is an error that asks for `breakpoints`: a
  staircase whose steps crowd towards a point ($0.13+0.01\cdot2^{-i}$ for twelve values of $i$,
  one step found in each pass), or one of more than a thousand steps (`round(y, digits = 2)` on a
  normal baseline). Stopped at eight passes without a word, the steps left had the distribution
  function wrong by up to $5\times10^{-5}$.
- **A step between neighbouring numbers is not always a jump.** It is rounding when it is at most
  eight units in the last place, in the precision the score returns: a score that levels off
  (tanh far out, a logistic, a normal distribution function) moves by single units there, and
  each such step had been made a knot (fifteen for tanh on a skew-$t$ baseline with three degrees
  of freedom, eight of them at one point for one with 2.05); a score that returns `Float32` is a
  staircase of single-precision units, tens of millions of them on a normal baseline. It is the
  slope of the score when it is at most sixteen times the change over the eight numbers on
  either side: a smooth score whose argument is quantised moves by a step at every number
  ($\log y$ next to an end at 1, $\log(y-10^5)$, $y-0.3$ between two knots $10^{-12}$ apart),
  and by a large one next to where it is unbounded. Taken for jumps and searched again next to
  each, those steps made millions of knots (840,328 for $\log y$ on Beta(0.8, 0.8)), and the tilt
  was refused, or took minutes and gigabytes. A score computed in single precision and returned
  as a `Float64` (`Float32(tanh(y)) + 0.1`) is a staircase whose flat stretches are longer than
  the numbers looked at; its steps are taken for jumps, and the tilt is refused at the limit of
  the repeats (version 0.3.0 built it, in 13–20 s, with 113 knots where a normal baseline has
  15). Returned as a `Float32`, it is a staircase of rounding steps.
- **Where the search does not look.** Jumps that bring the score back to where it was within
  one step are not seen: the two ends of an interval narrower than a step (see below), and three
  jumps in one step that go up, down and up again. Of these one is found, and the other two are
  an interval next to it that neither the repeats nor the check below see: the distribution
  function is then wrong near them without a sign, by $2\times10^{-3}$ for jumps 0.002 apart on
  a normal baseline. Only the gaps between knots are searched: those of the baseline's knots and
  the breakpoints, those between the outermost knots and a finite end of the support, and, once
  the tilt is solved, those that its own quantiles add beyond them, after which the tilting
  vector is solved again if a jump was found there. A jump beyond the baseline's outermost knot,
  as for the indicator of a tail event, had fallen between two quantiles of the tilt: the
  probability next to it was wrong by up to 0.7% ($P(y>7)=10^{-6}$ on a normal baseline), and the
  target $P(y>30)=0.01$ on an exponential one was missed by $7\times10^{-6}$. The first search for
  $\tau$ gets there without the jump, with the tails integrated adaptively in $u$ and the
  variance about the mean: $P(y>8)=0.01$ and $P(y>12)=0.3$ on a normal baseline (probabilities
  $6\times10^{-16}$, $2\times10^{-33}$) give $\tau$ to $10^{-9}$. A jump between the outermost
  knot and a finite end was not searched for: $P(y>1-10^{-9})$ on Beta(0.5, 2) lay there, no
  tilt seemed to put mass beyond it, $K$ seemed to fall without bound, and the refusal said out of
  reach. Towards an infinite end no jump is looked for beyond the outermost knot: a search out to
  where the baseline's tail is $10^{-300}$ found the jumps of tail events, but also every step of
  `floor(y)` out there, more than a thousand on Gamma(2, 1), and that tilt was refused. The
  search costs 0.02–0.2 ms a tilt.
- **What the search misses is looked for.** Each finite piece between knots is integrated in one
  and in eighths, and the two must agree to $10^{-8}$; the total must also be 1 to $10^{-6}$, as
  integrated in the search for $\tau$. Two jumps in one step that the search does not find, up
  and down again (the ends of an interval), leave a stretch that quadrature sees or misses
  depending on where its nodes fall, and a disagreement refuses the tilt with an error that asks
  for `breakpoints`. A single jump that is missed leaves no such sign: the masses agree, and the
  distribution function is wrong between the jump and the next knot; that is what the repeated
  search, and the search beyond the baseline's knots, are for. Most intervals narrower than a
  step are refused anyway, as a score that is constant under the baseline. The check is left out
  for a piece narrower than 512 units in the last place, for one that ends where the baseline
  density is infinite, and where an eighth
  cannot be integrated: next to the end at 1 of Beta(1/2, 1/2) a piece is a hundred units wide,
  QuadGK met the infinite density in its eighths, and the tilt stopped with a `DomainError`, on
  bounded scores too. The piece itself is integrated in the logarithm of the distance to the end
  (below). In the outcome it came out 3% short ($4\times10^{-9}$), and the tilt of Beta(1/2, 1/2)
  to a mean of 0.95 had a total mass of $1+1.6\times10^{-8}$; it is 1 to $10^{-11}$ now. The
  search for $\tau$ still integrates in the outcome up to such an end, so the targets are met
  less closely there: to $3\times10^{-9}$ for an indicator or a mean on Beta(1/2, 1/2), to
  $4\times10^{-7}$ for an indicator of the last $10^{-9}$ below 1 on Beta(0.8, 0.8).
  `breakpoints` remains for kinks and for jumps the search does not find.
- **Existence** (methodology §6.3). A candidate step is accepted only where the integral is
  finite, decided by the tail of the log integrand at distances $10^{50}$ and $10^{100}$ baseline
  spreads (nearer if the scores cannot be evaluated there). Refusals carry the reason: tails too
  heavy for the score, no finite variance under the baseline, target at or beyond the edge of the
  score's range or too close to it, target more than 500 nats from the baseline. There is no
  option to force a tilt that does not exist; truncating the baseline is the way to ask for one
  that does. A bounded score always has a tilt, but quadrature does not always reach it, and the
  refusal then says that quadrature could not compute the integrals, apart from the refusals that
  name an infinite integral or no finite variance (in 0.3.0 those two said that quadrature may
  have failed instead, and were given for tilts that exist). Next to an end where the baseline
  density is infinite it cannot get close enough: Beta(0.3, 0.3) and Beta(2, 0.5) refuse a mean
  and indicators, Beta(1/2, 1/2) refuses $P(y>1-10^{-9})=0.01$. The same target on Beta(0.5, 2),
  which gives that stretch $4\times10^{-19}$, is reached, to $10^{-11}$; it was refused while the
  step was cut only by the scores at the knots, where that indicator is 0 (its first step was
  $2.7\times10^{16}$, and forty halvings took a second to give up). The scores are also taken in
  the middle of each gap between knots and up to a finite end.
- **Effective sample size** relative to the baseline, $1/\int p_j^2/p_0$. It is 0 when the tail
  test refuses $2\tau$; when the same test refuses it at a finite end of the support, where the
  logarithm of the integrand plus that of the distance from the end must fall towards the end,
  by a margin; or when the integrand does not fall where its tail is cut ($10^{140}$, or where
  outcomes are no longer told apart next to a finite end); and only then. The test at a finite
  end looks between the end and the knot nearest to it, on the scale of that end: as close to
  the end as outcomes are told apart there, or $10^{-100}$ of the way to the knot, and halfway
  from there to the knot in the logarithm of the distance; where the knot is too close to the
  end for that, the integral decides. Placed on the span of all the knots, it gave 0 for every
  tilt of a baseline far from 0 relative to its width (Uniform($10^5$, $10^5+1$), a truncated
  normal at $10^4$), for a gamma moved to 1000 with a breakpoint at $10^6$ (0.087), and for an
  indicator of the last $10^{-8}$ below 1, whose jump fell between its two points. Shifted by
  $10^5$ or $-10^4$, scaled by $10^{-3}$ or $10^3$, uniform, Beta(2, 2), gamma, exponential and
  truncated normal baselines now keep the effective sample size of an indicator tilt to
  $10^{-10}$, and gamma and Beta(2, 3) baselines that of a mean tilt. Without the test at a
  finite end, a gamma baseline tilted on
  $\log y$ to half its shape or less, where $\int p_j^2/p_0$ is infinite at 0, had 1, or a
  number between $10^{-195}$ and $5\times10^{-4}$, with no more than a warning. Beyond the outer
  knots the integral is taken in the logarithm of the distance, as for the moments: near the
  edge of existence the integrand falls like a small power of $y$, and quadrature in $y$ missed
  its tolerance. A log score on a Student-$t$ baseline with five degrees of freedom, $\tau=1.2$,
  had 0 in place of 0.0370. Towards a finite end it is taken in the logarithm of the distance
  from the end, down to where outcomes are told apart to six digits ($10^{-300}$ from 0,
  $2\times10^{-10}$ from 1, $10^{-7}$ from 1000); what lies beyond is added from the rate of decay
  there where the integrand grows towards the end, and integrated in the outcome where it stays
  bounded, cut at the knots closer to the end than the stretch goes; the stretch itself leaves
  them out. Bounded is tested from the last of those knots: tested from where the stretch ends,
  the jump of the indicator of $y>1-10^{-12}$ on a uniform baseline looked like an integrand
  growing towards 1, the rest was taken from its decay below the jump, and the integral was the
  part below the jump alone, 0.81 for a target of 0.1. A jump that close to an end where the
  integrand is unbounded is still not seen. Taken from the rate of decay, as a power of the
  distance, that last piece was 9% short for a truncated normal of width 0.001 at $10^5$, whose
  density changes over the $1.5\times10^{-5}$ it spans, and its effective sample size came out up
  to $2\times10^{-3}$ too large. At an end at 1000 the piece below a tilt's
  $10^{-11}$ quantile, $4\times10^{-8}$ from the end and integrated in the outcome, had the
  effective sample size near its edge 5% off; it is now within $2\times10^{-6}$. The integrand
  is scaled by the largest value met, so a tilt far from its baseline gives a number that
  underflows, not an overflow. A result short of its tolerance comes with a warning. An integral
  below 1 beyond its error, zero or not a number, which $\int p_j^2/p_0\ge1$ cannot be, is an
  error: it had been an effective sample size of 1.
- Distribution function and quantiles: the mass of each piece between knots is tabulated from
  both ends, and a probability is counted from the end nearer to it, so $F$ and $1-F$ keep their
  relative accuracy ($10^{-9}$ quantiles agree with the normal ones to $10^{-8}$). The knots are
  quantiles of the baseline, and of the tilt itself at the levels where those do not resolve it:
  no knot with a probability within a factor of ten of the level beyond it, or none near its
  median. With the baseline's alone, the lower tail of a normal tilted twenty standard
  deviations away was $1-(1-F)$, wrong by $10^{-15}$ and not monotone. A tilt whose
  probabilities beyond the outermost knots of its baseline stay within a factor of ten of their
  levels needs no more knots. A tilt on the mean moves them by more than that even when it is
  close: $N(1.3, 1.1^2)$ tilted to mean 0.5 gets one more knot, and so does the Dec-2007 baseline
  tilted on tanh to $-0.2$. Each costs a quantile far out in a tail of the tilt, which on
  Student-$t$ tails is most of the time of a tilt (six knots, 3 of the 4.2 ms of a log score on a
  Student-$t$ baseline with five degrees of freedom).
- A value needs one short integral. A quantile is a bracketed Newton search: on the mass from the
  nearest knot, each integrated from the near end of the bracket; beyond the outermost knot, on
  the logarithm of the tail probability as the distribution function computes it, over the
  logarithm of the distance to the end of the support or, where that is infinite, from a point
  inside the knot. A power tail is a straight line there. Counted from the knot, the error was
  relative to the probability beyond the knot, and quantiles below $10^{-18}$ were arbitrary.
  Searched over $y$, they took the error of $F$ (below), and towards an end at 0 the search
  stopped at $4\times10^{-132}$. Towards a finite end it goes no closer than $10^{-300}$ to an
  end at 0 and two units in the last place to any other, and extrapolates along the line from
  there; a quantile closer to the end rounds to it, or to a subnormal number.
- Beyond the outermost knot towards an infinite end, the tail is $\log p(y)+\log\int p/p(y)$,
  whatever its size: over the distance from $y$ in units of the length over which the density
  falls by a factor $e$ there, or over the logarithm of that distance for a tail that falls like
  a power of $y$. $F$ there is the exponential of that logarithm. Integrated from $-\infty$ in
  the outcome itself, the tail of a Student-$t$ with three degrees of freedom was short by
  $e^{-7.5}$ $10^{20}$ scales out and by $e^{-100}$ $10^{60}$ out, in $F$ as in $\log F$, and
  the $10^{-200}$ quantile of a tilt on tanh of it was $1.2\times10^{54}$ for
  $3.3\times10^{66}$. $F$ also underflowed where $\log F$ did not (0 for
  $1.1\times10^{-270}$, a log score on a Student-$t$ with five degrees of freedom).
- Beyond the outermost knot towards a finite end where the baseline density is infinite
  (Beta(1/2, 1/2), Arcsine, a gamma of shape below 1), the probability is integrated in the
  logarithm of the distance to the end, down to where outcomes are told apart to six digits
  ($10^{-300}$ from 0, $2\times10^{-10}$ from 1), with what lies beyond added from the rate of
  decay; closer to the end than that, it follows the power of the distance the density follows
  there. So is the mass of the outermost piece. In the outcome, QuadGK met the end itself:
  `cquantile` of an indicator tilt on Beta(1/2, 1/2) or Arcsine from $10^{-9}$ down, `cdf`
  within $10^{-14}$ of 1, and so `discretize`, `emr` and `synthesize` with such a tilt, stopped
  with a `DomainError`, and so did the quantiles of a mean tilt of Gamma(0.3) from $10^{-97}$
  down and its `cdf` at $5\times10^{-324}$; $F$ of that tilt was $8\times10^{-8}$ off at
  $10^{-300}$ and 6% off at $10^{-320}$. Towards other finite ends the probability is integrated
  in the outcome, and next to an end at 1 it loses relative accuracy: for an indicator tilt on
  Beta(1/2, 2), whose density falls to 0 at 1, $3\times10^{-5}$ at $10^{-13}$ from 1, 1% at
  $10^{-15}$ and 10% at the last number below 1. So does a probability between the two
  outermost knots, also integrated in the outcome: for an indicator tilt on Beta(1/2, 1/2),
  $10^{-6}$ at $10^{-12}$ from 1 and $10^{-5}$ at $10^{-13}$ (1.4% before, with the outermost
  piece 3% short).
- Against exact answers in the far tails (tilts on tanh of Student-$t$ baselines with three and
  five degrees of freedom, which beyond $|y|=20$ are the baseline times a constant; mean tilts
  of an exponential and of gammas of shape 0.3 to 2, which are exponentials and gammas), $F$
  and the quantiles agree to $10^{-9}$ down to $u=10^{-300}$, or round to the end of the support
  where the exact ones do; among the subnormal numbers a quantile is within one of them of the
  exact one, and $\log F$ is good to $10^{-10}$ down to $5\times10^{-324}$. Indicator tilts on
  Beta(1/2, 1/2) and Arcsine agree to $10^{-8}$, the accuracy of the tilt itself there, except
  between the two outermost knots next to 1 (above); their quantiles towards 1 round to 1 from
  $10^{-9}$. Not handled: outcomes beyond those at which the baseline's density is a number
  ($1.3\times10^{154}$ for a Student-$t$). A Cauchy baseline loses $7\times10^{-5}$ of its tail
  at $10^{150}$, and its quantiles below about $10^{-153}$ come out short, none beyond
  $1.3\times10^{154}$. At the outermost knot $F$
  steps by the error of the tabulated mass beyond it, $4\times10^{-11}$ of it for a Cauchy
  baseline. Sampling inverts the distribution function.
- Scores are stored untyped: nothing is compiled anew for each new function (40 ms was).
- Cost of a tilt, the fastest of five runs, with the cost before the review of December 2026
  (before the check in eighths, the tilt's own quantiles as knots and the effective sample size
  in the logarithm of the distance) in brackets: 1.2–2.2 ms on the Dec-2007 baseline (1.1–1.5;
  3.9 for a narrow interval that the search for jumps did not find then); 0.3–0.8 ms for a mean
  on a normal baseline (0.2–0.4), 2.5–3.5 ms for one a hundred times narrower (1.8–2.5); 0.7–1.1
  ms on a Student-$t$ baseline with three degrees of freedom (0.6–0.9); 1.8–4.5 ms on a
  skew-$t$ baseline with 2.05 or three degrees of freedom and for a log score on a Student-$t$
  with five (1.3–2.8), most of the difference in the quantiles of the tilt added as knots and
  the rest in the check in eighths; 7–9 ms on a Cauchy baseline (6.5–8.8). A
  distribution-function value beyond the outermost knot takes about 0.015 ms on the Dec-2007
  baseline. A far quantile, from $10^{-20}$ down to $10^{-300}$, takes 0.07–0.12 ms there,
  0.15–0.3 ms on skew-$t$ baselines with 2.05 or three degrees of freedom, and 0.03–0.16 ms for
  a gamma of shape 1/2 tilted to a mean; in version 0.3.0 they took about 0.05 ms and were
  wrong (a tanh tilt to $-0.2$ on a Student-$t$ with three degrees of freedom gave
  $-1.1\times10^{7}$ for $-5.5\times10^{66}$ at $10^{-200}$). The Dec-2007 synthesis
  with one such scenario added takes 0.015 s, against 0.011 s without it (the densities fitted
  beforehand).
- In the evaluators: the quadrature mesh takes the tilt's knots and quantiles; the Monte Carlo
  evaluator computes the shared baseline once, as for tilts on percentiles.
- Accuracy against closed forms: indicators against (6.6)–(6.7) ($10^{-9}$ in quantiles and ESS),
  mean and variance on a normal baseline, also when the tilt is a hundred times narrower than the
  baseline or thirty standard deviations away, the gamma and Laplace families. The effective
  sample size at a finite end: gamma and beta baselines tilted on $\log y$ or $\log(1-y)$ to
  $10^{-8}$, and exactly 0 where it is; Beta(1/2, 1/2) tilted on its mean to $10^{-7}$;
  indicators on Uniform($10^5$, $10^5+1$), on $1000+0.01\,$Beta(2, 2), on truncated normals of
  width 0.01 at $10^4$ and 0.001 at $10^5$, and of the last $10^{-8}$ or $10^{-7}$ below 1 on
  Uniform(0, 1), to $10^{-9}$;
  Gamma(3, 0.1) moved to 1000 and tilted on $\log(y-1000)$ to shape 1.6, with a breakpoint at
  $10^6$ or not, to $2\times10^{-6}$.
- Not done: scores of several variables (M9); a starting point other than $\tau=0$, needed only
  when the scores have no variance under the baseline but the tilt exists.

**As built (after M8): moments of tilts** (`src/distributions/moments.jl`). `mean`, `var`, `std`,
`skewness` and `kurtosis` of a `PercentileTilt` or a `ScoreTilt`, by quadrature of the density
between its jumps and quantiles. The moments of a mixture of tilts — the synthesis — then follow
from Distributions.jl.

- Existence is decided by the tail of the density times the power, with a margin, as for the tilt
  itself; a moment that does not exist is `NaN`, or `Inf` for a variance with a finite mean and
  for a kurtosis with a finite variance, as for the Student-t of Distributions.jl, whatever the
  baseline (Distributions' `Pareto` differs: an infinite mean where a tilt of it has `NaN`).
- Tails are integrated in the logarithm of the outcome, where an integrand falling like a small
  power falls exponentially; in the outcome itself the variance of a Student-$t$ with 2.05
  degrees of freedom came out 16% low. Density times power is formed in logarithms.
- Densities cannot be computed beyond about $10^{154}$, where the square of the outcome
  overflows, and close to the edge of existence much of a moment lies beyond (70% of the variance
  at 2.001 degrees of freedom). The integral stops at $10^{140}$ and the rest is added from the
  rate of decay there, the integrand being a pure power that far out. Variance at 2.00001 degrees
  of freedom: relative error $3\times10^{-10}$.
- Accuracy elsewhere $10^{-12}$ or better against closed forms (truncated normals, the skew-$t$
  cumulants, gamma and normal families); 3 ms a moment with a skew-$t$ baseline.
- A finding: tilting on the median moves the mean much less than the median. The December 2007
  "Credit crunch" has median −0.35 and mean 0.29, the baseline 1.3 for both.

**As built (M7): redundancy** (`src/scenarios/redundancy.jl`). The measure is the EMR between two
components (methodology §6.4, (6.8)–(6.9)), computed from the columns of a design; before a synthesis the
design is built against the equal-weight mixture of the components, which covers each of them.
The printed result of `synthesize` names the pairs within $10^{-6}$ of 0.5. Nothing is dropped.

**As built (M4): percentile regions.**

- `PercentileTilt` (`src/distributions/tilted.jl`) is a Distributions.jl distribution holding the
  baseline, the targets and the scale factor of each interval, (6.6). Density, c.d.f., survival
  function and quantile function are the baseline's, piecewise; each is computed from whichever
  tail of the baseline loses less to cancellation, so a target deep in a tail (the Dec-2018
  "Financial-based recession", ET-ESS 0.6%) is as exact as any other. `tilting_ess` is (6.7).
- The baseline can be any continuous univariate distribution with a c.d.f. and quantiles,
  including a mixture or another tilt. A target interval to which the baseline gives no
  probability is an error.
- Sampling: the interval is drawn with its target probability, then a point from the baseline
  restricted to it — by rejection when the baseline gives the interval at least 5%, otherwise by
  inverting the c.d.f. (slow with a skew-$t$ baseline: about 0.1 ms a draw).
- The quadrature mesh takes a tilt's targets as cut points (and its baseline's mesh), so the jumps
  cost nothing.
- `Scenario` holds a name and either a distribution or percentile targets; targets are turned
  into a density only when the baseline is known (`scenario_density`). `band = (0.15, 0.85)` is
  the construction (6.5) of [P, §6.5].
- `backstop` is (7.1), over the alternative scenarios only, generalised to any percentiles:
  minimum below one half, maximum above, median at one half.
- `synthesize` builds the densities, the design, both sets of weights, and the tilting ESS of
  each component (closed form for a tilt of the baseline, `ess(baseline, density)` otherwise).
  `backstop` may also be `false` or a distribution of the user's.
- Cost: 40 ms for the eight components of Dec 2007, almost all of it skew-$t$ quantiles for the
  mesh.
- **Replication** (tests, `test/test_synthesis.jl`), from the published reference parameters and
  the baseline implied by its percentiles through (5.7): every column of [P, Table 4] (Dec 2007)
  and of Table 6 within the tolerances of §8 — percentiles to the printed decimal, ET% within
  0.5, IS% about one point low, EMR within 0.011, $\hat\alpha$ equal to the published two
  decimals, $\alpha^*$ within 0.011. For Dec 2018 (both references) weights and EMR agree; the
  percentiles and ET% do not yet, because the published one-decimal parameters of the skewed
  baseline give percentiles (1.24, 2.46, 3.98) instead of (1.2, 2.4, 3.9) — M5.
- Names chosen to avoid clashes: `scenario_density` rather than `density` (exported by Makie and
  StatsPlots). Inside `synthesize` the keyword `backstop` hides the function of the same name.

### 4.4 Evaluation design (C5)

One internal representation for both evaluators (methodology §8.3): nodes, base probabilities
$\beta_i$, mass matrix $M$; $\pi_{pf}(\alpha)=\sum_i\beta_iF_i/(\beta_i+F_i)$ with $F=M\alpha$.

- **Quadrature** (default in one dimension): composite Gauss–Legendre on panels whose breakpoints are
  the union of tail-refined quantiles of the reference and of every component, plus tilting targets;
  refine until masses and per-component EMR stop changing. Report column sums of $M$ (captured mass).
  No seeds, tight tolerances, and it is the oracle for the Monte Carlo evaluator.
- **Monte Carlo** (any dimension; the paper's method): $y^i\sim p$, $\beta_i=1/n$, $M_{ij}=w_j^i$.
  Self-normalised weights by default (as in [P], and required for unnormalised kernels), with an
  unnormalised option and the captured mass always reported, because self-normalisation hides mass
  outside the reference's support (methodology §8.2).
- ESS is exactly zero when a component is sufficiently heavier-tailed than the reference; quadrature
  should detect and flag this rather than return a finite number.

**As built (M2, `src/evaluation/`).**

- `EvaluationDesign` holds the nodes, $\beta$, $M$, the captured masses, and the $K\times K$ matrix
  of cross moments $C_{jk}=\int p_jp_k/p$ of (8.5). EMR is a sum over the nodes; ESS is
  $(m'\alpha)^2/\alpha'C\alpha$, with no pass over the nodes. `EvaluationDesign(nodes, β, M)` builds
  a design from masses computed elsewhere (this is what the Monte Carlo evaluator will call).
- **Mesh.** The line is cut at quantiles of the reference and of every component, at levels 0.5,
  0.15, 0.02, $10^{-3},10^{-5},\dots$ down to a tenth of the tolerance in both tails, plus finite
  support ends, plus user breakpoints; the parts of a `MixtureModel` are cut one by one. Cutting at
  each density's own quantiles is what keeps a narrow density from falling between the nodes of a
  wide piece. Distributions' wrappers are looked through: a moved or scaled distribution
  (`AffineDistribution`, which `location_shift` makes of anything but a skew-$t$) is cut at the
  points of its base, mapped; a `Truncated` one at the points of the untruncated distribution
  between its bounds, its bounds and its own quantiles. Without this a part of a shifted mixture
  $10^4$ times narrower than the rest lost its mass, up to its whole weight, with
  `converged = true`.
- **Refinement.** Gauss–Legendre of fixed order on each piece (12 nodes by default), compared with
  the same rule on the two halves; a piece is halved until the masses, the per-component EMR, the
  EMR of the equal-weight mixture and the diagonal of $C$ agree to `rtol` relative to their totals.
  An EMR far below the masses is therefore accurate in absolute terms, not relative to itself:
  the mesh cuts each density at `rtol`/10 of its own mass (a component $10^4$ times narrower than
  the reference has its EMR $4\times10^{-6}$ low in relative terms), and pieces holding less than
  $10^{-18}$ of every mass are not stored, so an EMR below that is not resolved ($N(20,1)$
  against $N(0,1)$: $2.7\times10^{-27}$ for $1.2\times10^{-23}$). At the EMRs of the papers,
  0.2–0.5, neither matters. Undeclared jumps are found by the halving, with no loss of accuracy, at the cost of more nodes
  (about 700 instead of 400 in the test case).
- **Tails.** Beyond the outermost cut, pieces of doubling width are added until two in a row are
  negligible and shrinking. A power-law tail then gives a geometric sequence of contributions, and
  the rest of $C$ beyond the last piece is added as a geometric series in the ratio of the last
  two; the tail is extended until that rest is negligible too. Until December 2026 the rest was
  dropped: for a tail that falls slowly it is many times the last piece (seven times for
  $y^{-1.2}$), and $C$ came out up to about 11 `rtol` short with `converged = true`. Added as soon
  as two pieces were negligible, it overshot at coarse tolerances (32 `rtol` at $10^{-3}$), where
  their ratio is not yet that of the tail. The masses are not extrapolated. When the tail has not
  died out after 120 doublings, the rest is summed as a geometric series if its ratio is below one
  and set to infinity otherwise. This is what returns ESS $=0$ for a divergent $\int p_j^2/p$ and
  the right value just short of divergence.
- **Grading.** Beyond the outermost cuts of each density, and of each part of a mixture, no
  piece is more than 16 times as wide as its distance from them plus an eighth of the range
  between them. A wider piece is cut where the tail extension would cut: one, three, seven, …
  eighths of that range beyond the outermost cut. The first piece of each tail is bounded in the
  same way. Without this, a far breakpoint or a much wider component left one piece whose 12
  nodes all lay beyond where $\int p_j^2/p$ had died out, and the piece and its halves agreed on
  nothing: the ESS of $N(0,1.41421^2)$ against $N(0,1)$, with breakpoints at $\pm10^6$, came out
  0.264 instead of 0.00449, with `converged = true`, and one component's ESS depended on the
  others in the design. Of the designs of the two papers' tables, grading changes those of [P2]
  against the Outlook-at-Risk reference of December 2018: in one variable 1,164 nodes instead
  of 1,116, results moving by $2\times10^{-12}$; in two 443,332 instead of 434,680, by
  $10^{-13}$ (445,632 and 436,992 with the nodes kept by cell, §4.7). The cost is two quantiles of each density, 2–4% of a
  design of one variable. The factor was 8 at first: as accurate in the tests, but it changed a
  design of [P] too and gave the joint grid 530,960 nodes. Node counts also moved with the
  references that `fit_skewt` refits since it finds an optimum on a bound (parameters moving by
  $4\times10^{-8}$ relative at most): ungraded, the design of one variable above had 1,128
  nodes before the refit, and those of [P]'s Tables 4 and 5 for December 2018 have 1,152 and
  1,176 instead of 1,164, their tables moving by $3\times10^{-7}$ at most.
- **Where the reference's log density is $-\infty$.** That of a normal, a Student-$t$ or a
  skew-$t$ squares the outcome and is $-\infty$ beyond about $1.3\times10^{154}$ standard
  deviations; that of a slightly wider component is still finite there, and a node there makes
  $\int p_j^2/p$ infinite. Pieces graded out to a breakpoint at $10^{160}$ to $10^{300}$ put
  nodes there: the ESS of $N(0,1.3^2)$ against $N(0,1)$, and of $1.2\,t_3$ against $t_3$, came
  out 0 with `converged = true`. Points are no longer graded where the reference's log density
  is $-\infty$. Some nodes cannot keep out: those of the piece out to a breakpoint between
  $10^{154}$ and $10^{156}$ or of the tail beyond it, those of a companion with mass out there
  (a Pareto with index 0.05). Such a node is one in `insupport(reference, x)`, more than
  $10^{50}$ interquartile ranges from the reference's median, at which the reference's log
  density is $-\infty$ and a component's is finite. The true log density is not known there (about
  $-711$ for a Student-$t$ with one degree of freedom at $1.5\times10^{154}$), and every
  component is left out of $\int p_j^2/p$ at such a node, not of the masses. What is left out
  is negligible when the integral is finite, and lost when it diverges only that far out. The
  integrals of the components whose log density is finite there are marked unresolved
  (`_left_out!`), and `_settle!` flags the design unless each of them comes out infinite
  anyway, as for a Cauchy component against a normal reference. Nearer, a log density of
  $-\infty$ is a zero of the reference's own, as in a gap between the parts of a mixture
  (which Distributions' `insupport` does not see), and $\int p_j^2/p$ is infinite. $10^{50}$
  interquartile ranges is far beyond where a log density is $-\infty$ because its true value
  is below `-floatmax()` (that of a Gumbel, from about 450 interquartile ranges), and short of
  where a Student-$t$ overflows:
  $7\times10^{153}$ interquartile ranges for one degree of freedom, $10^{124}$ for 0.01,
  $8\times10^{93}$ for 0.005. The median and the interquartile range are computed only when a
  node needs them. The first version of the rule counted every node strictly inside the
  reference's range, left out only the components whose density is 0 in floating point, and
  flagged every design with such a node. A reference with a gap was flagged though every
  number was exact (two uniform parts against $U(0,3)$, two Beta(2, 2) parts against
  $N(1.5,1)$), and so was $N(0,10^{-8})$ next to a Cauchy or a Laplace with scale 1000 and a
  breakpoint at $-10^{300}$. And $1.3\,t_{0.8}$, whose log density at
  $1.5\times10^{154}$ is $-640$, had an ESS of 0 against $t_1$ with a breakpoint from
  $10^{154}$ to $10^{155}$; it now has the exact 0.9016, flagged. On a scan of 1,282
  breakpoints from $10^{140}$ to $10^{300}$ and of 83 companions (Pareto, log-normal and Lévy
  distributions with very heavy tails), no ESS of $N(0,1.3^2)$ is wrong; 14 breakpoints, from
  $10^{154}$ to $5.6\times10^{155}$ on either side, and 34 companions are flagged (48 when every
  design with such a node was).
- **Logs.** $C$ is accumulated as $\Delta\exp(\log p_j+\log p_k-\log p)$, on pieces whose nodes are
  not kept when they carry no mass: its integrand can peak where the densities underflow. The
  rounding error of that expression ($\epsilon_{\text{mach}}$ times the size of the logs) is used as
  a floor on the tolerance for $C$ only — applying it to the masses lost tail mass, a bug caught by
  the captured-mass check during development.
- Accuracy, as asserted in the tests: closed forms to $10^{-8}$ or better — $N(0,1)$ against $N(a,1)$
  ($\mathrm{ESS}=e^{-a^2}$), Gaussian scale up to $\sigma_j=1.414\,\sigma$, $U(0,1)$ against $U(0,2)$
  (EMR $1/3$, ESS $0$), Student-$t$ pairs on both sides of $\nu_j=\nu/2$, a reference that is a
  mixture of the components (EMR $0.5$, ESS $1$ at its weights) — and direct numerical integration
  elsewhere.
- Cost: 8 skew-$t$ components against a skew-$t$ reference give about 1,700 nodes in 19 ms, almost
  all of it the quantiles for the mesh; EMR of a mixture then takes 3 µs and ESS 40 ns, without
  allocation.
- **Ends where a density is unbounded.** Near 0 numbers are dense enough to come as close to the
  end as the tolerance needs. Elsewhere the nodes of the last pieces round onto the end, where
  the density is infinite (Beta(2, 0.6) at 1, a gamma with shape below one moved off 0), and the
  evaluator threw. At such a node the density is now taken at the nearest number towards the
  inside of the support where it is finite. Moved and scaled, a density is infinite on every
  number that rounds onto the end of the distribution it moves, which near 0 is many, and
  Distributions gives that infinity outside the support too: Beta(2, 0.5) moved to $[-1,0]$ is
  infinite from $-5.6\times10^{-17}$ to $1.1\times10^{-16}$. A node outside the support has
  density 0. From a node inside, the search doubles its step until the density is no longer
  infinite, then halves the last step down to the first finite number. Doubling alone, on both
  sides, stepped over the support from most nodes in such a run, and the evaluator threw
  (Beta(2, 0.8) − 1 next to a Gamma(0.5, 1), which puts nodes at $7\times10^{-25}$); and taking
  the larger side gave nodes just outside a moved end the density inside it. A mixture is
  searched part by part, and so is a mixture moved as a whole (what `location_shift` makes of
  one), each part moved. Searched as one distribution, Beta(2, 0.5) and $U(0,2)$ in equal parts
  moved by $-1$ gave $10^{-17}$, outside the Beta part, the density inside that part, found
  $8.7\times10^{18}$ numbers away (flagged). Searched in the unmoved mixture instead,
  $10^{-17}$ rounds onto the end of the Beta part, and the search there finds the same density
  one number away, without a flag. What lies within one unit in the last place of the end is
  lost, and the refinement cannot do better. For Beta(2, 0.6) against $U(0,1)$ the last unit
  below 1 holds $4\times10^{-10}$ of the mass and $9\times10^{-4}$ of $\int p_j^2/p$: the EMR is
  exact to $10^{-13}$, the ESS $7\times10^{-4}$ too high. For a gamma with shape 0.7 moved to
  1.6 the last unit holds $10^{-11}$ of its mass, and its ESS against a Laplace is
  $5\times10^{-7}$ off.
- `converged = false` (with a warning) when halving gives up on a piece (after 40 halvings, at
  adjacent numbers, or when the 200,000 pieces have run out) while the whole and its halves
  still disagree on a mass, a misclassification rate or an integral $\int p_j^2/p$ that comes out
  finite; when the tail masses have not died out; and when a density had to be taken further
  than the next number from a node. The first applies to the ends above when what is lost
  exceeds the tolerance, and not otherwise. Against a normal reference, the moved gamma
  converges: next to its end halving gives up on $\int p_j^2/p$ alone, which is infinite through
  the normal's tails whatever the end holds. Before the condition on finite integrals, it
  converged against $N(1,1)$ and not against $N(2,3)$. The last is for a moved density whose
  end has landed where numbers are denser than at its own end: Beta(2, 0.5) moved to $[-1,0]$
  loses $8\times10^{-9}$ of its mass on the numbers within $5.6\times10^{-17}$ below 0, where
  the halving sees a finite density and agrees. It fires whatever those numbers hold.
- Not covered: densities without `quantile`; element types other than `Float64`.

**As built (M6, `src/evaluation/montecarlo.jl`, `scripts/replicate_paper.jl`).**

- `MonteCarlo(n; rng, normalize = true)` is a second method for `discretize`: the nodes are $n$
  draws from the reference, in the order drawn, $\beta_i=1/n$, and column $j$ of $M$ holds the
  importance weights of component $j$, self-normalised by default. EMR and ESS on that design are
  (8.1) and (8.2) exactly. Nothing else in the package changes, so
  `synthesize(...; method = MonteCarlo(10^6; rng))` is the whole analysis on draws.
- **Captured mass.** The design has a new field `captured`, the average density ratio
  $\frac1n\sum_ip_j(y^i)/p(y^i)$ of each component before normalisation; `captured_mass` returns
  it (for a quadrature design it equals `mass`). `mass` remains the column sums of $M$, which is
  what the ESS formula needs. `normalize = false` keeps the weights $p_j(y^i)/(n\,p(y^i))$.
- **Logs.** Ratios are formed in logs and scaled by the largest before exponentiating, so a
  component far heavier-tailed than the reference at one draw does not overflow.
- **Shared baseline.** A tilt on percentiles is its baseline rescaled piecewise, so the log
  density of each distinct distribution is computed once per sample: with eight components that
  are the baseline or tilts of it, one skew-$t$ evaluation per draw instead of eight. A component
  with no density at any draw is an error under normalisation and a column of zeros without it.
- Cost at $n=10^6$ with the eight components of Dec 2007: 0.36 s for the design, 0.25 s for each
  set of weights (11–14 Newton iterations over $10^6$ rows), about 1 s for `synthesize`.
- Accuracy against quadrature, Dec 2007: at $n=2\times10^5$, over twelve samples, the EMR is within
  $4\times10^{-4}$, the ESS within 0.2 points, the weights within 0.001, and the same components
  are tied or at zero. That is far less noise than in the published tables, because the tilts
  are exact: most of the sampling error of [P]'s procedure comes from estimating the tilts and
  the percentiles on samples, not from the importance sampling.
- **The authors' procedure is a script, not a mode of the package**
  (`scripts/replicate_paper.jl`, function `authors_procedure`): a baseline sample for the tilts,
  ET–IS weights on the reference sample, the backstop from resampled percentiles, the percentiles
  of every row by resampling. It builds its design with `EvaluationDesign(nodes, β, M)` and uses
  the package's optimiser. Inside the package it would have needed a result type with
  sample-based percentiles and components known only through their weights — a second code path
  serving replication alone. The script prints each table of [P] four ways (published, exact,
  Monte Carlo evaluator, authors' procedure averaged over several runs) and lists the published
  entries that the runs do not account for. It is loaded and run on a small sample in the tests.
- With indicator scores the tilting vector that [M] finds by twenty Newton steps on the sample
  has a closed form — the target probability of each interval over the share of the sample in
  it — and the two agree to $10^{-14}$ in the hardest cases of [P] (checked for the tilt with
  ET-ESS 0.6% and for a three-percentile backstop). The script uses the closed form.
- **A limit of the quadrature evaluator found here.** When $\int p_j^2/p$ diverges at a *finite*
  end of the support the divergence test of M2, which covers infinite tails only, does not see
  it, and there are three outcomes. The ESS is exactly 0 when the first pass already overflows
  (Gamma(0.7, 1.5) against LogNormal(0, 0.6), or Uniform(0, 2) against Uniform(0, 1)). It is
  astronomically small, about $10^{-283}$, with `converged = true` when the cross moment is
  only astronomically large (Gamma(3, 0.4) against the same log-normal). And for a divergence
  that is a small power or a logarithm it is a plausible-looking small value with
  `converged = false` and a warning: Uniform(0, 1) against Beta(2, 2) gives 0.061 (0.064 and
  0.071 at other `rtol`), an exponential against Gamma(2, 1) 0.017, Beta(0.5, 2) against
  $N(0,2)$ 0.004, all really 0. The `ess` docstring lists the three and says to check
  `converged`.
- Not done: standard errors of the estimates (the tests compute that of the EMR themselves);
  several variables (M9), for which this evaluator is the only one.

### 4.5 Weight optimiser (C7)

The problem is small ($K\lesssim20$), smooth and strictly concave with analytic derivatives (4.5)–(4.7).
In-house **barrier Newton** method:

1. Newton steps with the sum-to-one equality eliminated or carried as a multiplier.
2. Log barrier with parameter $\mu$ on $\alpha_0-\alpha_j$ when the modal constraint is on, and on
   $\alpha_j$ itself (needed for $\epsilon=0$; harmless otherwise).
3. Backtracking / fraction-to-boundary line search; $\mu$ decreased geometrically with warm starts.
4. **Active-set polish**: identify binding constraints from slack and multiplier, re-solve on that
   face, verify multiplier signs. This gives *exact* ties ($\alpha_j=\alpha_0$) and, for
   $\epsilon=0$, exact zeros — the published $\hat\alpha$ columns are sparse and tied.

Cost: one Hessian is $O(nK^2)$ — tens of milliseconds at $n=10^6$; warm-start from a subsample.
Free checks: the identity $\lambda_0=\sum_j\alpha_jg_j+K\epsilon$ and the floor (4.8).

Evidence from the prototype used for methodology §10.5: steps 1–3 alone, with $\mu$ down to $10^{-10}$,
reproduced both weight columns of [P, Table 4] (Dec 2007) to two decimals. An earlier variant *without*
the positivity barrier left the simplex at $\epsilon=0$: step 2 is required. Duplicate components make
the $\epsilon=0$ solution non-unique: detect collinear columns and warn.

**As built (M3, `src/optimize/`) — an active-set Newton method instead of the barrier plan above.**
The constraints are few and linear and the objective is concave, so the faces of the feasible set
can be searched directly; this gives exact ties and exact zeros without a barrier parameter or a
separate polish.

- **Working set.** Components tied to the baseline share one variable with it; components at zero
  (possible only for $\epsilon=0$) are removed; the rest are free. On that face a Newton step is
  taken subject to the weights summing to one (Cholesky of the reduced Hessian, scaled to a unit
  diagonal). The multiplier of the sum is $\lambda_0$ of methodology §4.5.
- **Steps.** A step stops at the first constraint it meets, which joins the working set. With
  $\epsilon>0$ the prior keeps the weights positive, and a step covers at most 99% of the distance
  to zero. Backtracking line search on the objective.
- **Releasing.** When a face is solved, the multipliers of §4.5 are checked and the constraint with
  the most negative one is released; with none, the point is the optimum. A component released
  from zero is first moved off it by a small amount that measurably raises the objective, because
  the Hessian can be unbounded at zero (a component with mass where the reference has almost none).
  The weight is taken from every component in proportion, by steps from $10^{-3}$ down; failing
  that, from one block of the face alone (a component, or the baseline with those tied to it),
  where the quadratic model predicts a measurable gain, starting from the model's best step but
  at most half the way to a constraint. A component at zero whose multiplier is within the
  tolerance is released all the same when that model predicts a measurable gain for the step
  that is tried. With every multiplier within the tolerance, two more moves are tried, each
  where the model predicts a measurable gain and the objective finds one: a tie released, when
  the Newton step without it gains; and weight moved from one component alone to another, the
  model's best step, at most the whole weight of the first and half the way to the weight of
  the baseline. The second can do what no step on the face does: untie a component (it falls
  below the baseline), untie all of them (the baseline rises above them), or go along a
  direction that the ridge of a singular face holds back. A release that is refused leaves the
  face as it was, and the count of steps without help from the objective goes on.
- **Start.** Strictly inside: baseline $2/(K+1)$, the others $1/(K+1)$.
- **Stopping.** Near the optimum the objective is too flat to rank two points — the "flat
  objective" behind the two-decimal reproducibility of the published weights — so the last Newton
  steps are taken without a line search, until each is below $10^{-10}$ of its weight. The
  tolerance is relative so that weights of order $\epsilon$ are solved as accurately as large ones.
- **Linear dependence.** If the reduced Hessian is singular (duplicated scenarios with
  $\epsilon=0$) a ridge is added, the result carries `unique = false`, and a warning is issued. With
  $\epsilon>0$ duplicates get equal weights and the solution is unique.
- **A smallest $\epsilon$.** A positive $\epsilon$ below $10^{-150}$ is refused (ten thousand times
  the square root of the smallest normal number, rounded to a power of ten). The weights it keeps
  positive are of its order and the curvature it adds is $\epsilon/\alpha^2$: below about
  $10^{-161}$, $\alpha^2$ underflowed, a weight shrank a hundredfold a step, and the search ended
  with NaN. A Hessian with a non-finite entry now gives a NaN direction at once, and the search
  ends unconverged, instead of a ridge loop that a stricter LAPACK would never leave.
- **Three things found by testing**, each now covered by a test:
  1. with a very small $\epsilon$ ($10^{-9}$) an absolute step tolerance stopped while the small
     weights were still far from their optimum;
  2. a step too short for its gain to be measured failed the line search, and the search cycled
     between two working sets (duplicated baseline);
  3. where the reference has almost no mass the EMR bends so sharply at zero that the best weight
     is positive but of order $10^{-18}$; the search chased it for a thousand iterations. A release
     from zero now requires a measurable gain, so such a weight stays at zero even though the
     first-order condition at zero says otherwise.
- **A node where the reference underflows**, found in review. Where $\beta_i+F_i$ is subnormal,
  $2\beta_i^2/(\beta_i+F_i)^3$ overflowed: the Hessian had $-\infty$ and NaN, and the search
  stopped with the wrong weights and `converged = false` (a normal reference with a component 38
  standard deviations out: $(0.5, 0.5, 0)$ for the optimum $(0.641, 0.359, 0)$). Below
  $1.5\times10^{-154}$ the term is now formed from factors that cannot overflow (methodology
  §8.3); above it the arithmetic is the same as before. A second review found the same symptom
  further out and for other baselines, from the Newton direction rather than the Hessian: for a
  component whose curvature is about $10^{-211}$, the two terms of its step were both near
  $10^{86}$, and their difference had no correct digit, nor the right sign. A step of
  $10^{-69}$ then counted as too short to measure, was taken on trust, and snapped the weight to
  the baseline's ($-34$, 36 and 40 standard deviations with the modal constraint:
  `converged = false`, $\log\pi$ up to 0.22 below the optimum). The step of the block with the
  largest terms is now taken from the others, which the sum of the weights determines. The
  review's 84 such problems (distances 30 to 45 on either side, every baseline, with and without
  the constraint) now match a brute-force grid, and the 12 problems of its random set with a far
  component that ran to the limit of iterations converge in 3 to 15.
- **Near copies**, found in review. With $\epsilon=0$ the path could send the wrong one of two
  nearly identical components to zero and report the result with `converged = true` and
  `unique = true`: a reference $0.5\,N(0,1)+0.3\,N(1.001,1)+0.2\,t_5$ with $N(1,1)$ among the
  components gave the weight 0.3 to $N(1,1)$. Along the difference of the two the objective is
  almost flat. With a gap of $10^{-3}$ the multiplier of the copy at zero asked for a release
  ($5\times10^{-8}$), but moving weight from every component gained $3\times10^{-15}$, too little
  to measure, and the copy was barred; moving it from the twin alone gains $1.7\times10^{-9}$. With
  a gap of $10^{-4}$ the multiplier, $5\times10^{-10}$, is within the tolerance, and only the
  predicted gain of that move ($1.7\times10^{-11}$) shows the copy to be the wrong one. With the
  two additions to the rule above, this case gives the right weights for gaps of $10^{-3}$ to
  $10^{-5}$, in either order and with or without the modal constraint; at $10^{-6}$ the gain,
  $10^{-14}$, is below what can be measured. Left open at first: with the modal constraint, a near
  copy of the baseline that shares the baseline's weight while the baseline is tied with another
  component (3 of 40 random designs at a relative perturbation of $10^{-4}$). A second review
  found that the move from one block could also release such a copy by taking weight from a
  third component, and so reach that configuration where the code before had found the optimum
  ($1.7\times10^{-11}$ lower in $\log\pi$, weights 0.065 apart, with `converged` and `unique`
  true; 3 of its 22,532 adversarial problems). Every multiplier is within the tolerance there,
  and the baseline alone cannot gain weight while another component is held at its value. The
  last two moves of the rule above undo it: weight from the copy to the baseline alone, which
  unties the rest, or a tie released, after which the Newton steps move the weight. The same
  review found that a release from zero was predicted for a step twice as long as the one tried:
  a release that could not succeed was made, refused, and made again sixty steps later, until
  the limit of iterations. Both are fixed. A third review found that a far component and a near
  copy of it reach zero in the same step, and only the one that stopped the step was counted at
  zero: the other, free at zero with an unbounded curvature, made the Newton direction NaN, and
  the search ended with `converged = false` and a residual of NaN. Every weight that a step sends
  to zero is now at zero; and the gain predicted for releasing a tie leaves out the components
  that do not move, whose unbounded curvature times a zero step was NaN (a tie costing
  $7.7\times10^{-11}$ in $\log\pi$ was kept). What remains, all with $\epsilon=0$ only (the
  posterior mode is not affected):
  - where no gain can be measured, the weights are not identified along the flat direction (at a
    relative perturbation of $10^{-5}$ a copy can hold 0.06 of the weight at a cost of
    $1.3\times10^{-13}$ in $\log\pi$);
  - copies nearer than an $L_1$ distance of about $10^{-5}$ make a face singular, where the ridge
    holds the Newton steps back and the search stops after sixty steps without help from the
    objective, in rare cases up to $5\times10^{-13}$ short of where hundreds more such steps go;
  - with the modal constraint, a configuration that only moves on two pairs of near copies at
    once can undo: each move on one pair alone gains too little to be measured, or its release is
    refused. The third review found it with copies $10^{-3}$ to $4\times10^{-2}$ apart in $L_1$,
    in 51 of 5,440 constrained problems with three to six copies and 72 of 1,780 with a copy of
    each of four normals: up to $3.3\times10^{-8}$ below the optimum in $\log\pi$, with weights up
    to 0.19 off, and `converged` and `unique` true. The same happens at v0.3.0. Any such result is
    below the posterior mode with $\epsilon=10^{-15}$, which is a feasible point: comparing the
    two shows it. A Newton step with the component at zero set free would make both moves; it
    is not done, as it adds a rule to the search for a case the default does not meet.
- **Verification.** On 150 random designs in the test suite (and 9,000 more, including duplicated
  and nearly duplicated components, during development) the result satisfies the first-order
  conditions computed independently of the solver, with a weight at zero within the release
  tolerance $10^{-9}$, the identity $\lambda_0=\sum_j\alpha_jg_j+
  K\epsilon$ and the floor (4.8); it matches a brute-force grid for two and three components; a
  reference that is a mixture of the components returns its weights to $10^{-9}$ with an exact
  zero on a component that is not in it; with a near copy of one of them added, the mixture's
  weights do better than the result by at most $10^{-12}$ in $\log\pi$, and the result is
  within $10^{-6}$ of them wherever the objective can tell them apart (40 random designs at each
  of the relative perturbations $10^{-2}$ to $10^{-5}$, with and without the modal constraint;
  it cannot at $10^{-5}$, nor in one design at $10^{-4}$). With up to three near copies, of
  copies too, the result is never below that of the same design without one of them by more
  than $10^{-12}$ (150 designs, every baseline). On the second review's 41,892 adversarial
  problems and 44,995 more generated alike, against the code before the first of these fixes
  (35afe16): the result is higher in 10,799, lower in 3 (by $1.8\times10^{-13}$ to
  $4.6\times10^{-13}$, where that code took over 400 iterations), and the 220 searches that did
  not converge, 219 of them at the limit of iterations, converge; the case studies give the same
  weights, to $10^{-13}$, in the same number of iterations and the same time.
- **Replication** *(historical: the test of M3, since replaced by the replication from the raw
  percentiles in `test/test_synthesis.jl`, §4.2)*. From the published parameters, with the
  tilted densities and the backstop built by hand in the test (closed form (6.6)): both panels
  of [P, Table 4] and Table 5 —
  $\hat\alpha$ equal to the published two decimals for Dec 2007 and for Table 5, within 0.012 for
  Dec 2018; $\alpha^*$ within 0.005, 0.009 and 0.021 respectively; ties and zeros as published
  (methodology §10.5).
- **Precision.** The tolerances of the search are constants set for `Float64` (a relative step
  of $10^{-10}$, a gain of $10^{-12}$, a residual of $10^{-8}$), below what a `Float32` resolves:
  on a `Float32` design the search ran to `maxiter` with weights up to $4\times10^{-4}$ off. A
  design in a precision below `Float64` is therefore solved in `Float64` and the weights rounded
  back to its type; they are then within $10^{-8}$ of those of the `Float64` design it was
  rounded from. `BigFloat` designs are solved in their own type.
- Cost: 0.15 ms for the eight components of Dec 2007 (11–14 iterations on 500 nodes); typically
  5–20 iterations, at most 24 on the random designs of the tests; up to about 340 where copies
  nearer than $10^{-5}$ make a face singular (the adversarial problems above).
- A finding for §4.5: when a component's multiplier is zero — a reference that is exactly a
  mixture of the *other* components — its posterior-mode weight shrinks like $\sqrt\epsilon$, not
  like $\epsilon$ ($1.8\times10^{-4}$ at $\epsilon=10^{-8}$ in the test case). The floor (4.8)
  still holds.

### 4.6 Plots, documentation, continuous integration (C10)

**As built (M8).**

- **Functions.** `plot_densities`, `plot_cdfs` (any distributions, given as they are or as
  `label => distribution`), their versions ending in `!` that draw into an axis, `plot_synthesis`
  (a result against its reference: densities and c.d.f.s of the reference, the baseline and the
  synthesis under both sets of weights) and `plot_scenarios` (one panel for each scenario over the
  baseline, from a result or from a baseline and scenarios). They are declared and documented in
  `src/plots.jl` and get their methods from `ext/ScenarioSynthesisMakieExt.jl` when Makie is
  loaded; without it, the error says which package to load.
- **Jumps.** A tilted density has jumps, and an even grid draws a jump as a slope. The curve is
  evaluated on the grid and at the two neighbouring floating-point numbers of every jump
  (`_jump_points`: the targets of a `PercentileTilt`, the knots of a `ScoreTilt`, those of the
  parts of a mixture, those of the base of a moved or scaled distribution, mapped, and those of a
  truncated one between its bounds, with the bounds that lie inside the untruncated support), so
  that jumps are vertical. A moved or scaled distribution evaluates its base at $(x-\mu)/\sigma$,
  which rounds, so a mapped point $\mu+\sigma v$ can miss the jump by a number or two (7 of 24
  in a test); it is moved to the nearest number whose neighbours lie on the two sides of the
  jump. This part needs no plotting package and is
  tested without one. The ends of a bounded support are not treated as jumps: next to one a
  density can be unbounded (a gamma with shape below one), and a point that close would set the
  scale of the plot.
- **Range.** From the 1st to the 99th percentile of the distributions, the widest over all, unless
  `limits` is given.
- **Colours** are fixed by what a curve is — reference in ink and dashed, baseline blue, the
  synthesis or a scenario orange, the maximum-likelihood synthesis aqua and dashed on top of the
  posterior-mode one — and every figure with more than one curve has a legend, so identity never
  rests on colour alone. `plot_densities` and `plot_cdfs` with several curves use a fixed order of
  eight hues set on their own axis; the versions ending in `!` leave colours to the axis they are
  given.
- **Figures of [P]** (`scripts/paper_figures.jl`, run in the `docs` environment): Figures 1 to 5
  redrawn from the published percentiles. Differences from the paper, on purpose: exact densities
  where the paper draws histograms of its samples; jumps of the tilted densities as steps where
  the paper's curves smooth them; in Figure 1 the scenarios' point forecasts are listed under the
  densities on the same scale, because on the baseline curve those of December 2007 overlap.
  Figure 3 is one file for each date.
- **Documentation site** (`docs/make.jl`, Documenter): a home page, the case study of [P] step by
  step, a guide to the parts, the plots, the methodology, and the reference of every exported
  name. Every example is run at build time, figures included, so the build is a test of the
  examples. The methodology page is `docs/method/methodology.md` itself, copied at build time with
  its display formulas and section links converted to Documenter's syntax; a link to a section
  that does not exist stops the build.
- **Continuous integration** (`.github/workflows/CI.yml`): the test suite on Julia 1.10 and on the
  current release, and the documentation build, on every push to `main` and every pull request;
  on `main` the site is deployed to the `gh-pages` branch. The run on the current release
  uploads the coverage of the tests to Codecov.
- Not done: a recipe for Makie's own `plot`; plots of the weights (a bar chart of a table that is
  already short); interactive plots.

### 4.7 Location shift and several variables (C13–C15, C17)

As built (M10–M13: `src/distributions/copula.jl`, `src/evaluation/grid.jl`, the methods for
joint distributions in `montecarlo.jl`, `scenario.jl`, `synthesis.jl`, `plots.jl`; tests in
`test/test_shift.jl`, `test_copula.jl`, `test_risks.jl`, `test_plots.jl`).

- **Shift.** `location_shift(d, m)` returns `d` moved by `m − median(d)`: a `SkewT` with another
  location for a `SkewT`, Distributions' affine wrapper otherwise, which the quadrature mesh and
  the plots look through to the parts of a mixture and the jumps of a tilt. The median of a symmetric
  skew-$t$ is taken to be its location, so that a forecast is hit exactly and a scenario with
  the forecast of the baseline is the baseline object itself. A scenario keeps the forecast, not
  the density (`_LocationShift`), and becomes a density when it meets a baseline, like a tilt.
- **Copula density.** $\log p(y)=\sum_k\log f_k(y_k)-\tfrac12\log|\rho|-\tfrac12z'(\rho^{-1}-I)z$
  with $z_k=\Phi^{-1}(F_k(y_k))$ formed from the logarithm of the nearer tail
  (`norminvlogcdf(logcdf)` below the median, `norminvlogccdf(logccdf)` above). No clamping: at
  $y=\pm60$ scales the score of a skew-$t$ is still exact and the density finite. Other
  marginals are exact as far out only if their log tails do not round. Tilts have methods that
  do not round, and mixtures and affine wrappers go through the internal `_logcdf` and
  `_logccdf` (methodology §12.4). The grid refuses a score that is infinite where the density is
  not, except at an end of the support or beyond it, where the tail probability is 0 exactly:
  a node there, which pieces a unit in the last place wide put on the end of $U(0,1)$ next to
  Beta(2, 0.6), has density 0. And except just inside a finite end of a moved or truncated
  marginal, where the tail rounds to 0 on the numbers that round onto the end: Beta(1, 1) − 1
  on the $5.6\times10^{-17}$ below 0, where Beta(2, 0.6) − 1 puts nodes, or
  `truncated(Normal(); upper = 0)` on the $7\times10^{-17}$ below its bound. Within $10^{-8}$
  interquartile ranges of the end the tail is taken there as the density times the distance to
  the end. The grid used to refuse these marginals, while the design of one variable took
  them. Density 0, the rule at the end, would make $\int p_j^2/p$ infinite at such
  a node of the reference wherever a component's density is not 0. Further from an end a tail
  of $-\infty$ is still refused: the density would give a wrong score there (truncated at 10, a
  normal whose upper tail is computed as $\log(1-F)$ has density times distance nine times its
  tail at 9). $\rho^{-1}-I$, the Cholesky
  factor and $\log|\rho|$ are computed once in the constructor, which refuses a matrix that is
  not a correlation matrix with a smallest eigenvalue of at least $10^{-10}$. Whether a Cholesky
  factor exists does not decide it: for matrices of rank below their size, rounding let about
  half through, with densities of $+14.6$ at the origin and $-10^{11}$ a hundredth away.
- **Draws.** $z=L\varepsilon$, then the quantile of each marginal at $\Phi(z_k)$, from the upper
  tail when $z_k>0$. The cost is the quantile of the marginals: about 20 µs for a skew-$t$.
- **Skew-$t$ distribution function, eight times faster.** Its integrand closed over a variable
  assigned in two branches, which Julia boxes: every evaluation of the integrand allocated. The
  two integrals are now in functions of their own; results are bit for bit the same. Without
  this the Monte Carlo evaluator of two variables took 18 s for $2\times10^4$ draws, with it 3 s.
- **Monte Carlo, any dimension.** The draws are the columns of a matrix and each is a node; the
  rest is the code of one variable (`_importance_design`). Any `ContinuousMultivariateDistribution`
  with `rand` and `logpdf` works, not only copula distributions.
- **Grid for two variables** (methodology §12.6). `Quadrature` on joint distributions: each axis
  is cut into the final pieces of the quadrature of one variable run on the marginals
  (`_quadrature(...; keep = true)` hands them back), with at most 8 Gauss–Legendre nodes a
  piece. Log densities on the grid are formed from vectors on each axis; the cross moments are
  summed in logs before negligible nodes are dropped; $C_{jj}$ is infinite when it is for a
  marginal. The first version cut the axes at quantiles only, without the tail extension: the
  effective sample size of a component 2.5 standard deviations from the reference was wrong in
  the fifth digit, because $\int p_j^2/p$ lives beyond where either density has mass. The design
  is refused above $6\times10^7$ entries (nodes times densities) with a pointer to `MonteCarlo`.
  Each axis takes only the breakpoints within the range of its own cuts. Applied to both, a
  breakpoint at 50 meant for growth in percent cut the axis of an interest rate in decimals 5000
  standard deviations out, and widened the first piece of both its tails: the effective sample
  size came out 0.5% too large (1.9% with breakpoints at $\pm10^4$), and the design was flagged.
  Of the pieces of one variable an axis keeps those that hold a share of a mass, a rate or a
  finite $\int p_j^2/p$, and one more on each side, the next one out. The test below on the
  outermost pieces needs the true outermost ones: until December 2026 the outermost piece kept
  held $2.9\times10^{-5}$ of a converged $\int p_j^2/p$ (the next one out $1.2\times10^{-17}$),
  and an exact design had `converged = false`.
- **Cells.** The pieces are chosen for the marginals; the grid then compares each cell with its
  four quarters on the integrals of one variable (`_tracked`: masses, misclassification rates,
  $\int p_j^2/p$, the rate of the equal-weight mixture) and cuts it in four where they disagree
  by more than `rtol` of the total of an integral, eight times at most, within the limit of
  $6\times10^7$ entries. Without this, at $\rho=0.99$ a shifted normal distribution with unit
  standard deviations had its misclassification rate 1.7–4% too high and the design
  `converged = true`: the two densities differ along a band about $1/|\Sigma^{-1}\delta|$ wide,
  0.024 there, much narrower than the pieces. Now it is within $1.2\times10^{-9}$, and other
  shifts at 0.99 within $5.9\times10^{-9}$ (methodology §12.6). Halves of a
  piece are computed once and shared by the cells along it, the quarters are summed without
  being stored and built only when a cell is cut, and marginals that several densities share
  have their terms computed once. Above the median the normal score is taken from the upper
  tail directly (`_normal_score` computes the lower one first). On the joint panel of [P2] no
  cell is cut, and 6,244 of 7,800 are compared: the design takes 0.31 s instead of 0.13 s, the
  synthesis 0.5 s instead of 0.27 s (and about 0.6 s more for a first call, which compiles);
  results move by $4\times10^{-13}$ at most. A cell is compared unless it holds less than a
  thousandth of `rtol` of every integral, and a higher threshold would save little: 4,865 cells
  hold more than `rtol` of some integral, most of them of an $\int p_j^2/p$ or of the reference's
  mass. The comparison itself cannot be much cheaper: a rule with fewer nodes would miss a band
  as narrow as the one above more often, not less.
- **Nodes kept.** The cross moments are summed over all nodes; the nodes themselves, which are
  what `emr` and the weights see, are kept with their cell if it holds more than $10^{-5}$
  times `rtol` of a mass or of a misclassification rate. The first version of the cells kept a
  node if it held $10^{-17}$ of a mass. Along the band the cells are cut, each cut leaves a
  node a quarter of its mass, and when the two densities are far apart the rate lives where no
  node holds that much: rates of $10^{-12}$, $5\times10^{-14}$ and $4\times10^{-17}$ ($\rho$
  of 0.99, 0.995 and 0.999) came out 0.6%, 33% and 99.9% low with `converged = true`, and a
  smaller `rtol` made it worse. The effective sample sizes and the weights did not move.
  `converged` is now also false when the cells dropped hold more than `rtol` of a mass or a
  rate. The joint panel of [P2] keeps 445,632 nodes instead of 443,332. Near a correlation of
  $\pm1$ the cells are cut many times, and the nodes are stored one vector each: six shifted
  components at $\rho=0.9999$ give 8.3 million nodes, 6 s and 2.6 GB, and the design is flagged
  (8.2 million with the rule on nodes).
- **What the grid does not guarantee.** The axes reach as far as the integrals of the marginals
  need. `converged` is false, with a warning, when a cell still disagrees with its quarters
  after eight cuts or the limit is reached, when the cells dropped hold more than `rtol` of a
  mass or a misclassification rate, when a density does not integrate to one within
  $\max(10^{-6}, 10\,$`rtol`$)$, or when the outermost pieces hold more than that share of a
  mass, a
  misclassification rate or a finite $\int p_j^2/p$. The grid is not extended beyond the axes:
  a component at correlation 0.99 against independent variables has $\int p_j^2/p$ along the
  diagonal far beyond them, and is flagged (its effective sample size comes out 2.5 times the
  exact one). Nor does `converged = true` bound the error of the whole at strong correlation:
  each cell is held to `rtol` of a total from the first pass, which overstates a small
  misclassification rate on cells wider than the ridge (4 times at $\rho=0.999$, up to 18 at
  0.9999), and the errors of thousands of cells add up. Shifted across the ridge, normal
  distributions with standard deviations 1 and 2 have their rate up to $3.5\times10^{-8}$ off
  at 0.999 and $3.8\times10^{-7}$ at 0.9999 in designs reported as converged (the last
  $5\times10^{-9}$ with `rtol = 1e-12`). Holding the cells to totals estimated again after a
  first refinement, or to a share of the tolerance that falls with their number, would bound
  it more closely. Neither is done: the first refines the cells a second time, and the
  second, `rtol` over the square root of the number of cells, would cut 9 of the 7,800 cells
  of the joint panel of [P2], where none is cut now.
- **Synthesis.** `synthesize` is one method for both cases; the components are univariate or
  multivariate according to the baseline. The distance of each component from the baseline is
  by quadrature wherever a grid exists, otherwise by the method of the synthesis. Percentile
  columns come from the marginals (`_marginal`), which are known for copula distributions,
  normal distributions and mixtures of them, and `missing` otherwise.
- **Backstop of several variables.** Built for each variable from that variable's scenario
  percentiles as in one dimension, with the copula of the baseline. [P2] defines none; [M2]
  fits a symmetric skew-$t$ instead of tilting (methodology §14, item 9).
- **Contours.** `_contour_data` evaluates a density on a grid and returns the levels whose
  upper sets hold given probabilities (cells sorted by density, masses accumulated): the regions
  of highest density. A range that does not hold a region whole is an error, not a wrong
  contour: one that holds less than the probability asked for, and one on whose border the
  density reaches the level. In the second the region goes on beyond the range, its mass there
  is missing from the sums, and the level comes out too low; until the review of December 2026
  it was drawn. The default range, from the 1st to the 99th percentile of the marginals, reaches
  2.33 standard deviations of a normal and the region of 95% reaches 2.45: the level was 13% low
  and the outline held 95.65%. That range is now widened instead: each side on which a region
  reaches the border moves out by a quarter of its range until none does (`_widen_to_regions`),
  with as many more points as the range is wider, so that the cells stay those of the default
  range. A first version kept the points: for Cauchy marginals the range for 99% grew to ±161,
  with cells of 1.6 over a peak of width 1, and the level drawn was 900 times too high, an
  outline that held 82%. The range of a variable now grows to ten times its default width at
  most (`_WIDEN_MAX`), where the default 200 points become 1991, and never takes more than 2000
  points in each direction (`_MAX_POINTS`; asked for 1000, it still grows to ten times the
  width, on 2000 points). A region that goes on beyond is refused: that of 99% for Cauchy
  marginals. A cap at four times the width refused regions that the first version had drawn
  right, those of 99.9% for 3 and 2.5 degrees of freedom; they take 5 to 9.5 times the width.
  A copula of two skew-$t$ marginals on 2000 × 2000 points takes about 0.1 s with its levels, a
  mixture of six of them 0.6 s; widening to the region of 99.9% for 2.5 degrees of freedom and
  drawing it take about 0.5 s for a copula and 3 s for a mixture of six. A range given in
  `limits` that cuts a region is refused, not widened. The grid must also resolve the density,
  and three things see to it. (1) Jumps
  (`_grid_axis`): a point a thousandth of a step on each side of every jump of a marginal in the
  range, the points that cut a tilt into pieces and the ends of a bounded support, each once
  (at an end of the range only the point inside), and each node stands for the outcome nearer
  to it than to its neighbours (`_axis_lengths`), so that no cell lies across a jump. On an even
  grid the density at the node was taken for the whole cell, half a cell times the jump in each
  such cell: with the credit crunch as a marginal the region of 95% held 94.1% and that of 99.9%
  held 99.0%; the backstop panel of `plot_scenarios` for the joint synthesis of December 2018
  held 96.1% for 95%. Against exact integrals the regions of the credit crunch are now right to
  1.2e-4, and on draws the backstop panel holds 95.0%. Until the review of December 2026 the
  jumps were allowed for instead in the tolerance of the sums below, which let those grids
  through, and counted the bound of a truncated marginal twice. A range given from the end of a
  support, an exponential from 0, had the density 0 at its first node for half a cell inside:
  the cells added up to 98.0% and the grid was refused (0.3.0 drew regions of 50 and 90% that
  held 51.6 and 92.0%). The points next to a jump also show what lies there: with an
  exponential marginal and correlation 0.3 the region of 90% runs along the end of the support,
  down towards $-\infty$, in a spike of no mass, and a range given in `limits` that the spike
  reaches is refused (an even grid missed it and drew a region that held 88.6%; half a unit
  lower the range is drawn right). Next to a point where a
  density is unbounded (a gamma with shape below 1, at 0) there are no such points: no grid
  resolves it. (2) At least 1000 cells in every region (`_REGION_CELLS`): a region with fewer
  gets as many more points as give it that many, up to 2000 in each direction, and is refused
  beyond (`_region_grid`). On about 600 bivariate normals, regions of 1000 cells or more held
  their probability to 0.22 percentage points, those of 100 to 300 cells to 1, and those of
  fewer than 30 were off by up to 58. A normal fifty times narrower than another drawn with it
  had 3 cells in its region of half and held 57.8% there, twenty times narrower 88.4% for 90%;
  the sums of the cells were right. Such regions are now drawn on up to 2000 points (that of
  fifty times narrower is refused), and so are the regions of 5% of `scripts/risks_figures.jl`,
  116 to 163 cells on 300 points. (3) The cells must add up to at most 1, and to at least what
  the range holds for certain by the marginals ($P_1 + P_2 - 1$), within half a percent: a peak
  narrower than a cell gives more, one that the nodes miss gives less. Such a sum used to be
  reported as what the range holds. Tested without Makie against the disc of a bivariate normal,
  for marginals with jumps against exact integrals, and for heavy tails against draws.
- Not done: tilting a joint density (C12); the t copula that [M2] has as an unused option; the
  exponents $\gamma_k$ of the "ignoring dependence" variant, which are not density ratios;
  Monte Carlo standard errors.
- **Replication scripts for [P2]** (M14). `scripts/replicate_risks.jl` prints the tables of
  skew-$t$ parameters and each of the five panels three ways — published, exact, and on draws
  from the reference repeated with different seeds — with the largest differences by column,
  the effective sample sizes in detail, the count of published numbers reproduced, and the
  published entries that the spread of the runs does not account for. There is no "authors'
  procedure" to imitate here as there is for [P]: the densities are in closed form, so the
  paper's computation *is* the Monte Carlo evaluator. What remains different is the optimiser:
  the script takes the exact optimum on each sample. `scripts/risks_figures.jl` redraws Figures
  3 to 9 (Figures 1 and 2 are reproductions of Federal Reserve exhibits); the regions of the
  joint densities hold 5 to 95 percent of the probability, as the paper's captions say, outlined
  and not shaded. The paper's own regions hold those shares of the mass inside its plotting box,
  and its "95 percent" region 92% of the distribution (methodology §14, item 14). A test loads
  each script into a module and runs it, the first on few draws.

## 5. Dependencies

Policy agreed with the author: a small core built on Distributions.jl, optimisers in-house, plotting
as an extension.

| Kind | Package | Use |
|---|---|---|
| deps | Distributions | interface (`ContinuousUnivariateDistribution`, `logpdf`, `cdf`, `quantile`, `rand`), `MixtureModel`, existing families as inputs |
| deps | StatsFuns | Student-$t$ and normal pdf/cdf/quantile functions in log form |
| deps | SpecialFunctions | gamma functions for moments |
| deps | QuadGK | c.d.f. integral (5.4), Gauss nodes |
| deps | LogExpFunctions | log-sum-exp |
| deps | LinearAlgebra, Random, Statistics | stdlib |
| weakdeps | Makie | plotting extension, documented stubs in `src/` |
| test | Test, TestItems, TestItemRunner, StableRNGs, Aqua | already set up |
| test | CairoMakie | the plotting extension and the figures script (M8) |
| docs | Documenter, CairoMakie | the site and the figures script; `docs/Project.toml`, with the package taken from the parent directory |

StatsFuns, SpecialFunctions, QuadGK and LogExpFunctions are already in Distributions' dependency tree,
so they add nothing to the install. Each is added to `[deps]` in the milestone that first uses it
(Aqua flags unused dependencies). In `[deps]` so far: Distributions, StatsFuns, SpecialFunctions,
QuadGK, Random, LinearAlgebra, Printf (M2 added none: it uses the Gauss nodes of QuadGK; M3 added
LinearAlgebra for the Cholesky factorisation; M4 added Printf, a standard library, for the result
table; M6 added none, and the test environment gained Random and Printf, which the replication
script loads; M10–M13 added none: the copula uses the normal functions of StatsFuns and the
Cholesky factorisation of LinearAlgebra, the contours Makie's `contour!`). The Student-$t$
functions of StatsFuns work for non-integer and infinite $\nu$; see §4.1 for their far-tail
accuracy.

Not used: Optim/JuMP/Ipopt (in-house optimiser), Roots, LsqFit, Tables.jl.

`julia = "1.10"`. The lower bounds in `[compat]` are the lowest versions under which the suite
passes, each found by holding it at its bound and the others free:
- QuadGK 2.9.4. In 2.0.0 and 2.0.1 QuadGK throws a `DomainError()` without arguments, itself a
  `MethodError`, where the score tilts catch a `DomainError`. Before 2.4.2 the distribution
  function of a skew-t at a `BigFloat` point is not inferred. Before 2.9.2 QuadGK evaluates the
  integrand at the ends of an interval, and 2.9.2 and 2.9.3 fail on tiny intervals. Below
  2.9.4, a score tilt of a baseline whose density is infinite at an end (a beta with a shape
  below 1) is refused as if it did not exist.
- Distributions 0.25.80, the first with `AffineDistribution` of a negative scale (`-d`).
  Before 0.25.57 it cannot be installed with the other bounds.
- SpecialFunctions 2.1.4, which StatsFuns 1 and 2 need.
- StatsFuns 1.0.0.

The suite passes with all four at once. The `docs` environment
needs Julia 1.11 (`julia = "1.11"` in `docs/Project.toml`). It finds the package through
`[sources]`, which 1.10 does not read. Even with the package developed into it, the Markdown
parser of 1.10 reads `[P] (…)` in the methodology as a link, and the build stops.

## 6. Layout

Single module file with `include`s by topic, as in the author's other packages.

```
src/ScenarioSynthesis.jl
src/distributions/   skewt.jl  quantile_fit.jl  tilted.jl  score_tilt.jl  moments.jl  copula.jl
src/scenarios/       scenario.jl  redundancy.jl      (the backstop is in scenario.jl)
src/evaluation/      design.jl  quadrature.jl  montecarlo.jl  grid.jl  concordance.jl
src/optimize/        objective.jl  weights.jl
src/synthesis.jl     (results and their display are in it)
src/plots.jl         (the plot functions, declared and documented; where a curve is evaluated)
src/data/            tealbook.jl  risks_and_uncertainty.jl
src/bvar/            bvar.jl                        (the vector autoregression behind the inputs of [P2])
ext/ScenarioSynthesisMakieExt.jl
test/                test_*.jl (TestItems, tagged; the published tables are matrices in them)
scripts/             replicate_paper.jl  paper_figures.jl  replicate_risks.jl  risks_figures.jl
docs/method/         methodology.md  implementation.md  bvar.md
docs/                Project.toml  make.jl  src/*.md      (the documentation site; src/bvar.md for the vector autoregression)
.github/workflows/   CI.yml
```

## 7. Data

- **Shipped as Julia constants** (`ScenarioSynthesis.Tealbook`): baselines, scenario names and point
  forecasts (unrounded) for Dec 2007 and Dec 2018, OaR and TVMR percentiles, and the published skew-$t$
  parameters — methodology §10.1–10.3. These are numbers from public documents and have been checked
  against the Federal Reserve originals in `docs/reference/tealbook/`.
- **Dec 2019** (Tealbook A of 26 Nov 2019) is in [M] but not in [P]. Its inputs are verified against
  the Tealbook and ship as an extra example dataset, labelled as having no published results to
  compare against.
- **Test fixtures**: the published result tables of methodology §10.4.

As built (M4, `src/data/tealbook.jl`): three `NamedTuple`s, `Tealbook.dec2007`, `.dec2018` and
`.dec2019`, with the baseline percentiles, the scenarios as `Scenario`s (median = point forecast),
the excluded scenarios, the Outlook-at-Risk and Tealbook-risk percentiles, and the published
skew-$t$ distributions of [P, Table 3] as `SkewT`s with their one-decimal parameters. The published
Dec-2007 baseline scale, 1.1, is the rounding of 1.146; the replication tests use the latter. The
published tables are matrices in the test file rather than a TOML fixture.

For [P2] (M10, `src/data/risks_and_uncertainty.jl`): `RisksAndUncertainty.dec2007` and
`.dec2018`, laid out like the Tealbook datasets, with the scenarios as shifts. What is in them
beyond numbers from public documents comes from [M2] and cannot be recomputed here (methodology
§12.7 and §13): the skew-$t$ parameters of the Blackbook and survey references of December 2007,
the model quantiles used by the conversion from CPI to core PCE inflation, the copula
correlation, and the degrees of freedom at which two of the authors' fits stopped. These are
facts read from a package licensed CC BY-ND 4.0, with attribution in the docstring; no code of
it is adapted. The two Tealbook datasets are kept apart from `ScenarioSynthesis.Tealbook`
because the scenario sets differ between the papers (methodology §14, item 6) and because a
scenario there is a tilt and here a shift.

## 8. Tests and replication targets

TestItems with tags; `StableRNG` wherever random numbers are drawn.

**Analytic unit tests**

| Area | Tests |
|---|---|
| Skew-$t$ | c.d.f. (5.4) vs integral of the density for $\nu\in\{1,1.5,3,3.4,50,\infty\}$, $\vert\alpha\vert\le30$; $\alpha=0$ equals `TDist`; $\nu=\infty,\alpha=1$ gives $\Phi(z)^2$; reflection $F(z;\alpha)=1-F(-z;-\alpha)$; $F(\xi)=\tfrac12-\arctan(\alpha)/\pi$; quantile/c.d.f. round trip (the [M] docstring case: shape 3, df 5, levels 0.25/0.5/0.75); the four cumulant rows of §5.1; `rand` vs c.d.f.; `Float32` parameters at `Float64` points give the `Float64` values bit for bit, also through a tilt, a shift, a copula and a synthesis; at `Float32` points with $\xi=0$, $\omega=1$ the distribution function, its logarithms and the quantiles are the `Float64` values rounded, bit for bit, near the location of skewed skew-$t$s and where $\log(1-F)=-105.4$; `Float64` parameters at `BigFloat` and `Rational{BigInt}` points give the values at the point rounded to `Float64`, also through a tilt, a mixture and a truncation; quantiles where the library's bracket is $-\infty$ (`Float32` from $p=10^{-20}$, `Float64` at the smallest $p$) or $z^2/\nu$ overflows ($\nu<1$) against the Cauchy and Student-$t$ tails |
| Fit | exact recovery of quantiles generated from a known skew-$t$; closed form (5.7): 1.146 for Dec 2007; objective no worse than at the published parameters |
| Tilting | closed form vs Newton; tilted quantiles hit targets; ESS formula (6.7); mean score on a Gaussian baseline equals a location shift; mean score on a $t$ baseline is refused; gamma and Laplace baselines, where the search must stay inside the set on which the integral is finite; targets at or beyond the edge; dependent and constant scores |
| Redundancy | the scenarios [P] excludes are the pairs found, and no others; (6.8); (6.9) for two tilts, linear in the distance; equal posterior-mode weights for redundant components |
| Moments of tilts | a normal tilted on percentiles is a mixture of truncated normals; an unchanged tilt has the baseline's four moments; mean tilts of normal and gamma baselines; which moments exist for Student-$t$ baselines from 1 to 4.5 degrees of freedom; accuracy within $10^{-5}$ of the edge of existence; tilts of tilts against a plain integral; the mixture |
| EMR / ESS | identical densities → 0.5 and 100%; $N(0,1)$ vs $N(a,1)$: ESS $=e^{-a^2}$, KL $=a^2/2$, bounds (3.4), $\pi_{pf}(a=1)=0.398$; $U(0,1)$ vs $U(0,2)$: $1/3$ by quadrature, $0.5$ with self-normalised weights (documents the pitfall) |
| Optimiser | reference built as a known mixture returns the mixing probabilities with $\pi_{pf}=0.5$; brute-force grid for $K\le3$; KKT residuals and multiplier signs; identity $\lambda_0=\sum\alpha_jg_j+K\epsilon$; floor (4.8); exact ties under the modal constraint; duplicate columns |
| Evaluators | Monte Carlo within a few standard errors of quadrature; the sample formulas (8.1)–(8.2) reproduced exactly on the draws; what a sample cannot see (mass outside the support, a divergent $\int p_j^2/p$) |
| Shift | a skew-$t$ moved is a skew-$t$ with the same scale, shape and tails; every percentile moves alike; skewed baselines (the median moves, not the location); other families; shift against tilt to the same median; ESS from a normal baseline $e^{-\delta^2/\sigma^2}$; the residual divergence |
| Copula | normal marginals give the multivariate normal, tails included; zero correlation gives the product; bounded supports; draws have the marginals and the score correlation; arguments |
| Several variables | two normals with common covariance: ESS $e^{-\Delta^2}$ and the EMR of one variable at distance $\Delta$, on the grid to $10^{-8}$ and on draws in two and three variables; a component far out in the tail of the reference; a heavier-tailed marginal gives ESS 0; a reference that is a mixture of the components returns its weights; table, mixture, backstop, redundancy and error messages of the synthesis |
| Contours | levels of a bivariate normal against $(1-p)/2\pi$; ranges; a range too narrow, or that cuts a region, is refused; the default range widened on cells of its own size, and refused beyond ten times its width, on at most 2000 points; heavy tails against draws; a grid too coarse is refused; marginals with jumps against exact integrals, a point on each side of a jump, a range from the end of a support, a spike along it that reaches the edge refused; a narrow density next to a wide one against the exact disc, on more points, or refused |

**Replication of [P]**

| Target | Inputs | Criterion |
|---|---|---|
| Table 3 (skew-$t$ parameters) | percentiles in §10.1–10.2 | fitted quantiles match the inputs; parameters compared loosely (one decimal, and only where identified) |
| Table 4, Dec 2007 and Dec 2018 (medians, NY Fed reference, backstop) | fitted densities | percentiles and ET% within the last published digit; IS% within about one point; $\pi_j^*$ within 0.01; $\hat\alpha$ and $\alpha^*$ within 0.02; structure asserted (which weights are tied at $\alpha_0$, which are zero in $\hat\alpha$) |
| Table 5, Dec 2018 (Tealbook reference) | fitted densities | same, **except IS%**: the published values are Monte Carlo estimates biased upwards (baseline: 77.7 published, 67.8 by quadrature with the fitted densities, about 60–80 by the paper's estimator, mostly 74–80; methodology §10.5); $\hat\alpha=(1,0,\dots,0)$ |
| Table 6, Dec 2007 (P15/P50/P85) | fitted densities, tails from (6.5) | same |
| Figures 1–5 | fitted densities | visual: `scripts/paper_figures.jl`; a test runs it and checks that every figure is written |

**Replication of [P2]** (`test/test_risks.jl`; methodology §13.4–13.5)

| Target | Inputs | Criterion |
|---|---|---|
| Baselines | forecast and 70 percent interval | scale by the closed form (12.1); printed parameter to one decimal |
| December 2007, Blackbook and survey references | reference parameters of [M2], six scenarios as shifts, no backstop | ESS% within 0.1, EMR and $\alpha^*$ within 0.001; which weights are tied at $\alpha_0$; $\hat\alpha$; residual divergence 0.070 and 0.048; with $\epsilon=0.05$ no weight below the floor (4.8) |
| December 2018, growth, two references | fitted references ($\nu=30.8$ for the Tealbook's) | Outlook-at-Risk: ESS% within 0.1, EMR 0.001, $\alpha^*$ 0.0015. Tealbook: ESS% within 0.3 (synthesis 0.5), the published values being estimates on draws |
| December 2018, growth and inflation | converted percentiles, $\rho$ from [M2] | by the grid: ESS% within 0.2, EMR and $\alpha^*$ within 0.001; on $2\times10^4$ draws: weights within 0.01 of the grid; the unconverted CPI percentiles do *not* give the table |

Of the 100 numbers the five panels print, 80 are reproduced to the digit, 12 within one unit and 8
further away: five against the Tealbook reference (four effective sample sizes and one EMR) and
three effective sample sizes of the joint panel. The distance is measured before rounding, by
the rule that also counts the tables of [P] (226, 26 and 12 of 264): `agreement`, the same
function in the two replication scripts, pinned by a test of each. A change that moves these
counts has changed a result.

Already established without any package code (methodology §10.5): from published one-decimal
parameters, quadrature and the closed-form tilt reproduce the Dec-2007 panel of Table 4 — $\hat\alpha$
exactly, $\alpha^*$ within 0.01, IS% about one point low. The ET% of the Dec-2007 scenarios in
Tables 4 and 6 are reproduced to 0.1 by (6.7); not that of the Table 6 backstop (27.3 against
27.7), whose targets [M] takes from a sample.

Tolerances reflect the limits listed in methodology §10.6 (Monte Carlo noise, no seed, default
optimiser tolerances in [M]). A paper-faithful Monte Carlo run with $n=10^6$ lives in `scripts/`
(`replicate_paper.jl`, about two minutes; its results are in methodology §10.5), not in the
default test run, which runs the same script on $5\times10^4$ draws. The replication tests
compare with the rounded published numbers, which lets most weights move by up to 0.009
unnoticed; the package's own weights for the Dec-2007 panel of Table 4, both sets, are pinned to
$10^{-6}$ (`test/test_synthesis.jl`), and the agreement counts of the replication scripts catch
a number that crosses a rounding boundary.

## 9. Design choices and alternatives considered

| Topic | Choice | Alternative and why not |
|---|---|---|
| Skew-$t$ c.d.f. | one-dimensional integral (5.4) | bivariate-$t$ c.d.f. as in [M] (needs a bivariate $t$ c.d.f. routine); integrating the density (cancellation in the upper tail) |
| Default evaluator, 1-D | quadrature | Monte Carlo only, as in [P]: noise of about $5\times10^{-4}$ in EMR at $n=10^6$ and more in the weights, because the objective is flat |
| Internal representation | masses $(\beta, M)$ | ratios $p_j/p$: overflow where the reference underflows |
| Tilting on percentiles | closed form | Newton on a baseline sample as in [M]: two extra sources of noise; kept in the replication script |
| [M]'s sample-based procedure | a script on the public API (`scripts/replicate_paper.jl`) | an option of `synthesize`: a second result type and code path that only replication would use |
| Captured mass under normalisation | a field of its own in the design | reusing `mass`: the ESS formula needs the column sums of $M$ |
| Scenario percentiles in tables | exact quantiles of the tilted density | resampling as in [M]: noisy at low ESS |
| Optimiser | in-house active-set Newton (§4.5, as built) | Optim.jl / JuMP+Ipopt: heavy for a 5–20 variable concave problem with analytic derivatives. Barrier Newton with an active-set polish (the original plan): two stages and a barrier parameter to reach the same exact ties and zeros |
| Keyword for $\epsilon$ | ASCII `epsilon` | `ε`: in the Julia REPL `\epsilon` completes to the lunate `ϵ`, a different character, so a Greek keyword would fail for most users who type it |
| Redundant scenarios | reported, never dropped automatically | [M] drops by a floating-point threshold. Replication scripts list exclusions explicitly |
| Measure of redundancy | EMR between two components, within `atol` of 0.5 | distance between point forecasts as in [M]: undefined for scenarios that are densities or tilts on other scores. Total variation: a first-order scale that is easier to read, but a second measure next to the one the package is about |
| Tilting on general scores | Newton on integrals of the baseline density, refusing tilts that do not exist | Newton on a baseline sample as in [M]: returns a number also when there is no tilt (a mean on Student-$t$ tails) |
| Jumps of the scores | located automatically, `breakpoints` for the rest | required from the user: easy to forget, and the error is silent |
| Forcing a tilt that does not exist | no option | a `force` keyword (the first plan): nothing well defined to return; truncate the baseline instead |
| Result table | `NamedTuple` of columns | Tables.jl dependency: outside the agreed dependency set, and not needed |
| Input data | Julia constants | TOML files under `data/`: file I/O at load time for a few dozen numbers |
| Sample-only inputs (no density) | not supported directly — fit a density first | kernel density extension: possible later, not core |
| Shift or tilt | a keyword of the scenario, `method = :shift`, default `:tilt` | a keyword of `synthesize`: the two can then not be mixed in one set, and a scenario would mean different things in different calls. A second scenario type: more names for the same information |
| Joint distributions | marginals and a Gaussian copula, as in [P2] | the multivariate skew-$t$ of Azzalini and Capitanio: its marginals cannot be set ([P2, appendix A.2]). A t copula: in [M2] as an option never used in a published result |
| Name of the joint distribution | `GaussianCopulaDistribution` | `GaussianCopula`: the name of the copula itself in Copulas.jl, which this is not — it is the distribution of the variables |
| Deterministic evaluator for two variables | product grid on the pieces of the two quadratures of one variable | Monte Carlo only, as in [P2]: 3 s and sampling noise where the grid takes a fraction of a second and none; the docs examples and the replication test need neither a seed nor many draws. Adaptive cubature: a new dependency, and every node would cost two distribution functions |
| Data of [P2] | a module of its own, `RisksAndUncertainty` | more fields in `Tealbook`: the scenario sets and the construction differ between the papers |
| Auxiliary constructions of [P2] | the conversion from CPI to core PCE inflation is a function of the data module; the vector autoregression is in the package since 0.3.0 (the author's decision of 3 December 2026; bvar.md), and the inputs are the authors' numbers | the model's own correlation and references as inputs: its data cannot be shipped, and on them the model matches the authors' shipped code, not their saved results, which the tables need (bvar §12) |
| Monte Carlo standard errors | later, optional | — |

## 10. Milestones

Each is independently testable. Risk: L / M / H.

| # | Milestone | Done when | Risk |
|---|---|---|---|
| M1 | `SkewT`: pdf, c.d.f., quantile, `rand`, moments | skew-$t$ unit tests pass — **done** | M |
| M2 | Evaluation design, quadrature evaluator, EMR/ESS | analytic EMR/ESS tests pass — **done** | L |
| M3 | Weight optimiser on synthetic mass matrices | optimiser tests pass, including $\epsilon=0$ and ties — **done** | M–H |
| M4 | Entropic tilting (closed form), backstop, scenario API, results and table; [P] Table 4 (Dec 2007) and Table 6 from published parameters | replication within tolerance — **done** | L (already prototyped) |
| M5 | Quantile fit; [P] Table 3, then Tables 4–6 from raw percentiles, including the skewed Dec-2018 baseline | fitted quantiles match; tables within tolerance — **done** | H (weak identification) |
| M6 | Monte Carlo evaluator; [M]-style sample mode; agreement with quadrature | evaluator tests pass; $n=10^6$ script reproduces the tables — **done** | L |
| M7 | Newton tilting for general scores; redundancy diagnostic | tilting tests pass — **done** | M |
| M8 | Makie extension, figures of [P], Documenter site, CI, README examples | docs build; CI green on 1.10 and current — **done** (suite passes locally on 1.10 and 1.13, the site on 1.13: its environment needs 1.11, §5) | L |
| M9 | Multivariate tilting on per-dimension percentiles | tests on synthetic joint densities — **on hold** | M (no published target) |
| M10 | [P2]: scenarios by location shift, residual divergence, inputs of [P2] | the table of December 2007 and that of December 2018 for growth, two references each, within tolerance — **done** | L (prototyped with the existing package) |
| M11 | [P2]: Gaussian-copula joint distributions, Monte Carlo evaluator and synthesis in any number of variables | copula tests pass; the bivariate table to sampling error — **done** | M |
| M12 | Deterministic evaluator for two variables (not in [P2]) | closed forms to $10^{-8}$; the bivariate table within tolerance without draws — **done** | M (tails of $\int p_j^2/p$) |
| M13 | Contour plots; `plot_synthesis` and `plot_scenarios` for two variables; documentation page for [P2] | figures render; docs build — **done** | L |
| M14 | Replication scripts for [P2]: its tables exact and on draws, its Figures 3–9 | the script on $10^6$ draws accounts for the published tables; every figure is written — **done** | L |
| M15 | The vector autoregression of [P2] ([`bvar.md`](bvar.md)): model, priors, marginal likelihood, mode of the hyperparameters | the marginal likelihood against an independent identity; zero gradient at the mode — **done** | M (conditioning) |
| M16 | Its sampler, draws of the coefficients, predictive simulation | the chain against the posterior on a grid; moments of the draws — **done** | L |
| M17 | The objects of [P2] for December 2018 from the authors' data: copula correlation, quantiles for the conversion of CPI | within sampling error of [M2]'s saved results — **run locally** (the data are not in the repository): spreads and correlations agree; GDP, unemployment and CPI are centred 0.02–0.04 from the authors' saved results; the authors' script run on the same data gives the package's numbers, and where the saved ones come from is not established (bvar §12.1, §12.3) | L |
| M18 | Conditional forecasts with a linear restriction; the conversion of the references of December 2007 | the gain and the conditional moments against the Gaussian formulas — **done**; the skew-$t$ parameters of the two references within sampling error — **run locally**: the authors' shape, 0.12 and 0.06 lower than their saved references; their functions, called along the same steps, give the package's (bvar §12.2, §12.3) | M |

## 11. Open questions

Open:

1. **Tilting a joint density (M9)**: multivariate use is answered by [P2] for joint densities
   built from marginals and a copula, with scenarios as shifts (M11–M12). What remains of M9 is
   tilting a *joint* density on percentiles of its variables, which neither paper applies. On
   hold by the author's decision of 3 December 2026: not to be implemented for the moment.
2. **The exponents $\gamma_k$** of [P2, appendix A.2], which weight the variables differently:
   not density ratios, so not a synthesis in the sense of §2. Leave out, or add as a separate
   diagnostic?
3. **Three variables or more deterministically**: the grid grows with the power of the dimension;
   Monte Carlo is the method there. Sparse grids are possible and not planned.

Resolved:

- **Documentation site**: built and deployed by CI to the `gh-pages` branch, and live, with
  `/stable/`, `/dev/` and a folder for each release.
- **Outlook-at-Risk percentiles**: the values of [M] were compared on 2 December 2026 with the
  file behind the New York Fed's interactive page and are the published ones rounded to two
  decimals (methodology §10.2).
- **A script and figures for [P2]**: done (M14), `scripts/replicate_risks.jl` and
  `scripts/risks_figures.jl`.
- **One rule for how close a replication is**: the distance before rounding, for both papers
  (the author's decision of 3 December 2026; section 8 above).
