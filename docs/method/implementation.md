# Implementation

How `ScenarioSynthesis.jl` is built: its components, the numerical methods behind them and their
limits, its dependencies, its tests and its milestones. The method itself is specified in
[`methodology.md`](methodology.md); section and equation numbers below (§, (x.y)) refer to it.
[P] and [M] are the paper *Scenario Synthesis and Macroeconomic Risk* and the authors' MATLAB
replication files; [P2] and [M2] the paper *Risks and Uncertainty in Monetary Policy* and its
replication package (methodology §1). The vector autoregression behind the inputs of [P2] has a
document of its own, [`bvar.md`](bvar.md).

**Status.** Every milestone of [§10](#10-milestones) is done except M9, tilting a joint density,
which is on hold. The method of [P] runs end to end in one variable and reproduces its Tables
3–6 and Figures 1–5; the method of [P2] runs in one and two variables and reproduces its three
result tables. What each release contains is in [`CHANGELOG.md`](../../CHANGELOG.md).

## Contents

1. [Scope](#1-scope)
2. [Components](#2-components)
3. [Public API](#3-public-api)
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

A general-purpose library for the method, not a port of the MATLAB scripts.

For [P]:

- any reference, baseline and scenario densities supplied by the user;
- scenario densities from partial information by entropic tilting of the baseline (medians, sets
  of percentiles, general scores), and fully specified densities used as they are;
- the backstop scenario;
- concordance (EMR, ESS), optimal weights (maximum likelihood and posterior mode, with or without
  the modal-baseline constraint), incompleteness diagnostics;
- the replication of its case study.

For [P2] (methodology §12–§14):

- scenario densities as the baseline moved to a point forecast, selectable scenario by scenario;
- joint distributions of several variables from any marginals and a Gaussian copula;
- the synthesis of several variables: on draws from the reference in any dimension, as in [P2],
  and deterministically for two;
- the residual divergence;
- the replication of its case study.

Before the synthesis [P2] prepares inputs with a large Bayesian vector autoregression: the
copula correlation and the conversions of methodology §12.7. The model is in the package
([`bvar.md`](bvar.md)); its data are not, so the inputs are shipped as the authors' numbers. On
the authors' data the model matches the authors' shipped code, which does not reproduce their
saved results (bvar §12): the package's own correlation and conversions would cost the tables
their digits.

Out of scope: the reading of the Blackbook chart; tilting a joint density on percentiles of its
variables (methodology §9), which has no published target.

## 2. Components

| # | Component | Purpose | Spec |
|---|---|---|---|
| C1 | Skew-$t$ distribution | density, c.d.f., quantile, sampling, moments; $\nu=\infty$ skew-normal | §5.1 |
| C2 | Quantile-matching fit | skew-$t$ from a few published percentiles, with fixable parameters | §5.2 |
| C3 | Entropic tilting | closed form for percentile regions; Newton for general scores | §6.2–6.3 |
| C4 | Backstop and redundancy | backstop from scenario percentiles; redundancy diagnostic | §6.4, §7 |
| C5 | Evaluation design | nodes, base probabilities, component masses, by quadrature or Monte Carlo | §8 |
| C6 | Concordance | EMR, ESS, captured mass | §3 |
| C7 | Weight optimiser | objective (4.2)–(4.3), any $\epsilon\ge 0$, optional modal constraint | §4 |
| C8 | Front end and results | `Scenario`, one-call `synthesize`, result object, paper-style table | §8, §10.4 |
| C9 | Data | Tealbook inputs and published parameters | §10.1–10.3 |
| C10 | Plots | density and c.d.f. comparisons as in [P, Fig. 1–4] (Makie extension) | — |
| C11 | Replication | scripts and tests for [P] Tables 3–6 | §10.4 |
| C12 | Multivariate tilting | not built (M9) | §9 |
| C13 | Location shift | a scenario as the baseline moved to its point forecast; residual divergence | §12.2–12.3 |
| C14 | Joint distributions | marginals and a Gaussian copula | §12.4 |
| C15 | Evaluation of several variables | Monte Carlo in any dimension; a grid for two | §12.5–12.6 |
| C16 | Data and replication of [P2] | inputs, the CPI-to-core-PCE conversion, the three result tables | §12.7, §13 |
| C17 | Plots of two variables | regions of highest density; the synthesis and the scenarios | — |

## 3. Public API

```julia
# C1–C2  distributions
SkewT(ξ, ω, α, ν)                                   # <: ContinuousUnivariateDistribution
fit_skewt(probs => quantiles; fixed = (;), lower = (;), upper = (;), tolerance = 0.005)
                                                    # -> SkewTFit: distribution, fitted, residuals, rmse, fixed,
                                                    #    at_bound, profile, dof_interval, converged
                                                    # parameter names: location, scale, shape, dof

# C3–C4  scenarios
Scenario(name, dist)                                # fully specified density
Scenario(name; median = m)                          # point forecast as median  -> tilt of the baseline
Scenario(name; median = m, band = (0.15, 0.85))     # median with the baseline's band around it, (6.5)
Scenario(name; percentiles = probs => values)       # several percentiles       -> tilt of the baseline
Scenario(name; mean = m)                            # point forecast as mean    -> tilt by Newton
Scenario(name; score, target, breakpoints = [])     # expected values of functions of the outcome
Scenario(name; median = m, method = :shift)         # the baseline moved, not tilted
scenario_density(baseline, scenario)                # the density of a scenario given the baseline
tilt(baseline, probs => values)                     # -> PercentileTilt: pdf, cdf, quantile, rand
tilt(baseline, score => target; breakpoints = [])   # -> ScoreTilt; also scores => targets
tilting_ess(tilted)                                 # (6.7)
location_shift(baseline, median)                    # a SkewT stays a SkewT
backstop(baseline, scenarios; probs = (0.15, 0.5, 0.85))
redundant(baseline, scenarios; atol = 1e-6, method = Quadrature())  # pairs (first, second, emr)
redundant(result; atol);  redundant(design; atol)

# C5–C6  evaluation, concordance
Quadrature(; rtol = 1e-10, order = 12, breakpoints = [])
MonteCarlo(n; rng = default_rng(), normalize = true)       # draws from the reference: the papers' method
design = discretize(reference, components, method)  # nodes, base probabilities β, mass matrix M, cross moments C
EvaluationDesign(nodes, β, M; captured)             # a design from masses computed elsewhere
emr(design, α);  ess(design, α)                     # a mixture with weights α
emr(design, j);  ess(design, j)                     # component j alone;  emr(design), ess(design): all of them
emr(p, f);       ess(p, f)                          # two densities
captured_mass(design)

# C7  weights
synthesis_weights(design; epsilon = default_epsilon(design), modal_baseline = true, baseline = 1)
                                                    # -> SynthesisWeights: weights, emr, ess, tied, zero,
                                                    #    multiplier, residual, iterations, converged, unique
default_epsilon(K)                                  # 0.005 / K

# C8  front end
result = synthesize(reference, baseline, scenarios;
                    backstop = true, method = Quadrature(), epsilon = default_epsilon(K),
                    modal_baseline = true, probs = (0.15, 0.5, 0.85), baseline_name = "Baseline",
                    variables = ["growth", "inflation"])
result = synthesize(reference, scenarios;           # no baseline: the scenarios are densities and none
                    method, epsilon, probs, variables)  # is set apart; no constraint (4.3), no backstop
summary_table(result)                               # NamedTuple of columns, layout of [P, Table 4]
mixture(result; weights = :mode)                    # the synthesis as a MixtureModel
residual_divergence(result; weights = :mode)        # 0.5 - EMR of the synthesis, (12.3)

# C14–C15  joint distributions
GaussianCopulaDistribution(marginals, correlation)  # a matrix, or one number for two variables
location_shift(joint, medians)                      # every marginal moved, the copula unchanged
Scenario(name; median = [m1, m2], method = :shift)  # a point forecast for each variable
backstop(joint_baseline, scenarios)                 # variable by variable, with the copula of the baseline

# C9, C16  data
ScenarioSynthesis.Tealbook.dec2007, .dec2018, .dec2019
ScenarioSynthesis.RisksAndUncertainty.dec2007, .dec2018
ScenarioSynthesis.RisksAndUncertainty.core_pce_percentiles(cpi, var_cpi, var_core; shift = 0)

# C10, C17  plots, with a Makie backend loaded
plot_synthesis(result; limits = nothing, npoints = 400)          # -> Figure
plot_scenarios(result; ncols = 2)                                # or (baseline, scenarios)
plot_densities(items...; limits, axis = (;), figure = (;))       # items: d or "label" => d
plot_cdfs(items...)
plot_densities!(ax, items...; kwargs...);  plot_cdfs!(ax, items...; kwargs...)
plot_contours(items...; probs = (0.5, 0.9), limits = nothing, npoints = 200)
plot_contours!(ax, items...; kwargs...)
```

The functions of the vector autoregression, `fit_bvar`, `bvar_draws` and `bvar_forecast`, are in
[`bvar.md`](bvar.md).

`SynthesisResult` carries the component names and densities, the reference, the design, the two
`SynthesisWeights` `mode` ($\alpha^*$) and `mle` ($\hat\alpha$), each with the EMR and ESS of its
synthesis, and the tilting ESS of each component. `mixture(result)` returns the synthesis as a
mixture, so its quantiles come from the mixture c.d.f., not from resampling. `summary_table`
returns a `NamedTuple` of columns, usable as a table by DataFrames or PrettyTables without a
dependency on Tables.jl.

A synthesis without a baseline (methodology §4.1, an own note) is the same type with
`has_baseline == false`. Its components are the scenarios, its tilting ESS is empty (the column
of the table holds `missing`), and it has no backstop. The weights are those of
`modal_baseline = false`; the `baseline` index that `SynthesisWeights` carries is 1 and stands
for nothing, so whatever presents a result — the display, `plot_synthesis`, `plot_scenarios` —
asks `has_baseline` before it reads that index.

`discretize` is separate from the optimiser so that paths in $\epsilon$, maximum likelihood
against posterior mode, and the constraint on or off cost nothing once the masses exist.

## 4. Numerical methods

Each subsection gives what the code does, why where the reason is not obvious, and what it does
not do. Times are on Apple silicon, one thread.

### 4.1 Skew-t (C1)

`src/distributions/skewt.jl`.

- **Density** in logs: `log 2 − log ω + log t_ν(z) + log T_{ν+1}(·)`. $\log t_\nu$ is
  $-\log B(\nu/2,1/2)-\tfrac12\log\nu-\tfrac{\nu+1}2\log(1+z^2/\nu)$ and the constant of the
  moments $b_\nu=\sqrt\nu\,B(\frac{\nu-1}2,\frac12)/\pi$: written as differences of log-gamma
  values they lose a digit for every factor of ten in $\nu$ beyond about $10^5$. Where
  StatsFuns' `tdistlogcdf` is below $-600$, near its underflow, the Student-$t$ c.d.f. inside
  the density is the skew-$t$'s own with $\alpha=0$.
- **C.d.f.** by the one-dimensional integral (5.4): finite range, positive bounded integrand,
  any real $\nu>0$, no cancellation in either tail, and the skew-normal limit shares the code.
  It is evaluated after the substitutions $\varphi=\pi/2-\theta$ and $u=\cot\varphi$:
  $P(Z\le z)=(1+z^2/\nu)^{-\nu/2}\,\pi^{-1}\int_\alpha^\infty(1+cu^2)^{-\nu/2}(1+u^2)^{-1}du$,
  $c=z^2/(\nu+z^2)$. The integrand is divided by its value at its peak, $u^*=\max(\alpha,0)$,
  which joins the leading factor in logs, and integrated in units of the scale on which it falls
  there. `logcdf` and `logccdf` are then accurate as far into the tails as the logarithm can be
  represented; in $\varphi$ the peak underflowed on the light side and fell between nodes on the
  heavy side. The upper tail uses the reflection.
- **Near the location**, within $10^{-5}/(1+|\alpha|)$, the c.d.f. is
  $P(Z\le0)=\bar\varphi/\pi$ less the integral of the density from $z$ to 0: the integral above
  misses the change of its integrand there.
- **Quantile**: Newton on $\log F(x)-\log p$ (better conditioned in the tails than $F$), with
  bisection as safeguard, on the smaller tail, inside the bracket of the two half-$t$ limits
  $[T_\nu^{-1}(u/2),\,T_\nu^{-1}((1+u)/2)]$. A bracket that does not contain the root is
  widened. The library's $T_\nu^{-1}$ can be $-\infty$ where the root is finite (in `Float64`
  at the smallest $p$, in `Float32` from about $p=10^{-20}$ for $\nu=1$); the bracket is then
  widened from its finite end, doubling the step, with the ends stopped at the largest finite
  number. Quantiles so extreme that $z^2$, or $z^2/\nu$ for $\nu<1$, overflows are computed.
- **Sampling** by the stochastic representation (5.2). **Moments** from (5.5), `NaN` where
  $\nu$ is too small.
- **Element types.** Each function is computed in the type of the parameters widened to that of
  its argument when the wider type is `Float32` or `Float64`, and otherwise in the type of the
  parameters, with $z$ or the probability rounded to it (StatsFuns has its Student-$t$ functions
  for those two types only). The package evaluates at `Float64` points, so a `SkewT{Float32}`
  gives there exactly the values of the same parameters as `Float64`, and so do its tilts,
  shifts, copulas and syntheses. At `Float32` points the distribution function and the quantiles
  are computed in `Float64` and rounded once, and the density in `Float32` (accurate to
  $5\times10^{-5}$ for $|\alpha|\le10$).
- **`BigFloat` parameters** get the distribution function, the density, the moments and draws,
  and with $\nu=\infty$ every function. For a finite $\nu$ the quantile needs `tdistinvcdf`,
  which StatsFuns 2 does not have for `BigFloat`. `tilt` does not accept a `BigFloat` skew-$t$.
- **Accuracy**, as tested: the c.d.f. to $10^{-14}$ against three closed forms (Student-$t$,
  $\Phi(z)^2$ for the skew-normal with $\alpha=1$, the skew-Cauchy) and against quadrature of
  the density in both tails; quantile round trips to $10^{-11}$ relative to the smaller tail
  probability down to $p=10^{-12}$; moments against the four cumulant rows quoted in [M].
- **Library caveat.** The Student-$t$ c.d.f. of StatsFuns loses relative accuracy in the far
  tail, about $\epsilon_{\text{mach}}\,s^2/\nu$ at argument $s$. It is used only inside the
  density, where $|s|\le|\alpha|\sqrt{\nu+1}$. Do not use it as a reference in tail tests.
- **Cost**: density 0.5 µs, c.d.f. 2–6 µs (200–600 integrand evaluations at relative tolerance
  $10^{-13}$), quantile 14–56 µs. Its two integrals are functions of their own: a closure over a
  variable assigned in two branches is boxed and allocated at every evaluation.

### 4.2 Quantile-matching fit (C2)

`src/distributions/quantile_fit.jl`.

- **Inner step.** $Q_{ST}(\tau;\theta)=\xi+\omega\,Q_0(\tau;\alpha,\nu)$ is linear in
  $(\xi,\omega)$: for given $(\alpha,\nu)$ they are a least-squares solution within their
  bounds.
- **Outer step.** Levenberg–Marquardt on the residuals as a function of $(\alpha,1/\nu)$, with
  the Jacobian by central differences; $1/\nu$ because the quantiles are smooth in it down to
  the skew-normal at zero. Two rules matter on percentiles that a skew-$t$ fits badly:
  - a variable on a bound whose gradient points out of the box is held there, and the step is
    solved for the other. Solved for both and cut back to the bound, the step could point
    uphill and the search stopped short of the optimum with `converged = true`;
  - the length of an accepted step is corrected by the parabola through the sum of squares, its
    slope and its value at the end of the step. Gauss–Newton leaves out the second derivatives
    of the residuals, and where these are large its step in $\alpha$ is twice too long.
- **Starts.** A profile over $\nu$ on a grid (1, 1.5, 2, 3, 4, 6, 8, 12, 20, 30, 50, within the
  bounds), each point solved for $\alpha$ from both signs; then the joint search from the best
  point. With $\nu$ fixed, the search over $\alpha$ from both signs.
- **Parameters by name**, in ASCII: `location`, `scale`, `shape`, `dof`, for `fixed`, `lower`,
  `upper`. Default bounds as in [M] for `shape`, $[-30,30]$, and `dof`, $[1,50]$; location and
  scale are unrestricted.
- **Units.** The search runs on the targets measured from the middle one in units of their
  spread, the last minus the first, and its result is taken back to the units given; a
  parameter held fixed is returned as given. The fit therefore moves and stretches with the
  targets, and every tolerance is relative to their spread. Taken in the units given, the
  tolerances were absolute: a shape of 3 came out 0, with a residual of 0.118 spreads, once the
  targets were $3\times10^{9}$ spreads from the origin or their spread was below $10^{-10}$; at a
  spread of $10^{-9}$ the search stopped early on the floor of its sum of squares. A single
  percentile has no spread. At most one parameter is then free, and the unit is the fixed
  scale or, with the scale free, the distance of the percentile from the fixed location; with a
  unit of 1, a shape of 3 came out 0 at a scale of $10^{-11}$ (2.99996 at $10^{-8}$), and a
  scale of $10^{-11}$ was reported on its bound.
- **Residuals** are those of the distribution returned, whose location and scale are rounded
  on the way back, formed as $(q-\xi)-\omega z$: scaled back from the search, they reported an
  rmse of $1.7\times10^{-7}$ for the $8.5\times10^{-7}$ of the distribution, with targets near
  $10^{10}$. `fitted` are its quantiles. The rmse is their norm over $\sqrt{m}$, scaled so that it
  neither underflows nor overflows. Squared one by one, residuals of $10^{-201}$ gave 0 and
  residuals of $10^{199}$ gave `Inf`, which also made `dof_interval` the whole grid.
- **Symmetry.** Near $\alpha=0$ the shape acts like a shift of location, so symmetric
  percentiles are fitted by any $|\alpha|\lesssim10^{-5}$. When $\alpha=0$ fits as well (to
  $10^{-10}$ of the spread, or to the rounding of the targets) it is returned: the Dec-2007
  baseline is exactly $\mathrm{ST}(1.3,\,1.1458,\,0,\,50)$, the closed form (5.7). In the same way
  the bound $\pm30$ is returned when the search stops next to it and the bound fits as well.
- **Diagnostics.** `at_bound`; the profile (`dof`, `shape`, `rmse`); `dof_interval`, the range
  of profile values of $\nu$ whose residual is within `tolerance`, or within `tolerance` of the
  best fit's when the best fit itself misses it. `converged` is that of the search whose result
  is returned; the points of the profile are only starts.
- **Identification in the case study.** The three Outlook-at-Risk references (two-decimal
  percentiles) are well identified: the residual is 0.001 at $\hat\nu\approx3.0$–$3.4$ against
  0.014–0.019 one grid step away. The Tealbook reference (one-decimal percentiles) is not: it
  ends at the bound $\nu=50$ and any $\nu\ge8$ fits within 0.05. Tests never assert published
  parameters to several decimals; they assert that the residual is no worse than at the
  published parameters.
- **Table 3.** All five published rows are reproduced to their one decimal, and the fit
  reproduces the percentiles better than the printed parameters do.
- **Limit.** The search over $\alpha$ from $\pm1$ can end in a local minimum (one of 400 on
  noisy percentiles, with a residual 0.6% above the best).
- **Cost**: 0.05–0.06 s for a reference, 3 ms for a baseline.

### 4.3 Entropic tilting (C3)

**Percentile regions** (`src/distributions/tilted.jl`).

- `PercentileTilt` holds the baseline, the targets and the scale factor of each interval, (6.6).
  Density, c.d.f., survival function and quantiles are the baseline's, piecewise, each computed
  from whichever tail of the baseline loses less to cancellation, so a target deep in a tail is
  as exact as any other. A quantile inverts the baseline's lower tail, counted from the target
  below the point (from the start of the line in the first interval), or in the upper half of
  the baseline its upper tail, counted from the target above (from the end of the line in the
  last interval). Counted from the lower target throughout, it was `Inf` just below an upper
  target 12 standard deviations out; counted from the end of the line in the last interval, it
  was `-Inf` just above a lower target 12 standard deviations out. `cquantile` does the same
  from the upper tail, with the differences $u-(1-p)$ formed without rounding $1-p$; computed as
  the quantile at $1-u$, it lost the last digits of $u$ next to a target. `tilting_ess` is
  (6.7). The scale factors need neither iteration nor a baseline sample.
- The baseline can be any continuous univariate distribution with a c.d.f. and quantiles,
  including a mixture or another tilt. For a mixture the upper tail is the weighted sum of
  the components' upper tails. Bisection between their upper quantiles inverts that sum.
  Subtracting the mixture c.d.f. from one gave a tilt of total mass 0.967 when moving the
  median of an equal mixture of two unit normals centred at 0 and 1 to 9, and ruled out
  moving it to 12. The tails of a truncated distribution are the masses of the untruncated one
  between the point and the bounds, from the side that loses less, and those of a Student-$t$
  are the skew-$t$'s: Distributions has the first as a difference of two c.d.f.s near 1 (a mass of
  0.967 again, for a normal truncated at 0 and moved to 8), and StatsFuns loses the second far
  out (0 for the upper tail of TDist(1) at $10^8$). A target interval to which the baseline gives
  no probability is an error.
- Sampling: the interval is drawn with its target probability, then a point from the baseline
  restricted to it, by rejection when the baseline gives the interval at least 5% and otherwise
  by inverting the c.d.f.
- The density jumps at the targets; the quadrature mesh takes them as cut points.

**General scores** (`src/distributions/score_tilt.jl`).

- `ScoreTilt` holds the baseline, the scores, the targets, the tilting vector and the log
  normaliser. `tilt(baseline, left => right)` chooses between it and `PercentileTilt` by what is
  on the left of the pair: functions or numbers. Scores are stored untyped, so that nothing is
  compiled anew for each new function.
- **Search.** The tilting vector minimises $K$ of (6.4a) by Newton's method on integrals
  computed by `quadgk` over the support cut at knots: quantiles of the baseline, the user's
  `breakpoints` and the jumps of the scores. One integration returns $K$, its gradient and its
  Hessian. The Hessian is factorised in units of the scores' standard deviations, so linear
  dependence is a test on correlations. The search starts at $\tau=0$, and so needs scores with
  a finite variance under the baseline.
- **Starting again from inside.** Zero can lie on the border of the vectors with a finite
  integral (§6.3): for a mean and a variance on tails heavier than a normal's, every
  $\tau_2<0$ has one and no $\tau_2>0$ has. When no length of a step stays inside, the search
  starts again (`_inside_start`): the scores that can be tilted one way only get a coefficient
  that way, the others what the quadratic model at zero gives for them then, and of eight sizes
  the one with the lowest $K$ is taken. The sizes are in units of what the other scores leave
  unexplained, so that they do not depend on the origin: far from 0 nearly all of $y^2$ is a
  multiple of $y$. From there a step is the minimum of the quadratic model
  subject to each one-way coefficient keeping its sign and a tenth of its size
  (`_inside_step`, an active-set step). Shortening the whole step instead stops the search next
  to the border, where the other scores then hardly move. A coefficient that falls below
  $10^{-14}$ in units of its score's standard deviation ends the search: there is no tilt, or it
  is on the border. A score that goes one way alone but both ways once another holds the tails
  down ($y$ on a log-normal baseline, with $y^2$) is not bounded. Before, a mean and a variance
  were refused as impossible whenever the first step left the set: 62 of 104 targets on the
  December 2007 baseline. Checked on twelve baselines against an integration of its own: every tilt
  found has its two moments to $10^{-12}$, and on the exponential-tailed ones every refusal is of
  a variance above the largest that exists. On 500 random skew-$t$ baselines, up to 1,000
  standard deviations from 0, with means within four of theirs and variances from a thousandth
  to four times theirs, none is refused.
- **Integrals.** Between the knots they are taken in the outcome; beyond the outermost knot
  towards an infinite end in $u$, with the outcome written as knot $\pm w(e^u-1)$, $w$ the last
  gap between knots, out to $10^{140}$, and the rest from the rate of decay there. A tail that
  falls like a small power of the outcome falls exponentially in $u$; QuadGK's own map of an
  infinite interval is not scaled and misses such tails. Terms are formed in logarithms. A tail
  that does not fall where it is cut has an infinite integral: that, and the tail test below,
  are the only "infinite"; a missed tolerance is "could not compute", and the two refusals say
  different things. A piece of the tilted density is held to no less than the rounding of
  $\tau's(y)$, whose terms cancel in a narrow tilt far from 0: held to $10^{-10}$ where they are
  near $10^7$, a tilt took minutes.
- **Covariance.** Computed about the target in the same pass, it cancels when a score's mean
  under the tilt is many standard deviations from the target. When the variance is below a
  thousandth of the second moment about the target it is computed again about the mean.
- **Step.** A step changes $\tau's(y)$ by no more than a reach, measured over the knots, the
  middle of each gap between them and one span beyond the outermost ones, and is halved until
  $K$ falls by a tenth of what its quadratic model predicts. The reach starts at 100 and grows
  fourfold each time a step cut to it is taken whole: a tilt far narrower than its baseline
  needs long steps, and an uncut step can overshoot into a region the search cannot leave. Once
  within the tolerance, one more Newton step is taken and kept if it lowers the residual.
- **Edge.** A score that varies under the tilt by less than a millionth of its standard
  deviation under the baseline means a target at or beyond its largest or smallest value, or
  too close to it to compute (§6.3). The search refuses when it meets that at a solution, or
  twice running with the score varying less each time.
- **Existence** (§6.3). A step is accepted only where the integral is finite, decided by the
  tail of the log integrand at distances $10^{50}$ and $10^{100}$ baseline spreads, not by
  whether a quadrature returns a number. Refusals carry the reason: tails too heavy for the
  score, no finite variance under the baseline, a target at or beyond the edge of the score's
  range, a target more than 500 nats from the baseline. There is no option to force a tilt that
  does not exist; truncating the baseline is the way to ask for one that does. A bounded score
  always has a tilt, but quadrature does not always reach it: next to an end where the baseline
  density is infinite (Beta(0.3, 0.3), Beta(2, 0.5)) some tilts are refused as "could not
  compute".
- **Jumps are found, not asked for.** An adaptive rule does not see a jump between its nodes.
  Each gap between two knots is looked at in 64 steps; a stretch across which a score changes is
  halved down to two neighbouring numbers, and a change that has not shrunk is a jump. The
  search is repeated over the gaps next to the jumps just found, so that a staircase is found
  step by step, up to eight passes and a thousand knots; a search that still finds jumps there
  is an error that asks for `breakpoints`. Once the tilt is solved, the gaps that its own
  quantiles add beyond the baseline's knots are searched too, and the tilt is solved again if a
  jump is found there. Towards an infinite end no jump is looked for beyond the outermost knot.
- **A step between neighbouring numbers is not always a jump.** It is rounding when it is at
  most eight units in the last place, in the precision the score returns (tanh, a logistic and
  $\Phi$ level off in single units). It is the slope of the score when it is at most sixteen
  times the change over the eight numbers on either side (a smooth score of a quantised
  argument, such as $\log y$ next to 1, steps at every number). A score computed in `Float32`
  and returned as `Float64` is a staircase, and is refused at the limit of the passes.
- **A check for what the search misses.** Each finite piece between knots is integrated whole
  and in eighths, and the two must agree to $10^{-8}$; the total must be 1 to $10^{-6}$. A
  disagreement refuses the tilt with an error that asks for `breakpoints`. The check is left out
  for a piece narrower than 512 units in the last place and for one that ends where the baseline
  density is infinite.
- **Not seen**: three jumps in one step that go up, down and up again (the distribution
  function is then wrong near them, by $2\times10^{-3}$ for jumps 0.002 apart on a normal
  baseline); an interval narrower than a step that starts at a knot; kinks. `breakpoints` is
  for these.
- **Distribution function and quantiles.** The mass of each piece between knots is tabulated
  from both ends, and a probability is counted from the end nearer to it. The knots include
  quantiles of the tilt itself at the levels where the baseline's do not resolve it. Beyond the
  outermost knot towards an infinite end the tail is $\log p(y)+\log\int p/p(y)$, whatever its
  size, and far quantiles are searched on the logarithm of the tail probability over the
  logarithm of a distance, where a power tail is a straight line. Towards a finite end where
  the baseline density is infinite, probabilities are integrated in the logarithm of the
  distance to the end. Sampling inverts the distribution function.
- **Effective sample size** relative to the baseline, $1/\int p_j^2/p_0$. It is exactly 0 when
  the tail test refuses $2\tau$ in an infinite tail or at a finite end of the support, or when
  the integrand does not fall where its tail is cut, or when it is below the smallest number:
  such a tilt is still a proper density. The integral is taken in the logarithm of the distance
  beyond the outer knots and towards a finite end, relative to the largest value met. An
  integrand that reaches $e^{800}$ settles that the ESS is 0: for a normal tilted to nearly
  twice its variance its peak is $10^4$ standard deviations out, and a second pass relative to it
  saw nothing. A result short of its tolerance comes with a warning; an integral of zero, NaN or
  below 1 is an error.
- **Accuracy.** Against exact answers in the far tails (tilts on tanh of Student-$t$ baselines,
  mean tilts of exponentials and gammas), $F$ and the quantiles agree to $10^{-9}$ down to
  $10^{-300}$. Indicators agree with (6.6)–(6.7) to $10^{-9}$. Not handled: outcomes beyond
  those at which the baseline's density is a number ($1.3\times10^{154}$ scales for a
  Student-$t$). Next to a finite end at which the density falls to 0 or is infinite,
  probabilities within about $10^{-13}$ of the end lose relative accuracy.
- **Inference.** A tilt is built through a function held in a `Ref{Any}`, which inference does
  not follow: built inside the integrand of another quadrature, its own quadratures were
  inferred again with widened types, and the first call took minutes.
- **Cost**: 1.2–2.2 ms for a tilt on the Dec-2007 baseline, 0.3–0.8 ms for a mean on a normal
  baseline, 1.8–4.5 ms on a skew-$t$ baseline with few degrees of freedom (most of it the far
  quantiles of the tilt added as knots), 7–9 ms on a Cauchy baseline.

**Moments of tilts** (`src/distributions/moments.jl`). `mean`, `var`, `std`, `skewness` and
`kurtosis` of a `PercentileTilt` or a `ScoreTilt`, by quadrature of the density between its
jumps and quantiles.

- A tilt on percentiles is its baseline times a constant in each outer interval, and has the
  baseline's tail index. For a Student-$t$ or a skew-$t$ baseline the index is the degrees of
  freedom, and the moments of lower order exist; an affine map of one (`2 * TDist(ν)`,
  Distributions' `LocationScale`) keeps the index, which, looked for numerically, gave the
  variance of $2t_{2.0000005}$ as `Inf`. Otherwise existence is decided by the tail of
  the density times the power, with a margin that takes an index within $10^{-6}$ of the order
  for the order itself: so decided, the variance of a tilt that left a Student-$t$ with
  2.0000005 degrees of freedom unchanged was `Inf`. A moment that does not exist is `NaN`, or
  `Inf` for a variance with a finite mean and for a kurtosis with a finite variance, as for the
  Student-$t$ of Distributions.jl, whatever the baseline.
- Tails are integrated in the logarithm of the outcome, and density times power is formed in
  logarithms. The integral stops at $10^{140}$ and the rest is added from the rate of decay
  there: densities cannot be computed beyond about $10^{154}$, and close to the edge of
  existence much of a moment lies beyond (70% of the variance at 2.001 degrees of freedom). The
  rate follows from the tail index where it is known; read off the integrand, it loses digits
  near the edge (the variance at $2+10^{-10}$ degrees of freedom was $10^{-4}$ off). The bound
  of $10^{140}$ is on the outcome, but a Student-$t$ or a skew-$t$ computes its density in units
  of its scale: for a tilt of one the tail is taken out to $e^{30}$ widths of the cuts, or as
  far as numbers go, whichever is nearer (a scale of $10^{135}$ had its tail skipped, and a mean
  $2.6\times10^{-4}$ short; on one of $10^{300}$ the reach of $e^{30}$ widths overflowed). For
  other tilts a tail that lies beyond $10^{140}$ is refused.
- Moments are computed in units of the interquartile range, rounded to a power of two, and the
  standardised ones as ratios of two such moments: in the units of the outcome the fourth power
  of the distance overflows where the kurtosis does not (a scale of $10^{100}$). The unit is not
  the span of the cuts: QuadGK controls the error of the integral against its norm, and in those
  units the means of skew-$t$ tilts were $2\times10^{-10}$ off.
- An end of the support where the density is infinite (a beta with a shape below 1, a gamma
  with one below 1) is integrated in the logarithm of the distance from it, $y=e+(c-e)e^{-u}$
  from the nearest cut $c$, out to the smallest distance a number there can have, and the rest
  from the rate of decay. Quadrature in the outcome met the end itself: `Beta(0.3, 0.3)` gave
  `NaN`, `Beta(2, 0.3)` missed its tolerance.
- The mean is the median plus the expected distance from it, and the central moments are taken
  about it. As the expected value of $y$ itself its error was the tolerance times the distance
  from 0: $1.2\times10^{-4}$ for an unchanged tilt of $N(10^{11},1)$. What is left there is the
  spacing of the numbers near the median ($1.5\times10^{-5}$ at $10^{11}$); at $10^{12}$ the
  quadrature cannot reach its tolerance and the moments are refused.
- Accuracy $10^{-12}$ or better against closed forms away from the edge of existence, and up to
  it for tilts on percentiles of Student-$t$ and skew-$t$ baselines ($10^{-13}$ for the variance
  at $2+10^{-14}$ degrees of freedom); 3 ms a moment with a skew-$t$ baseline.
- Tilting on the median moves the mean much less than the median: the December 2007 "Credit
  crunch" has median −0.35 and mean 0.29, the baseline 1.3 for both.

**Scenarios, backstop, redundancy** (`src/scenarios/`).

- `Scenario` holds a name and either a distribution or what is known about it; it becomes a
  density only when it meets a baseline (`scenario_density`). `band = (0.15, 0.85)` is the
  construction (6.5).
- `backstop` is (7.1), over the alternative scenarios only, for any percentiles: minimum below
  one half, maximum above, median at one half. In `synthesize`, `backstop` may also be `false`
  or a distribution of the user's. A backstop that copies a scenario is kept, with a warning.
- `redundant` measures the EMR between two components (§6.4, (6.8)–(6.9)) from the columns of a
  design, each scaled by its sum, both in Float64 at least. In the design's type a Float16
  design lost its copies: two identical columns of 8192 masses of 1/8192 gave 0, each product of
  two masses rounding to zero, and identical random columns 0.4964. Before a synthesis the design
  is built against the equal-weight mixture of the components. The printed result of
  `synthesize` names the pairs within $10^{-6}$ of 0.5. When the constraint holds a component at
  the baseline's weight, it also says that the constraint splits the baseline and a copy of it
  unevenly (methodology §6.4). With nothing held, an uneven split is the data's, of a near copy.
  Nothing is dropped.

### 4.4 Evaluation design (C5)

One representation for all evaluators (§8.3): nodes, base probabilities $\beta_i$, mass matrix
$M$; $\pi_{pf}(\alpha)=\sum_i\beta_iF_i/(\beta_i+F_i)$ with $F=M\alpha$. `EvaluationDesign` also
holds the captured masses and the $K\times K$ matrix of cross moments $C_{jk}=\int p_jp_k/p$ of
(8.5). EMR is a sum over the nodes. ESS is $(m'\alpha)^2/\alpha'C\alpha$, usually computed
without revisiting the nodes. For supplied masses and Monte Carlo draws, $C$ is summed over
the nodes. Each term is the smaller mass over $\beta_i$ times the larger, in Float64 at least. A node
where $\beta_i=0$ and both masses are positive makes it infinite, however small they are. With
the product of the masses formed first, the term underflowed and was dropped. Where the
quotient overflows, the term is formed from the fractions and exponents of the three numbers
(a mass of $10^{-10}$ where the reference has $10^{-320}$ made $C$ infinite for a term of
$10^{300}$), and in $\alpha'C\alpha$ a term is $\alpha_j(\alpha_kC_{jk})$, which neither overflows
nor turns an infinite moment into `NaN` when two weights multiply to zero. The EMR too is summed
in Float64 at least: in Float32 a million equal masses gave 0.50452 for 0.5, and in Float16 8192
of them 0.125. $C$ itself is stored in the design's type, so an entry beyond the largest number of
that type is infinite, and an ESS below about $1/\texttt{floatmax}$ comes out 0. In Float16 that is
any ESS below $1.5\times10^{-5}$: a mass of 0.5 where the reference has $2^{-20}$ gives 0 for
$3.8\times10^{-6}$. Storing $C$ wider would give it a type parameter of its own in
`EvaluationDesign`, for numbers that print as 0.0%. A mass above $\sqrt{\texttt{floatmax}}$, 256 in
Float16, has $C_{jj}$ at least its square and infinite, and an ESS of 0 whatever its true value:
masses in a low precision are best normalised. The ESS itself is computed in Float64 at least,
for one component as for a mixture; in the design's type the square of such a mass overflowed
too, and the ESS of the component alone was `NaN`.

If a positive component in the mixture has a second moment below the smallest normal number
of the design's type, or the weighted second moment underflows, ESS is computed on the nodes
after dividing the mixture masses by their sum. This preserves the ESS of a column scaled by
$10^{-200}$ even though its second moment can round to zero. An infinite moment still gives
zero ESS. Both concordance measures check the sum of the weights in at least Float64. In
Float16 and Float32 they allow half a unit in the last place of 1 for each weight: the optimiser
rounds each of its own, and `w ./ sum(w)` rounds the sum and every quotient.

**Quadrature in one variable** (`src/evaluation/quadrature.jl`), the default.

- **Mesh.** The line is cut at quantiles of the reference and of every component, at levels
  0.5, 0.15, 0.02, $10^{-3},10^{-5},\dots$ down to a tenth of the tolerance in both tails, at
  finite support ends, at the targets and knots of tilts and at user breakpoints. Cutting at
  each density's own quantiles keeps a narrow density from falling between the nodes of a wide
  piece. The parts of a mixture are cut one by one, and Distributions' wrappers are looked
  through (`_mesh_points!`): an `AffineDistribution` is cut at the points of its base, mapped,
  a `Truncated` one at those of the untruncated distribution between its bounds.
- **Refinement.** Gauss–Legendre of fixed order on each piece (12 nodes by default), compared
  with the same rule on the two halves; a piece is halved until the masses, the EMR of each
  component and of the equal-weight mixture, and the diagonal of $C$ agree to `rtol` relative
  to their totals. Undeclared jumps are found by the halving, at the cost of more nodes.
- **Tails.** Beyond the outermost cut, pieces of doubling width are added until two in a row
  are negligible and shrinking; the rest of $C$ beyond the last piece is then added as a
  geometric series in the ratio of the last two, and the tail is extended until that rest is
  negligible too. For a slowly falling tail the rest is many times the last piece. When the
  tail has not died out after 120 doublings, the rest is summed as a geometric series if its
  ratio is below one and set to infinity otherwise: this returns an ESS of 0 for a divergent
  $\int p_j^2/p$ and the right value just short of divergence. A tail that has stopped falling
  but holds less than the tolerance flags the design, unless the integral is found infinite as
  follows. The masses are not extrapolated.
- **Divergence far out** (`_divergent_tails!`). The extension stops where its pieces stop
  mattering, which for a component narrower than the reference in the body and heavier in the
  tails is before the tails take over: $p_j^2/p$ falls near the body and rises without bound
  further out ($SkewT(0, 0.5, 0, 50)$ against $N(0,1)$ stopped near 15, with an ESS of 0.67 for 0).
  On each infinite side of the reference, $\int p_jp_k/p$ is therefore set to infinity when it
  diverges there, decided from the tail indices when the reference and both components have
  them (`_tail_index`: Student-$t$, skew-$t$, tilts on percentiles and affine maps of them;
  divergent when $\nu_j+\nu_k\le\nu$), and otherwise from the log integrand times the distance
  at $10^{50}$ and $10^{100}$ interquartile ranges, which must fall by a margin, as for the
  moments of a tilt (§4.3). A tail within about $10^{-6}$ of the edge counts as divergent there.
- **Grading.** Beyond the outermost cuts of each density no piece is more than 16 times as wide
  as its distance from them plus an eighth of the range between them. Without it a far
  breakpoint or a much wider component leaves a piece whose nodes all lie beyond where
  $\int p_j^2/p$ has died out, and the ESS comes out wrong with `converged = true`. A factor of
  8 is as accurate but adds nodes to the designs of the papers.
- **Where the reference's log density overflows.** The log density of a normal, a Student-$t$
  or a skew-$t$ squares the outcome and is $-\infty$ beyond about $1.3\times10^{154}$ standard
  deviations, where that of a wider component is still finite. No point is graded there. A node
  that still falls there, more than $10^{50}$ interquartile ranges from the reference's median
  and inside its support, leaves every component out of $\int p_j^2/p$ (not of the masses), and
  the design is flagged unless each such integral is infinite anyway. Nearer than that, a log
  density of $-\infty$ is a true zero of the reference, as in a gap between the parts of a
  mixture, and $\int p_j^2/p$ is infinite.
- **Logs.** $C$ is accumulated as $\Delta\exp(\log p_j+\log p_k-\log p)$, also on pieces whose
  nodes are not kept: its integrand can peak where the densities underflow. The rounding error
  of that expression is a floor on the tolerance for $C$ only; applied to the masses it loses
  tail mass.
- **Ends where a density is unbounded.** At a node that rounds onto such an end the density is
  taken at the nearest number towards the inside of the support where it is finite
  (`_finite_near`): a node outside the support has density 0, and from inside the search doubles
  its step and then bisects. A mixture is searched part by part. What lies within one unit in
  the last place of the end cannot be resolved.
- **`converged = false`**, with a warning, when halving gives up on a piece (40 halvings,
  adjacent numbers, 200,000 pieces) while the whole and its halves still disagree on a mass, a
  misclassification rate or a finite $\int p_j^2/p$; when the tail masses have not died out;
  and when a density had to be taken further than the next number from a node.
- **Limits.** The tolerance is relative to totals, so an EMR far below the masses is accurate
  in absolute terms only, and one below $10^{-18}$ is not resolved; at the EMRs of the papers,
  0.2–0.5, this does not matter. Divergence of $\int p_j^2/p$ is detected in an infinite tail,
  not at a finite end of the support. There the result is one of three: an ESS of exactly 0
  when the first pass overflows; an astronomically small one, about $10^{-283}$, with
  `converged = true`; or, for a divergence like a small power or a logarithm, a
  plausible-looking small value with `converged = false` (Uniform(0, 1) against Beta(2, 2):
  0.061, really 0). The `ess` docstring lists the three. Not covered: densities without
  `quantile`; element types other than `Float64`.
- **Accuracy**, as tested: closed forms to $10^{-8}$ or better ($N(0,1)$ against $N(a,1)$ with
  ESS $e^{-a^2}$, Gaussian scales, $U(0,1)$ against $U(0,2)$, Student-$t$ pairs on both sides
  of $\nu_j=\nu/2$, a reference that is a mixture of the components).
- **Cost**: 8 skew-$t$ components against a skew-$t$ reference give about 1,700 nodes in 19 ms,
  almost all of it the quantiles for the mesh; the EMR of a mixture then takes 3 µs and its ESS
  40 ns, without allocation.

**Monte Carlo** (`src/evaluation/montecarlo.jl`), the papers' method, in any dimension.

- `MonteCarlo(n; rng, normalize = true)`: the nodes are $n$ draws from the reference,
  $\beta_i=1/n$, and column $j$ of $M$ holds the importance weights of component $j$,
  self-normalised by default. EMR and ESS on that design are (8.1) and (8.2) exactly.
- **Captured mass.** `captured` is the average density ratio of each component before
  normalisation, which `captured_mass` returns; `mass` is the column sums of $M$, which the ESS
  formula needs. Self-normalisation hides mass outside the reference's support (§8.2).
- Ratios are formed in logs and scaled by the largest, which is multiplied back from the
  logarithms where its exponential overflows (beyond a log ratio of 709.78, where
  `captured_mass` was `Inf`). The log density of each distinct
  distribution is computed once per sample: for the baseline and tilts of it, one skew-$t$
  evaluation per draw.
- **Accuracy** against quadrature, Dec 2007, at $n=2\times10^5$: EMR within $4\times10^{-4}$,
  ESS within 0.2 points, weights within 0.001. That is far less noise than in the published
  tables, because the tilts are exact: most of the sampling error of [P]'s procedure comes from
  estimating the tilts and the percentiles on samples.
- **Cost** at $n=10^6$ with the eight components of Dec 2007: about 1 s for `synthesize`.
- Not done: standard errors of the estimates.

**The authors' procedure is a script, not a mode of the package**
(`scripts/replicate_paper.jl`, `authors_procedure`): a baseline sample for the tilts, weights
on the reference sample, the backstop and the percentiles by resampling. It builds its design
with `EvaluationDesign(nodes, β, M)` and uses the package's optimiser. Inside the package it
would need a second result type and code path serving replication alone. With indicator scores
the tilting vector that [M] finds by twenty Newton steps has a closed form, which the script
uses. The script prints each table of [P] four ways (published, exact, Monte Carlo evaluator,
authors' procedure averaged over runs).

### 4.5 Weight optimiser (C7)

`src/optimize/`. The problem is small ($K\lesssim20$), smooth and strictly concave, with the
analytic derivatives (4.5)–(4.7). The constraints are few and linear, so the faces of the
feasible set are searched directly, by an **active-set Newton method**: exact ties and exact
zeros, without a barrier parameter.

- **Working set.** Components tied to the baseline share one variable with it; components at
  zero (possible only for $\epsilon=0$) are removed; the rest are free. On that face a Newton
  step is taken subject to the weights summing to one (Cholesky of the reduced Hessian, scaled
  to a unit diagonal). The multiplier of the sum is $\lambda_0$ of §4.5.
- **Start.** Strictly inside: baseline $2/(K+1)$, the others $1/(K+1)$.
- **Steps.** A step stops at the first constraint it meets, which joins the working set; every
  weight a step sends to zero joins the zero set. With $\epsilon>0$ a step covers at most 99% of
  the distance to zero. Backtracking line search on the objective.
- **Stopping.** Near the optimum the objective is too flat to rank two points, so the last
  Newton steps are taken without a line search, until each is below $10^{-10}$ of its weight.
  The tolerance is relative, so that weights of order $\epsilon$ are solved as accurately as
  large ones.
- **Releasing.** When a face is solved, the constraint with the most negative multiplier is
  released; with none, the point is the optimum. A component released from zero is first moved
  off it by a small amount that measurably raises the objective, because the Hessian can be
  unbounded at zero. Where the reference has almost no mass the best weight can be positive but
  of order $10^{-18}$: it stays at zero.
- **Near copies.** Along the difference of two nearly identical components the objective is so
  flat that a wrong configuration can have every multiplier within the tolerance. Two more
  moves are then tried, each only where both the quadratic model and the objective find a
  measurable gain: a tie released (`_flat_untie`, `_flat_release`), and weight moved from one
  component alone to another (`_flat_move!`). A release is predicted for the step actually
  tried, and a refused release does not reset the count of steps taken without help from the
  objective.
- **Linear dependence.** If the reduced Hessian is singular (duplicated scenarios with
  $\epsilon=0$) a ridge is added to the Newton step. With $\epsilon>0$ duplicates get equal
  weights and the solution is unique.
- **Uniqueness**, decided at the end. With $\epsilon=0$ the gradient is orthogonal to every step
  that keeps the mixture, so by the first-order conditions such a step changes no weight that a
  constraint holds with a positive multiplier. It moves the free weights, the baseline with the
  components tied to it by such a multiplier and, where the multiplier is zero, a component at
  zero (up only) or one tied with the baseline (not above it). The weights are unique unless the
  null space of the scaled Hessian on those coordinates, among steps that sum to zero (smallest
  eigenvalue at most $10^{-11}$), holds a step of the allowed signs. For each of its $k$
  coordinates and each sign, whether a step with that coordinate at least 1 (or at most $-1$)
  keeps every sign to within $1.5\times10^{-8}$ is a least-distance problem, solved by nonnegative
  least squares (Lawson and Hanson, 1974, ch. 23): $2k$ small problems, and no limit on the
  number of components. The edges of the cone that the signs cut out, tried one by one, were
  $\binom{q}{k-1}$ for $q$ signs, and beyond $10^5$ of them the test answered without looking
  that the weights were not unique: ten pairs of copies at zero, 21 components, where the
  baseline alone reproduces the reference. If there is such a step, `unique = false`, with a
  warning. The final face alone, without the components at zero, called
  a continuum of optima unique: mixtures of two uniforms with weights 0.1, 0.2 and 0.9 on the
  first, against a reference with 0.11, gave $(0.9,0.1,0)$ with `unique` true, where
  $(0.9875,0,0.0125)$ and every point between do as well. Linearly dependent components can have
  unique weights: a copy of the baseline at zero while a component is tied with the baseline
  (methodology §6.4), or a reference that a single point of the simplex reproduces (against the
  mixture with 0.1, the weights $(1,0,0)$ above). With $\epsilon>0$ the test is the same, and the
  prior makes the Hessian definite unless it is too weak to be resolved: with
  $\epsilon=10^{-15}$, the split between the baseline and a near copy of it is not. For a design
  in a lower precision, with rounding unit $u$, the two tolerances are at least $16u$ and
  $(16u)^2$: rounded to Float32, the mixtures above had a multiplier of $3.3\times10^{-8}$ at
  zero, and rounded to Float16 a curvature of $7.6\times10^{-8}$ along the segment of optima,
  and with the tolerances of the search alone both were called unique.
- **Underflow.** Where $\beta_i+F_i$ is below $\sqrt{\texttt{floatmin}}$ the Hessian term is
  formed from factors that cannot overflow (§8.3). In the Newton direction the step of the
  block with the largest terms is taken from the others through the sum constraint: for a
  component of tiny curvature the direct difference has no correct digit.
- **A smallest $\epsilon$.** A positive $\epsilon$ below $10^{-150}$ is refused: the weights it
  keeps positive are of its order and their squares underflow.
- **Precision.** The tolerances are set for `Float64`. A design in a lower precision is solved
  in `Float64` and the weights rounded back.
- **Known limits, all with $\epsilon=0$** (the posterior mode is not affected):
  - where no gain can be measured, the weights are not identified along a flat direction: at a
    relative perturbation of $10^{-5}$ a copy can hold 0.06 of the weight at a cost of
    $10^{-13}$ in $\log\pi$;
  - copies nearer than an $L_1$ distance of about $10^{-5}$ make a face singular, and the
    search can stop up to $5\times10^{-13}$ short;
  - with the modal constraint, a configuration that only moves on two pairs of near copies at
    once can be left up to $3.3\times10^{-8}$ below the optimum in $\log\pi$, with `converged`
    and `unique` true. It is not fixed: that would add a rule to the search for a case the
    default does not meet. Comparing with the posterior mode at $\epsilon=10^{-15}$ shows it.
- **Verification.** On random designs the result satisfies the first-order conditions computed
  independently of the solver, the identity $\lambda_0=\sum_j\alpha_jg_j+K\epsilon$ and the
  floor (4.8); it matches a brute-force grid for two and three components; a reference that is
  a mixture of the components returns its weights to $10^{-9}$, with an exact zero on a
  component that is not in it. The adversarial cases (duplicates, near copies, far components)
  are in `test/test_weights.jl`.
- **Cost**: 0.15 ms for the eight components of Dec 2007; typically 5–20 iterations.
- When a component's multiplier is zero (a reference that is exactly a mixture of the *other*
  components) its posterior-mode weight shrinks like $\sqrt\epsilon$, not like $\epsilon$. The
  floor (4.8) still holds.

### 4.6 Plots, documentation, continuous integration (C10)

- **Functions.** `plot_densities`, `plot_cdfs`, their versions ending in `!` that draw into an
  axis, `plot_synthesis` and `plot_scenarios`. They are declared and documented in
  `src/plots.jl` and get their methods from `ext/ScenarioSynthesisMakieExt.jl` when Makie is
  loaded; without it, the error says which package to load.
- **Jumps.** A tilted density has jumps, and an even grid draws a jump as a slope. The curve is
  evaluated on the grid and at the two neighbouring numbers of every jump (`_jump_points`: the
  targets of a `PercentileTilt`, the knots of a `ScoreTilt`, those of the parts of a mixture
  and of the base of a wrapper). A wrapper evaluates its base at a rounded $(x-\mu)/\sigma$, so
  a mapped point is moved onto the jump (`_mapped_jump`). This part needs no plotting package
  and is tested without one. The ends of a bounded support are not jump points: next to one a
  density can be unbounded, and a point that close would set the scale of the plot.
- **Range.** From the 1st to the 99th percentile of the distributions, unless `limits` is
  given.
- **Colours** are fixed by what a curve is (reference dashed in ink, baseline blue, the
  synthesis or a scenario orange), and every figure with more than one curve has a legend.
- **Figures of [P]** (`scripts/paper_figures.jl`): Figures 1 to 5 from the published
  percentiles. They differ from the paper on purpose: exact densities where the paper draws
  histograms of its samples, and jumps as steps.
- **Documentation site** (`docs/make.jl`, Documenter). Every example is run at build time, so
  the build is a test of the examples. The methodology page is `methodology.md` itself,
  converted at build time; a link to a section that does not exist stops the build.
- **Continuous integration** (`.github/workflows/CI.yml`): the suite on Julia 1.10 and the
  current release, and the documentation build, on every pull request; on `main` and on tags
  the site is deployed to `gh-pages`.
- Not done: a recipe for Makie's own `plot`; plots of the weights; interactive plots.

### 4.7 Location shift and several variables (C13–C15, C17)

`src/distributions/copula.jl`, `src/evaluation/grid.jl`, and the methods for joint
distributions in `montecarlo.jl`, `scenario.jl`, `synthesis.jl`, `plots.jl`.

- **Shift.** `location_shift(d, m)` returns `d` moved by `m − median(d)`: a `SkewT` with
  another location for a `SkewT`, Distributions' affine wrapper otherwise. The median of a
  symmetric skew-$t$ is its location, so a forecast is hit exactly, and a scenario with the
  forecast of the baseline is the baseline object itself.
- **Copula density.**
  $\log p(y)=\sum_k\log f_k(y_k)-\tfrac12\log|\rho|-\tfrac12z'(\rho^{-1}-I)z$ with
  $z_k=\Phi^{-1}(F_k(y_k))$ formed from the logarithm of the nearer tail probability. No
  clamping: 60 scales out the score of a skew-$t$ is still exact. Tilts have log tails that do
  not round, and mixtures and wrappers are looked through (§12.4). The constructor refuses a
  matrix that is not a correlation matrix with a smallest eigenvalue of at least $10^{-10}$:
  whether a Cholesky factor exists does not decide it, since rounding lets many singular
  matrices through.
- **Draws.** $z=L\varepsilon$, then the quantile of each marginal at $\Phi(z_k)$, from the upper
  tail when $z_k>0$.
- **Monte Carlo, any dimension.** The draws are the columns of a matrix and each is a node; the
  rest is the code of one variable. Any `ContinuousMultivariateDistribution` with `rand` and
  `logpdf` works.
- **Grid for two variables** (§12.6). Each axis is cut into the final pieces of the quadrature
  of one variable run on the marginals, tail extension included, with at most 8 Gauss–Legendre
  nodes a piece: $\int p_j^2/p$ lives beyond where either density has mass, and axes cut at
  quantiles alone get it wrong for a distant component. An axis keeps the pieces that hold a
  share of an integral of the marginals and one more on each side, and takes only the
  breakpoints within its own range. The design is refused above $6\times10^7$ entries, with a
  pointer to `MonteCarlo`.
- **Infinite cross moments** (§12.6). $C_{jj}$ is infinite when it is for a marginal, or when
  (12.4a) fails, which is decided before the grid is built (`_divergent_together`). For each of
  the four corners of the plane the growth of the squared normal scores of a component and of
  the reference is compared (`_tail_rates`): from the tail indices where the types have them,
  otherwise from the log tail probabilities at two distances, $10^{50}$ and $10^{100}$
  interquartile ranges out or $10^{-100}$ and $10^{-200}$ from a finite end (nearer where the
  marginals round), extrapolated linearly in one over the logarithm of the distance. The
  integral is infinite when $2Q_j\le Q_p$ in some direction, $Q$ being the quadratic forms in
  the scores; for a reference that is a mixture the inequality must hold for all its parts in
  the same direction, and the candidates are the axes and the roots of each. No cell is cut for
  an infinite integral, and the design is not flagged for it. The grid alone gave an ESS of
  0.958 for 0, with `converged = true`, to $t_{50}$ marginals against $t_{90}$ and $t_5$ at
  correlation 0.5. As tested: the closed form of two normal copulas for seven kinds of
  marginals, and the threshold on either side for power, exponential and normal tails.
- **Cells.** Each cell is compared with its four quarters and cut in four where they disagree
  by more than `rtol` of the total of an integral, eight times at most. At strong correlation
  two densities differ along a band about $1/|\Sigma^{-1}\delta|$ wide, much narrower than the
  pieces of the marginals. The cross moments are summed over all nodes; the nodes themselves
  are kept or dropped with their cell, by the cell's masses and misclassification rates. A
  floor on the mass at each node would drop the cut cells, where a small rate lives.
- **Nodes at an end of a support.** A node at or beyond an end of a marginal's support has
  density 0. Just inside a finite end of a moved or truncated marginal, where the tail
  probability rounds to 0, the tail is taken as the density times the distance to the end,
  within $10^{-8}$ interquartile ranges of it; further in, a score that is not finite is
  refused.
- **What the grid does not guarantee.** `converged` is false, with a warning, when a cell still
  disagrees with its quarters after eight cuts, when the cells dropped hold more than `rtol` of
  a mass or a rate, when a density does not integrate to one within $\max(10^{-6},10\,$`rtol`$)$,
  or when the outermost pieces hold more than that share of an integral. The grid is not
  extended beyond the axes: a component at correlation 0.99 against independent variables has
  $\int p_j^2/p$ along the diagonal far beyond them, and is flagged. Nor does `converged = true`
  bound the error of the whole at strong correlation: each cell is held to `rtol` of a total
  from the first pass, and across the ridge a converged rate is up to $3.5\times10^{-8}$ off at
  $\rho=0.999$ and $3.8\times10^{-7}$ at 0.9999. Near a correlation of $\pm1$ the cells are cut
  many times and the design can take gigabytes.
- **Cost**: on the joint panel of [P2] no cell is cut; the design takes 0.31 s and the
  synthesis 0.5 s.
- **Synthesis.** `synthesize` is one method for both cases. The distance of each component
  from the baseline is by quadrature wherever a grid exists, otherwise by the method of the
  synthesis. Percentile columns come from the marginals, which are known for copula
  distributions, normal distributions and mixtures of them, and are `missing` otherwise.
- **Backstop of several variables.** Built for each variable from that variable's scenario
  percentiles, with the copula of the baseline. [P2] defines none (§14, item 9).
- **Contours.** `plot_contours` draws regions of highest density: the density is evaluated on a
  grid and the levels are those whose upper sets hold the given probabilities. Rather than draw
  a wrong outline it refuses a range given in `limits` that cuts a region or holds less than
  its probability. The default range, the 1st to the 99th percentile of the marginals, is
  widened instead, with as many more points as it is wider, up to ten times its width and 2000
  points in each direction. Three things make the grid resolve the density: a point a
  thousandth of a step on each side of every jump of a marginal, so that no cell lies across a
  jump; at least 1000 cells in every region, with more points where a region has fewer; and
  cells that add up to at most 1 and to at least what the range holds by the marginals, within
  half a percent. A grid that fails one of them is refused.
- **Replication scripts for [P2].** `scripts/replicate_risks.jl` prints each of the five panels
  three ways: published, exact, and on draws from the reference repeated with different seeds.
  There is no "authors' procedure" to imitate: the densities are in closed form, so the paper's
  computation is the Monte Carlo evaluator. `scripts/risks_figures.jl` redraws Figures 3 to 9,
  with the synthesis at the maximum-likelihood weights as the published figures have it (§14,
  item 13).
- Not done: tilting a joint density (C12); the $t$ copula that [M2] has as an unused option;
  the exponents $\gamma_k$ of the "ignoring dependence" variant; Monte Carlo standard errors.

## 5. Dependencies

A small core built on Distributions.jl, optimisers in-house, plotting as an extension.

| Kind | Package | Use |
|---|---|---|
| deps | Distributions | the interface, `MixtureModel`, existing families as inputs |
| deps | StatsFuns | Student-$t$ and normal functions in log form |
| deps | SpecialFunctions | beta and gamma functions |
| deps | QuadGK | integrals, Gauss nodes |
| deps | LinearAlgebra, Random, Printf | standard libraries |
| weakdeps | Makie | the plotting extension |
| test | Test, TestItems, TestItemRunner, StableRNGs, Aqua, CairoMakie, Random, Printf | the last two for the replication scripts the tests load |
| docs | Documenter, CairoMakie | the site and the figure scripts |

StatsFuns, SpecialFunctions and QuadGK are already in Distributions' dependency tree. A
dependency is added to `[deps]` in the change that first uses it (Aqua flags unused ones). Not
used: Optim, JuMP, Roots, LsqFit, Tables.jl.

`julia = "1.10"`. The lower bounds in `[compat]` are the lowest versions under which the suite
passes, and for Distributions the lowest that returns the quantiles of a mixture whatever the
units:

- QuadGK 2.9.4: earlier versions throw a `DomainError` the score tilts cannot catch, evaluate
  the integrand at the ends of an interval, or fail on tiny intervals;
- Distributions 0.25.128. Until then the quantile of a mixture is a bisection that stops at a
  width of 3.7e-11 whatever the size of the outcomes: it does not end for outcomes from 2.6e5
  on, which lie further apart, and stops before its first step for outcomes in units of 1e-12.
  The percentiles of a synthesis, the mesh of a mixture taken as reference (`redundant` uses
  one) and the range of a plot are such quantiles. The bound before was 0.25.80, the first
  with `AffineDistribution` of a negative scale;
- SpecialFunctions 2.1.4; StatsFuns 1.0.0, though Distributions 0.25.128 does not install with
  a StatsFuns before 1.5.2.

The `docs` environment needs Julia 1.11: it finds the package through `[sources]`, which 1.10
does not read, and the Markdown parser of 1.10 reads `[P] (…)` in the methodology as a link.

## 6. Layout

A single module file with `include`s by topic.

```
src/ScenarioSynthesis.jl
src/distributions/   skewt.jl  quantile_fit.jl  tilted.jl  score_tilt.jl  moments.jl  copula.jl
src/scenarios/       scenario.jl  redundancy.jl      (the backstop is in scenario.jl)
src/evaluation/      design.jl  quadrature.jl  montecarlo.jl  grid.jl  concordance.jl
src/optimize/        objective.jl  weights.jl
src/synthesis.jl     (results and their display)
src/plots.jl         (the plot functions, declared and documented; where a curve is evaluated)
src/data/            tealbook.jl  risks_and_uncertainty.jl
src/bvar/            bvar.jl
ext/ScenarioSynthesisMakieExt.jl
test/                test_*.jl (TestItems, tagged; the published tables are matrices in them)
scripts/             replicate_paper.jl  paper_figures.jl  replicate_risks.jl  risks_figures.jl
docs/method/         methodology.md  implementation.md  bvar.md
docs/                Project.toml  make.jl  src/*.md      (the documentation site)
.github/workflows/   CI.yml  CompatHelper.yml
```

## 7. Data

- `ScenarioSynthesis.Tealbook` (`src/data/tealbook.jl`): `dec2007`, `dec2018` and `dec2019`,
  each a `NamedTuple` with the baseline percentiles, the scenarios as `Scenario`s (median =
  point forecast, unrounded), the excluded scenarios, the reference percentiles, and the
  published skew-$t$ distributions of [P, Table 3] with their one-decimal parameters
  (§10.1–10.3). The numbers come from public documents and have been checked against the
  Federal Reserve originals. December 2019 is in [M] but not in [P]: it has no published
  results to compare with.
- The published one-decimal parameters do not reproduce the tables (the Dec-2007 baseline
  scale, 1.1, is the rounding of 1.146). The replication tests fit the densities from the raw
  percentiles.
- `ScenarioSynthesis.RisksAndUncertainty` (`src/data/risks_and_uncertainty.jl`): `dec2007` and
  `dec2018`, laid out alike, with the scenarios as shifts. Beyond numbers from public documents
  they hold numbers that come from [M2] and cannot be recomputed here (§12.7, §13): the
  skew-$t$ parameters of the two references of December 2007, the model quantiles for the
  conversion from CPI to core PCE inflation, the copula correlation, and the degrees of freedom
  of two fits. These are facts read from a package licensed CC BY-ND 4.0, with attribution in
  the docstring; no code of it is adapted.
- The two modules are kept apart because the scenario sets differ between the papers (§14,
  item 6) and because a scenario is a tilt in one and a shift in the other.
- The published result tables are matrices in the test files.

## 8. Tests and replication targets

TestItems with tags; `StableRNG` wherever random numbers are drawn.

**Analytic unit tests**

| Area | Tests |
|---|---|
| Skew-$t$ | c.d.f. (5.4) against the integral of the density for $\nu\in\{1,1.5,3,3.4,50,\infty\}$, $\vert\alpha\vert\le30$; the Student-$t$, $\Phi(z)^2$ and skew-Cauchy closed forms; reflection; quantile round trips; the cumulants of §5.1; `rand` against the c.d.f.; `Float32` and `BigFloat` parameters and points; extreme quantiles against the Cauchy and Student-$t$ tails |
| Fit | exact recovery of quantiles generated from a known skew-$t$; closed form (5.7): 1.146 for Dec 2007; objective no worse than at the published parameters |
| Tilting | closed form against Newton; tilted quantiles hit targets; ESS formula (6.7); a mean on a Gaussian baseline equals a location shift; a mean on a $t$ baseline is refused; gamma and Laplace baselines; targets at or beyond the edge; dependent and constant scores |
| Redundancy | the scenarios [P] excludes are the pairs found, and no others; (6.8); (6.9) for two tilts; equal posterior-mode weights for redundant components |
| Moments of tilts | a normal tilted on percentiles is a mixture of truncated normals; mean tilts of normal and gamma baselines; which moments exist for Student-$t$ baselines; accuracy near the edge of existence |
| EMR / ESS | identical densities give 0.5 and 100%; $N(0,1)$ against $N(a,1)$: ESS $e^{-a^2}$, bounds (3.4); $U(0,1)$ against $U(0,2)$: $1/3$ by quadrature, $0.5$ with self-normalised weights (the pitfall) |
| Optimiser | a reference built as a known mixture returns the mixing probabilities; brute-force grid for $K\le3$; first-order conditions and multiplier signs; the floor (4.8); exact ties; duplicate and nearly duplicate columns |
| No baseline | exactly the weights of a baseline with (4.3) off; the same in any order; no better point on a grid of the simplex; a reference that is a mixture of the scenarios returns its weights; what needs a baseline is refused |
| Evaluators | Monte Carlo within a few standard errors of quadrature; (8.1)–(8.2) reproduced exactly on the draws; what a sample cannot see (mass outside the support, a divergent $\int p_j^2/p$) |
| Shift | a skew-$t$ moved is a skew-$t$ with the same scale, shape and tails; skewed baselines (the median moves, not the location); shift against tilt to the same median; the residual divergence |
| Copula | normal marginals give the multivariate normal, tails included; zero correlation gives the product; bounded supports; draws have the marginals and the score correlation |
| Several variables | two normals with common covariance on the grid to $10^{-8}$ and on draws in two and three variables; a component far out in the tail of the reference; a heavier-tailed marginal gives ESS 0; a reference that is a mixture of the components returns its weights |
| Contours | levels of a bivariate normal against $(1-p)/2\pi$; ranges that are too narrow or cut a region are refused; the default range widened; heavy tails against draws; marginals with jumps against exact integrals; a grid too coarse is refused |

**Replication of [P]** (`test/test_synthesis.jl`; §10.4–10.5)

| Target | Inputs | Criterion |
|---|---|---|
| Table 3 (skew-$t$ parameters) | percentiles of §10.1–10.2 | fitted quantiles match the inputs; parameters to one decimal, and only where identified |
| Table 4, Dec 2007 and Dec 2018 | fitted densities | percentiles and ET% within the last published digit; IS% within about one point; EMR within 0.01; weights within 0.02; which weights are tied at $\alpha_0$ and which are zero in $\hat\alpha$ |
| Table 5, Dec 2018 (Tealbook reference) | fitted densities | the same, **except IS%**: the published values are Monte Carlo estimates biased upwards (baseline: 77.7 published, 67.8 by quadrature, mostly 74–80 by the paper's estimator; §10.5) |
| Table 6, Dec 2007 (P15/P50/P85) | fitted densities, tails from (6.5) | as Table 4 |
| Figures 1–5 | fitted densities | a test runs `scripts/paper_figures.jl` and checks that every figure is written |

**Replication of [P2]** (`test/test_risks.jl`; §13.4–13.5)

| Target | Inputs | Criterion |
|---|---|---|
| Baselines | forecast and 70 percent interval | scale by the closed form (12.1) |
| December 2007, Blackbook and survey references | reference parameters of [M2], six scenarios as shifts, no backstop | ESS% within 0.1, EMR and $\alpha^*$ within 0.001; which weights are tied; residual divergence 0.070 and 0.048; with $\epsilon=0.05$ no weight below the floor (4.8) |
| December 2018, growth, two references | fitted references ($\nu=30.8$ for the Tealbook's) | Outlook-at-Risk: ESS% within 0.1, EMR 0.001, $\alpha^*$ 0.0015. Tealbook: ESS% within 0.3, the published values being estimates on draws |
| December 2018, growth and inflation | converted percentiles, $\rho$ from [M2] | by the grid: ESS% within 0.2, EMR and $\alpha^*$ within 0.001; on $2\times10^4$ draws: weights within 0.01 of the grid; the unconverted CPI percentiles do *not* give the table |

**How close.** One rule counts closeness for both papers (`agreement`, the same function in the
two replication scripts): the distance between the published number and the unrounded exact
value, in units of the last printed digit — at most half a unit, at most one, more.

| Paper | Printed numbers | To the printed digit | Within one unit | Further away |
|---|---|---|---|---|
| [P], Tables 4–6 | 264 | 226 | 26 | 12 |
| [P2], five panels | 100 | 80 | 12 | 8 |

A test of each script pins these counts: a change that moves them has changed a result. The
twelve of [P] are within the sampling error of the authors' procedure (§10.5). The eight of
[P2] are five against the Tealbook reference of 2018 and three effective sample sizes of the
joint panel (§13.5).

Tolerances reflect the limits of §10.6 (Monte Carlo noise, no seed, default optimiser
tolerances in [M]). The replication tests compare with rounded published numbers, which lets
most weights move by up to 0.009 unnoticed; so the package's own weights for the Dec-2007 panel
of Table 4 are pinned to $10^{-6}$, and the agreement counts catch a number that crosses a
rounding boundary. The paper-faithful runs on $10^6$ draws are the scripts, not the default
test run, which runs them on small samples.

## 9. Design choices and alternatives considered

| Topic | Choice | Alternative and why not |
|---|---|---|
| Skew-$t$ c.d.f. | one-dimensional integral (5.4) | bivariate-$t$ c.d.f. as in [M] (needs a routine for it); integrating the density (cancellation in the upper tail) |
| Default evaluator, one variable | quadrature | Monte Carlo only, as in [P]: noise of about $5\times10^{-4}$ in EMR at $n=10^6$ and more in the weights, because the objective is flat |
| Internal representation | masses $(\beta, M)$ | ratios $p_j/p$: overflow where the reference underflows |
| Tilting on percentiles | closed form | Newton on a baseline sample as in [M]: two extra sources of noise |
| [M]'s sample-based procedure | a script on the public API | an option of `synthesize`: a second result type and code path that only replication would use |
| Captured mass under normalisation | a field of its own in the design | reusing `mass`: the ESS formula needs the column sums of $M$ |
| Scenario percentiles in tables | exact quantiles of the tilted density | resampling as in [M]: noisy at low ESS |
| Optimiser | in-house active-set Newton | Optim.jl or JuMP with Ipopt: heavy for a concave problem of 5–20 variables with analytic derivatives. Barrier Newton with an active-set polish: two stages and a barrier parameter to reach the same exact ties and zeros |
| Keyword for $\epsilon$ | ASCII `epsilon` | `ε`: in the Julia REPL `\epsilon` completes to the lunate `ϵ`, a different character |
| Redundant scenarios | reported, never dropped | [M] drops by a floating-point threshold |
| Measure of redundancy | EMR between two components, within `atol` of 0.5 | distance between point forecasts as in [M]: undefined for scenarios that are densities or tilts on other scores |
| Tilting on general scores | Newton on integrals of the baseline density, refusing tilts that do not exist | Newton on a baseline sample as in [M]: returns a number also when there is no tilt |
| Jumps of the scores | located automatically, `breakpoints` for the rest | required from the user: easy to forget, and the error is silent |
| Forcing a tilt that does not exist | no option | a `force` keyword: nothing well defined to return; truncate the baseline instead |
| Result table | `NamedTuple` of columns | a Tables.jl dependency: not needed |
| Input data | Julia constants | TOML files: file I/O at load time for a few dozen numbers |
| Sample-only inputs (no density) | not supported: fit a density first | a kernel density extension: possible later, not core |
| Shift or tilt | a keyword of the scenario, `method = :shift`, default `:tilt` | a keyword of `synthesize`: the two could not be mixed in one set |
| Scenarios without a baseline | a method of `synthesize` without that argument, and a flag in the result | `modal_baseline = false` alone: the same weights, but the first scenario is still shown as the baseline, numbered 0, with the others measured from it. `baseline = nothing` in its place: three keywords (`backstop`, `modal_baseline`, `baseline_name`) would then mean nothing |
| Joint distributions | marginals and a Gaussian copula, as in [P2] | the multivariate skew-$t$ of Azzalini and Capitanio: its marginals cannot be set. A $t$ copula: in [M2] as an option never used |
| Name of the joint distribution | `GaussianCopulaDistribution` | `GaussianCopula`: the name of the copula itself in Copulas.jl, which this is not |
| Deterministic evaluator for two variables | product grid on the pieces of the two quadratures of one variable | Monte Carlo only, as in [P2]: seconds and sampling noise. Adaptive cubature: a new dependency |
| Data of [P2] | a module of its own | more fields in `Tealbook`: the scenario sets and the construction differ |
| Inputs that [P2] takes from its vector autoregression | the authors' numbers | the package's own estimates: the data cannot be shipped, and on them the model matches the authors' code, not their saved results (bvar §12) |

## 10. Milestones

| # | Milestone | Status |
|---|---|---|
| M1 | `SkewT`: density, c.d.f., quantile, `rand`, moments | done |
| M2 | Evaluation design, quadrature evaluator, EMR and ESS | done |
| M3 | Weight optimiser | done |
| M4 | Entropic tilting in closed form, backstop, scenarios, results and table | done |
| M5 | Quantile fit; [P] Tables 3–6 from the raw percentiles | done |
| M6 | Monte Carlo evaluator; the authors' sample-based procedure as a script | done |
| M7 | Tilting on general scores; redundancy diagnostic | done |
| M8 | Makie extension, figures of [P], documentation site, continuous integration | done |
| M9 | Tilting a joint density on percentiles of its variables | **on hold** |
| M10 | [P2]: scenarios by location shift, residual divergence, inputs; its tables for one variable | done |
| M11 | [P2]: Gaussian-copula joint distributions; Monte Carlo evaluator and synthesis in any number of variables | done |
| M12 | Deterministic evaluator for two variables; the joint table of [P2] | done |
| M13 | Contour plots; plots of a synthesis for two variables; documentation page for [P2] | done |
| M14 | Replication scripts for [P2]: its tables and its Figures 3–9 | done |
| M15 | Vector autoregression: model, priors, marginal likelihood, mode of the hyperparameters | done |
| M16 | Its sampler, draws of the coefficients, predictive simulation | done |
| M17 | The objects of [P2] for December 2018 from the authors' data | run locally (the data are not in the repository): matches the authors' code, not the results they saved (bvar §12.1, §12.3) |
| M18 | Conditional forecasts; the conversion of the references of December 2007 | conditional forecasts done; the conversion run locally: the authors' shape, a lower location (bvar §12.2, §12.3) |
| M19 | Synthesis of scenarios without a baseline | done |

## 11. Open questions

1. **Tilting a joint density (M9).** [P2] answers multivariate use for joint densities built
   from marginals and a copula, with scenarios as shifts. What remains is tilting a *joint*
   density on percentiles of its variables, which neither paper applies. On hold by the author's
   decision: not to be implemented for the moment.
2. **The exponents $\gamma_k$** of [P2, appendix A.2], which weight the variables differently:
   not density ratios, so not a synthesis in the sense of §2. Leave out, or add as a separate
   diagnostic?
3. **Three variables or more deterministically.** The grid grows with the power of the
   dimension; Monte Carlo is the method there. Sparse grids are possible and not planned.
