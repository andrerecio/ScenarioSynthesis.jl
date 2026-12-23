# Changelog

Changes that matter to someone using the package. Versions follow
[semantic versioning](https://semver.org); before 1.0 a change of the second number may break
code written for the one before.

## 0.4.1 — 2026-12-23

Corrections: tilts on a mean and a variance that were refused although they exist, effective sample
sizes of two variables that were finite where their integral diverges, percentile tilts far in a
tail, weights in a low precision, and errors that did not name what was wrong. No function or
keyword is renamed or removed. `synthesize` warns in one more case, two components of the same
name. The tables of the two papers agree with the published ones as they did in 0.4.0.

- **A tilt on a mean and a variance is found on baselines with heavy tails.** On tails heavier than
  a normal's, `tilt(baseline, (identity, abs2) => (m, v + m^2))` and the `Scenario` with these
  scores refused most targets as impossible: on a symmetric baseline, all those with
  `v + (m - mean)^2` above its variance. On the December 2007 baseline of the papers, a skew-t
  with 50 degrees of freedom, a mean of 0.5 with a variance of 1 has a tilt and was refused, and so
  were 62 of 104 targets tried. The search started where the tilting integral ceases to be
  finite, and stopped when its first step crossed that edge. It now starts again from inside.
  What it refuses has no tilt: on Student-t tails the baseline's own mean with a larger variance, on
  exponential tails a variance above that of the tilt on the mean alone. Tilts that were found
  before are unchanged (`docs/method/implementation.md`, §4.3).
- **A normal baseline can be tilted to twice its variance.** At twice the variance, or just below,
  some targets stopped with "the effective sample size of a tilt relative to its baseline could not
  be computed". That effective sample size is 0, or too small for a number, and is now returned.
- **A narrow tilt far from 0 no longer takes minutes.** `Normal(32.3, 0.137)` tilted to a
  five-hundredth of its variance did not finish: its pieces were integrated to a tolerance below
  the rounding of the density, and each ran to the limit of evaluations. It takes a third of a
  second.
- **`ess` is 0 for two variables whose integral diverges for the two together.** The grid
  looked for a divergence in each variable alone. A component with Student-t marginals of 50
  degrees of freedom against a reference with 90 and 5, at correlation 0.5, had an ESS of 0.958,
  with `converged = true`; a normal one against a reference with marginals `TDist(3)` and `Normal()`
  at 0.72 had 0.882. Both are 0. The divergence is now decided from the correlations and the tails
  of the marginals, whatever they are. A design in which only such an integral failed to converge
  is no longer flagged, and its cells are no longer cut for it. The EMR and the weights did not
  depend on it, and the joint table of the second paper is unchanged
  (`docs/method/methodology.md`, §12.6).
- **Percentile tilts far in a tail of a mixture, a truncated or a Student-t baseline are
  exact.** The upper tail of a mixture and of a truncated distribution came from a difference of
  numbers near 1: moving the median of an equal mixture of `Normal()` and `Normal(1, 1)` to 9, or
  that of a normal truncated at 0 to 8, gave a density of total mass 0.967, and a little further out
  the tilt was refused. The tails of `TDist` are lost further out still, 0 for `TDist(1)` at 1e8. As
  a marginal of a `GaussianCopulaDistribution`, `TDist(1)` was refused by the quadrature in two
  variables, with a normal score that was not finite.
- **`emr` and `ess` accept weights in a low precision that add to one up to its rounding.** They
  refused the weights that `synthesis_weights` returns for a design in Float16 or Float32, and
  weights in those types normalised with `w ./ sum(w)`, one vector in four for ten weights. The
  tolerance is half a unit in the last place of 1 for each weight.
- **`ess` of a component whose masses are very small.** Where the square of a mass underflows the
  ESS was wrong: 0 for masses below about 1e-162 in Float64, `Inf` below 1e-22 in Float32, and in
  Float16 0.75 for 1 already with a mass of 3e-4. It is now computed from the masses divided by
  their sum.
- **Errors that name what is wrong.** One `Scenario`, or one distribution, given to `synthesize`,
  `backstop`, `redundant` or `plot_scenarios` in the place of a collection failed inside with a
  `MethodError`. When no backstop can be built, because the baseline gives no probability to where
  the scenarios are, the message says that it is the backstop, and how to leave it out.
- **`synthesize` warns when two components have the same name**, which nothing told apart in its
  results.

## 0.4.0 — 2026-12-12

A synthesis of scenarios without a baseline, `synthesize(reference, scenarios)`, and
corrections: effective sample sizes, quantiles and moments that were wrong far in the tails, in
extreme units or in a precision below Float64, inputs that failed inside the package, and
statements of the documentation. No function or keyword is renamed or removed. `SynthesisResult`
has one more field, `has_baseline`, and the lowest version of Distributions accepted is
0.25.128. The tables of the two papers agree with the published ones as they did in 0.3.1.

- **`bvar_draws` and `bvar_forecast` start whatever the number of hyperparameters on a bound.**
  The chain started at a draw around the mode, drawn again until it fell inside the bounds.
  Each hyperparameter on a bound had to move inward, an even chance each: with sixteen `psi` on
  their bounds a thousand draws found no start, and the error asked for a lower `scale`, which
  shortens a draw but keeps its direction. The start is now one draw, reflected at the bounds
  it crosses. Such a chain mixes badly; fixing `psi` (`estimate_psi = false`), or data in other
  units, remains the remedy (`docs/method/bvar.md`, §7.3).
- **`fit_skewt` gives the same fit, moved or stretched, for percentiles moved or stretched.**
  Its tolerances were absolute. A shape of 3 came out 0, with a residual of 0.118 spreads and
  nothing said, once the percentiles were 3e9 spreads from the origin or their spread was below
  1e-10; at a spread of 1e-9 the search stopped early. It now runs on the percentiles measured
  from the middle one in units of their spread. A single percentile, which has no spread, is
  measured in units of the fixed scale, or of its distance from the fixed location: in units of
  1, a shape of 3 came out 0 at a scale of 1e-11, and a fitted scale of 1e-11 was reported on its
  bound (`docs/method/implementation.md`, §4.2). The residuals, the fitted percentiles and
  `rmse` are those of the distribution returned. They were those of the search, before its
  location and scale were rounded back to the units given: an `rmse` of 1.7e-7 for the 8.5e-7
  of the distribution, with percentiles near 1e10. The `rmse` neither underflows nor overflows
  where the residuals do not: with percentiles in units of 1e-200 it was 0, and in units of
  1e200 `Inf`, which also made `dof_interval` the whole grid.
- **The quantiles of a `PercentileTilt` are no longer infinite next to a finite target.**
  Between two targets the quantile inverted the baseline's probability below the point, which
  next to an upper target far in the tail rounds to 1: `quantile(tilt(Normal(), [0.15, 0.85] =>
  [0.0, 12.0]), prevfloat(0.85))` was `Inf`, and the quantiles before it were up to 0.04 off. In
  the upper half of the baseline the probability above the point is now inverted, counted from
  the upper target, and the outer intervals are treated in the same way: just above 0.15,
  `tilt(Normal(), 0.15 => -12.0)` had its quantile `-Inf`. `cquantile` is computed from the upper
  tail itself; through the quantile at `1 - u`, it lost the last digits of `u` next to a target.
  Sampling inverts the quantile in intervals the baseline rarely visits, and gains the same
  (`docs/method/implementation.md`, §4.3).
- **An `EvaluationDesign` built from masses no longer loses cross moments to underflow or
  overflow, nor its EMR to rounding.** A term of `C` came from the product of two masses, which
  underflowed to zero and was dropped. A component with a mass of 1e-200 where the reference has
  none had an ESS of 1 instead of 0, and Float16 masses of 1/8192, the reference's own, an ESS
  of `Inf` instead of 1. A term whose quotient overflows no longer makes `C` infinite (a mass of
  1e-10 where the reference has 1e-320 gave an ESS of 0 for 1e-300), and weights whose product
  underflows no longer turn an infinite moment into an ESS of `NaN`. The EMR is summed in
  Float64 at least: a Float32 design of a million equal masses had an EMR of 0.50452 for 0.5,
  and the Float16 one above 0.125. `C` itself is still stored in the design's type: an ESS
  below about 1/floatmax of that type, 1.5e-5 in Float16, comes out 0, as the docstring of `ess`
  now says. Designs that `discretize` builds in Float64 change by rounding only: `MonteCarlo`
  gives the reference mass at every draw, and quadrature computes `C` itself
  (`docs/method/implementation.md`, §4.4).
- **`redundant` finds copies in a design of a lower precision.** It computed the EMR of each
  pair in the design's type. In Float16 the product of two masses of 1/8192 rounds to zero:
  two identical columns of them had an EMR of 0 and were not reported, while `emr` gave 0.5 for
  the same masses. Identical random columns had 0.4964 at 1000 nodes, from the rounding of each
  term and of the stored column sums. The EMR of a pair is now computed in Float64 at least,
  from column sums formed in that precision (`docs/method/implementation.md`, §4.3).
- **`synthesis_weights` no longer calls maximum-likelihood weights unique where other weights do
  as well.** It looked for steps that keep the mixture among the free weights only, and a
  component at zero can take weight along such a step: mixtures of two uniforms with 0.1, 0.2
  and 0.9 on the first, against a reference with 0.11, gave `[0.9, 0.1, 0]` with `unique = true`
  and no warning, where `[0.9875, 0, 0.0125]` and every point between do as well. The test now
  includes the components at zero and those tied with the baseline whose multipliers are zero,
  with the signs the constraints allow (`docs/method/implementation.md`, §4.5). Linearly
  dependent components whose weights the constraints still determine are reported unique, and a
  design in a precision below Float64 is judged to the rounding of its masses.
- **A tilt on percentiles of a Student-t or a skew-t has its baseline's moments, however close
  to the edge.** Existence was decided by a numerical test with a margin, which took a tail
  index within 1e-6 of the order for the order itself: `var(tilt(TDist(2.0000005), 0.5 => 0.0))`,
  of a tilt that leaves the distribution unchanged, was `Inf` instead of 4,000,001. It now
  follows from the degrees of freedom of the baseline, also through an affine map
  (`2 * TDist(ν)`, `TDist(ν) + 1`), and so does the rate at which the tail beyond 1e140 is
  added, which was read off the integrand and lost digits near the edge (1e-4 of the variance at
  2 + 1e-10 degrees of freedom). Other baselines, and tilts on scores, are examined numerically
  as before (`docs/method/implementation.md`, §4.3).
- **`RisksAndUncertainty.core_pce_percentiles` refuses inputs that are not quantiles and
  results that are not increasing.** Each pair of percentiles is scaled by its own ratio of
  model distances, and ratios far apart put an outer pair inside an inner one: from increasing
  inputs it returned `[-0.2, -0.9, 0.0, 0.9, 0.2]`, with nothing said. The error names the
  positions where the converted percentiles cross and the ratio of each pair. Inputs that are
  not finite and strictly increasing, and a shift that is not finite, are refused too. The
  conversion is computed in Float64 whatever the type of the inputs (in Int8, 90 + 110
  overflowed, and the conversion of `[90, 100, 110]` by equal model quantiles was refused as
  crossed), and a result that overflows is refused rather than returned as `[NaN, 0.0, NaN]`.
- **The documentation no longer calls the EMR the error rate of the best classifier.** It is
  the expected posterior probability of the wrong density, the error rate of a classifier that
  assigns a draw to each density with its posterior probability, which [P] calls the optimal
  Bayesian classifier. The classifier that picks the more probable density errs less often,
  between half the EMR and the EMR: for `Normal(0, 1)` and `Normal(1, 1)` the EMR is 0.398 and
  the smallest error rate 0.309. Methodology §3.1, the `emr` docstring, the README and the
  site's front page are corrected; the measure and the weights are unchanged.
- **The documentation of `MonteCarlo` says when the error of the EMR falls as 1/√n.** It gave
  the standard deviation of the estimate as infinite for a component with heavier tails than the
  reference. With normalised weights, the default, the estimate lies between 0 and 0.5 on every
  sample; what fails there is the rate 1/√n, which needs a positive effective sample size.
  Without normalisation the estimate is not bounded by 0.5, and a small sample can exceed it:
  two draws below 0.5 give 2/3 for `Uniform(0, 0.5)` against `Uniform(0, 1)`.
- **The documentation of `redundant` says how the constraint on the baseline splits a copy of
  it.** It said that the posterior mode splits the weight of two redundant components evenly,
  and that the maximum-likelihood weights determine only their sum. When the constraint holds
  another component at the baseline's weight, it sets the split between the baseline and a copy
  of it instead. Against the reference `Normal(3, 1)`, with the baseline `Normal()`, a copy of it
  and `Normal(3, 1)`, the posterior mode is `[0.498, 0.003, 0.498]` and the maximum-likelihood
  weights are `[0.5, 0, 0.5]`, unique. The printed summary of such a synthesis says so
  (methodology §6.4).
- **`scripts/replicate_paper.jl` computes sample percentiles as the authors' code does.** The
  recreation of the authors' procedure took the percentiles of the baseline sample, of the
  scenario resamples (from which the backstop is built) and of the synthesis resamples with
  Julia's default convention, type 7 of Hyndman and Fan; MATLAB's `prctile`, which the authors
  call, is type 5. The 15th percentile of `[1, 2, 3, 4]` is 1.45 in the one and 1.1 in the
  other. On 10^6 draws the difference is far below the printed digits.
- **`scripts/replicate_paper.jl` refuses a sample that cannot be tilted to its targets.** An
  interval with a target probability and no draw of the baseline sample had an infinite factor.
  On small samples a scenario row then came out with the baseline's percentiles, an ET% of 0 and
  a weight, or the design refused a reference draw in the interval without naming the cause:
  the December 2018 scenarios met one or the other in most runs at 200 draws or fewer. The error
  names the interval. At the default of a million draws no interval is empty.
- **`plot_synthesis` and `plot_scenarios` draw a synthesis of one variable in a multivariate
  type.** With an `MvNormal` of length one, say, `summary_table` worked, while `plot_synthesis`
  failed with a `MethodError` and `plot_scenarios` refused one variable as not one or two. Each
  distribution is now drawn by its marginal, as the table takes it.
- **A scenario of other variables than its baseline is refused, with one message wherever it is
  passed.** `plot_scenarios` drew a scenario of two variables against a baseline of one by its
  first marginal, dropping the second variable without a word, and stopped in the contours for
  three against two; `synthesize` and `redundant` refused it with a message about the reference.
- **The documents say where the papers, the authors' code and the Federal Reserve documents are
  published.** The sources table of the method (§1) gave paths to local copies. It now links arXiv
  and the FEDS pages for the papers, federalreserve.gov for the Greenbook and the Tealbooks,
  Matteo Luciani's site for the code of [P] and GitHub for that of [P2]. The README and the
  site's front page link the code too, and say that the repository contains none of this
  material.
- **The method measures what the authors' optimiser changes.** It concluded, from weights that
  stay put across sampled runs, that the default tolerances of `fmincon` in the authors' code did
  not matter. On the package's exact designs, `fmincon` called as the authors call it stops
  within 1.5e-3 of the package's weights and below their objective, and no printed number of
  either paper that depends on the weights changes its agreement with the tables (methodology
  §10.5, §13.5).
- **`bvar_draws` and `bvar_forecast` no longer fail after a fit with a hyperparameter on its
  lower bound.** The curvature in such a coordinate is centred one step inside the bound, and
  the step back could round to the number below it, where the posterior is -Inf: the curvature
  had `NaN` in a row and a column and `Inf` on the diagonal, with `converged = true`, and the
  sampler failed with "matrix contains Infs or NaNs" (two of 2,000 simulated pairs of series
  with ψ on its lower bound). The points of the differences are now kept within the bounds, as
  is the start of the chain, whose reflection could round past the upper bound. The marginal
  likelihood no longer underflows for data in units below about 1e-81, and `fit_bvar` refuses
  data without columns with a reason instead of failing inside.
- **Quadrature gives an ESS of 0 for every integral ∫ p_j² / p that diverges in an infinite
  tail.** The tail extension stops where its pieces stop mattering, which for a component
  narrower than the reference in the body and heavier in the tails is before the tails take
  over: `SkewT(0, 0.5, 0, 50)` against a normal reference had an ESS of 0.67, and a part of
  weight 1e-6 with tail index 2 against `TDist(4)` 0.94, both with `converged = true`, for 0.
  Divergence is now decided far out, from the tail indices of Student-t and skew-t densities
  (and of tilts on percentiles and affine maps of them) and otherwise from the integrand at
  1e50 and 1e100 interquartile ranges, where a tail within about 1e-6 of divergence counts as
  divergent. A tail that has stopped falling after 120 doublings but holds less than the
  tolerance was dropped (`TDist(2)` against `TDist(4)` at `rtol = 1e-2`: 0.067); it now flags
  the design unless the integral is found infinite (`docs/method/implementation.md`, §4.4).
- **A scenario of other variables than its baseline is refused when given as a `Scenario`
  too.** `scenario_density` returned a joint distribution in a `Scenario` as it was, and
  `plot_scenarios` drew one of two variables against a baseline of one by its first marginal.
- **The log density of a `GaussianCopulaDistribution` on an end of a bounded support, and at
  an outcome that is not a number.** The normal score is infinite on such an end, and the log
  density was -Inf whatever the dependence: independent uniforms had -Inf on the edges of the
  square, for 0. It is now 0 there, and in general the density of the other variables for a
  variable independent of them. An outcome that is not a number has a log density that is not
  a number, as for `MvNormal`; it was -Inf.
- **The kurtosis of a `SkewT` with very many degrees of freedom.** From the square root of the
  largest number on (1.3e154 in Float64, 1.8e19 in Float32) ν² overflowed and the kurtosis was
  `NaN`; it is now that of the skew-normal.
- **Moments of tilts far from the origin, and on a large scale.** The mean was the expected value
  of y itself, with an error of the tolerance times the distance from 0: a tilt that left
  `Normal(1e11, 1)` unchanged had a mean 1.2e-4 off and a skewness of 3.7e-4. It is now the
  median plus the expected distance from it. A tail that lay beyond 1e140 was skipped whole: the
  mean of a tilt that left `SkewT(0, 1e135, 2, 1.5)` unchanged was 2.6e-4 short. A tilt of a
  Student-t or a skew-t now takes its tail as far as it needs, and for other tilts such a moment
  is refused (`docs/method/implementation.md`, §4.3).
- **`MonteCarlo` designs with a density ratio above e^709.78.** The exponential of the largest
  log ratio overflowed before it was divided by the number of draws: `captured_mass` was `Inf`,
  and without normalisation the weights were refused as overflowing. The ESS of a component
  alone is computed in Float64 at least, as that of a mixture: in Float16 a mass above 256 had
  an ESS of `NaN`, and now has 0, as the same weights given as a vector, its cross moment being
  infinite in that type (the `ess` docstring says so).
- **Inputs refused with a reason:** `RisksAndUncertainty.histogram_percentiles` with edges that
  are not finite (`[NaN, 1.0]` became the percentile values), `synthesize` with two variables
  of one name and no percentiles, and `tilt` on scores with breakpoints that are not finite,
  which were dropped unsaid.
- **The ESS of a design with masses above √floatmax.** The square of the mass overflowed, and
  against an infinite cross moment the ESS was `NaN`: so for a `MonteCarlo` design without
  normalisation and a log density ratio of 712 at one draw. It is now 0 there, and finite where
  the cross moment is. Weights that add up beyond the largest number without overflowing one by
  one (a hundred log ratios of 710) are refused as overflowing weights are; they gave a mass of
  `Inf`.
- **Moments of tilts next to an end where the density is infinite, and on the largest scales.**
  Quadrature in the outcome met the end itself: the mean of a score tilt of `Beta(0.5, 0.5)`
  stopped with a `DomainError`, as did the moments of a tilt of `Beta(0.3, 0.3)` on its median,
  and those of `Beta(2, 0.3)` and `Gamma(0.3) + 1` missed the tolerance. Such an end is now
  integrated in the logarithm of the distance from it. Moments are computed in units of the
  interquartile range: the kurtosis of a tilt that left a skew-t on a scale of 1e100 unchanged
  stopped with a `DomainError`, the fourth power of the distance overflowing. The tail of a
  skew-t on a scale of 1e300 was taken beyond the largest number (a `DomainError`), and on one
  of 1e295 the mean was 2.7e-7 off (`docs/method/implementation.md`, §4.3).
- **`SkewT` with very many degrees of freedom.** For |z| below √(ν / floatmax), ν / z²
  overflowed in the skewing factor of the density and the distribution function, which took the
  factor of z = 0:
  with ν = 1e308 and shape 5 the density at 0.5 was about half what it is, P(Z ≤ -0.5) 0.055 for
  2.7e-4 and the 10% quantile 0.284 for 0.081. Where ν is beyond the rounding error of 1, z²
  and (αz)², the skew-t is now computed as the skew-normal it then equals.
- **Quantiles of `SkewT` at probabilities of a higher precision.** A probability that converts
  to 0 in the type of the parameters had its quantile at ∓1.3e154, the edge of the search, for
  ∓Inf; and the tail above 1 - 1e-20 in `BigFloat` was formed after the conversion, so 0. The
  tail nearer the probability is now formed in its own type and then converted.
- **`bvar_draws` for data in extreme units.** In units of 1e80 the square of a step of the
  differences overflowed and the curvature in ψ, about 1e-321, was 0; in units of 1e-45 the
  slope of the prior of ψ at its bound made the curvature `Inf`; in units of 1e-78, without
  hyperpriors, the second difference itself did. In each case the proposal had infinite or
  zero entries and the sampler failed with "matrix contains Infs or NaNs". The differences are
  now divided by one step at a time, the curvature clamped to the largest number, and the
  proposal factored in units of each hyperparameter's curvature (`docs/method/bvar.md`, §7.3).
- **Divergence of ∫ p_j p_k / p from the tail indices pair by pair.** One component whose
  index the type does not give sent every pair to the numerical test far out, which takes a tail
  within 1e-6 of divergence for a divergent one: next to a normal, `TDist(2.0000001)` against
  `TDist(4)` had an ESS of 0, and 1.2e-6 alone.
- **The distribution function of a tilt next to a target far in the tail.** Above the last
  target it was 1 less the tail above, also where that tail is nearly 1: next to a target at
  1e-12 it fell by 2.2e-5 of itself from the target to the next number, and next to one at 1e-20
  it was 0 (its logarithm -Inf); mirrored for `ccdf` next to a target at `prevfloat(1.0)`, below
  which `cdf` rounded to 1, above its value at the target. Where a tail of an outer interval is
  above one half, the probability is now counted from the target, and the logarithms of
  probabilities above one half are taken as `log1p` of the complement.
- **Inputs refused with a reason, continued:** `synthesis_weights` with an `epsilon` whose
  weights round to 0 in the type of the design (below 1e-44 in Float32, 1e-6 in Float16: a
  weight was 0 and not marked as such); `EvaluationDesign` with negative or `NaN` captured
  masses, masses that add up beyond the largest number, or no nodes; `plot_contours` and
  `plot_scenarios` with no probabilities (Makie's own error before); `tilt` with linearly
  dependent scores whose targets the baseline meets (a tilt was returned for `(0, 0)`); and
  `Scenario` with percentiles that are not strictly increasing in (0, 1) or with breakpoints that
  are not finite, refused before only when the density was built.
- **Distributions 0.25.128 is the lowest version the package accepts.** The bound was 0.25.80.
  Until 0.25.128 Distributions found the quantile of a mixture by a bisection that stopped at a
  width of 3.7e-11, whatever the size of the outcomes. Numbers from 2.6e5 on lie further apart
  than that: with outcomes near a million the quantile was never returned, and with it
  `summary_table`, the display of a synthesis, the range of a plot and `redundant`, whose
  reference is a mixture. With outcomes in units of 1e-12 the bisection stopped before its first
  step: the percentiles of the synthesis came out −0.33, 0.68 and 2.31 of those units for −0.29,
  1.22 and 2.56. The weights, the EMR and the ESS were right in both cases. An installation that
  nothing holds back already has a later version.
- The examples in the docstrings of `SkewT` and `location_shift` take several quantiles with a
  dot, `quantile.(d, [0.10, 0.50, 0.90])`. They passed the vector to `quantile`, a form that
  Distributions deprecates.
- **`synthesize(reference, scenarios)`: a synthesis without a baseline.** For a set of scenarios
  none of which is a central projection, such as the three of the Bank of England's Monetary
  Policy Report of April 2026, to which Bank staff applied the method by removing the constraint
  that the central projection weighs at least as much as every scenario
  ([Brignone et al., 2026](https://www.bankofengland.co.uk/bank-insights/2026/making-scenarios-add-up-spanning-risks-with-scenario-synthesis)).
  The scenarios are distributions, or `Scenario`s that hold one. None is set apart: the weights
  are free of that constraint and the same in whatever order the scenarios are given. They are
  the weights that `modal_baseline = false` and `backstop = false` gave with the first scenario
  in the place of the baseline; what is new is that no scenario is presented as one. What the
  method builds from a baseline is not there: no backstop, and a scenario known by a point
  forecast, percentiles or scores is refused, since it becomes a density only on a baseline.
  The result has `has_baseline == false`, a new field of `SynthesisResult`. Its `tilting_ess`
  is empty, the column of that name in `summary_table` holds `missing`, and the display numbers
  the components from 1 and has no ET% column. `plot_synthesis` draws such a result without a
  baseline, and `plot_scenarios` draws every scenario over the reference (methodology §4.1, an
  own note; "Scenarios without a baseline" in the guide).

## 0.3.1 — 2026-12-07

Corrections: results that were wrong while reported as converged, inputs that failed inside the
package, far tails that lost their accuracy. No number in the tables of either paper changes,
and no function or keyword is renamed or removed. Some inputs whose results were wrong or
meaningless are now refused with a reason, and `synthesize` and `fit_bvar` each warn in a case
that passed in silence: a backstop that copies a scenario, a hyperparameter whose mode is on a
bound.

- **The two-variable grid no longer gives an effective sample size of 0 to every component when
  a marginal of the reference is a mixture, or a tilt that the grid follows far out.** Such
  marginals computed their log tail probabilities as the logarithm of a probability that rounds
  to 0. For a mixture that happens about 8 standard deviations out, which nearly every grid
  reaches. For a tilt of a normal baseline it happens about 38 out, which a component a little
  wider than the reference makes the grid reach. The normal score of the copula was then
  infinite and the density taken as zero. The grid reported convergence, and every component
  and the synthesis got an ESS of 0.
  Tilts now have log tails that do not round, and the copula reaches through mixtures and
  shifted marginals to them. A marginal whose log tails still round is refused with an error.
  `logcdf` and `logccdf` of `PercentileTilt` and `ScoreTilt` are now finite in the far tails.
  No number of either paper changes (methodology §12.4).
- **`fit_bvar` now finds the mode in cases where it used to miss it.** On many random walks it
  stopped on the lower bound of `lambda` and still reported convergence. Where the posterior
  has two modes, it found the one nearer the starting values even when the other was far
  higher. The search now:
  - scales its first step and limits the size of every step;
  - takes a step only if it lowers the objective;
  - also starts from the highest points of a coarse grid.

  On the authors' data the mode does not move, but finding it takes under a second instead of
  a fraction of one (`docs/method/bvar.md`, §7.2).
- **Quadrature no longer loses part of a shifted, scaled or truncated density.** `location_shift`
  returns Distributions' `AffineDistribution` for any baseline other than a skew-t, and
  `truncated` returns a `Truncated`. Quadrature cut such a distribution only at its own
  quantiles, so a narrow part of a shifted mixture could fall inside a wide piece and leave the
  design, with `converged = true`. A part with weight 1e-5 and standard deviation 1e-4 moved the
  EMR by 2e-6; a far part with weight 1e-4 was lost whole. Both wrappers are now cut at the
  points of the distribution inside them. The plots draw the jumps of a shifted tilt as steps at
  the jump, not as slopes.
- **Quadrature at an end of a support where a density is unbounded.** Beta(2, 0.6) and
  Beta(0.5, 0.5) at 1, a gamma with shape below one moved off 0, and a density moved onto 0
  (`Beta(2, 0.8) - 1`) made `discretize` throw. The density at such an end is now taken at the
  nearest number inside the support where it is finite, and 0 outside the support. What lies
  within one unit in the last place of the end cannot be resolved: the design has
  `converged = false` when that changes a finite result by more than the tolerance. The
  two-variable grid now accepts a reference marginal with a finite density at an end of its
  support (`Uniform(0, 1)` against `Beta(2, 0.6)`), and one moved or truncated onto an end
  (`Beta(1, 1) - 1`, `truncated(Normal(); upper = 0)`), which it refused with an error. A
  mixture moved as a whole by `location_shift` is searched part by part, as a mixture is.
- **Quadrature with a far breakpoint or a much wider component.** A piece of the mesh far beyond
  a density could have all its nodes where `∫ p_j²/p` had died out. N(0, 1.41421²) against
  N(0, 1) with breakpoints at ±1e6 had an ESS of 0.264 instead of 0.00449, with
  `converged = true`, and one component's ESS depended on the others in the design. Pieces are
  now graded away from each density. About 1.3e154 standard deviations out the log density of a
  normal or Student-t reference overflows to −∞ while a wider component's is still finite; a
  node there (a breakpoint that far, a component with mass out there) gave an ESS of 0. It is
  now left out of `∫ p_j²/p`, and the design is flagged. In two variables each axis takes only
  the `breakpoints` within its own range; a breakpoint meant for growth made an ESS up to 1.9%
  too large.
- **The two-variable grid at strong correlation.** At correlations of 0.95 to 0.99 the EMR of a
  shifted component was 1–4% too high, with `converged = true`. Each cell is now compared with
  its four quarters and cut until they agree. Nodes are kept or dropped cell by cell, counting
  the misclassification rates a cell holds as well as its masses, so rates of 1e-12 and below,
  between densities far apart, are right too. The joint panel of the second paper does not
  change (to 1e-13), but its design and its synthesis take about two and a half times as long
  (0.31 s instead of 0.13 s for the design). Closer to a correlation of ±1,
  `converged = true` does not bound the error of the whole: shifted across the ridge, a
  misclassification rate is up to 3.5e-8 off at 0.999 and 3.8e-7 at 0.9999 (methodology §12.6).
- **Score tilts find the jumps of their scores, or say that they cannot.** A narrow interval in
  an indicator score could fall between the points where jumps were looked for. The tilt then
  matched its targets but its distribution function did not:
  `tilt(baseline, (y -> 1.62 < y <= 1.72) => 0.15)` gave a `cdf` of 0.72 where it is 0.84, and
  not monotone. Jumps are now looked for at a finer step, again next to each jump found (two
  jumps within one step were seen as one), and between the quantiles of the tilt beyond the
  baseline's. A change of a few units in the last place is rounding, not a jump. **Each piece is
  integrated whole and in eighths, and a disagreement is an error that asks for `breakpoints`**;
  so is a search that still finds jumps after eight passes or a thousand knots. Of 574 test
  intervals, 61 came out wrong without a word before; one does now (narrower than a step and
  starting at a knot). Three jumps within one step that go up, down and up are still not seen
  (implementation §4.3). Smooth scores that level off (tanh, a logistic) no longer get spurious
  knots. **A score computed in `Float32` and returned as a `Float64` is now refused**: its
  steps cannot be told from jumps (0.3.0 built such a tilt in 13–20 s, with 113 knots). `mean`
  of a tilt on `Beta(0.5, 0.5)` no longer stops with a `DomainError`. Some bounded scores on
  `Beta(0.3, 0.3)` and `Beta(2, 0.5)` are refused, and the docstring of `tilt` says so.
- **The far tails of score tilts keep their relative accuracy.** For a normal tilted twenty
  standard deviations, `cdf` at 8 was 5e-15 for 2e-33, and `cquantile` at 1e-11 was 52 for 26.7.
  On a Student-t baseline with three degrees of freedom, `logcdf` was short by a factor e^-7.5
  1e20 scales out and by e^-100 1e60 out, and `quantile` at 1e-200 was −1.1e7 for −4.0e66.
  Towards an end of the support at 0, an exponential baseline had every quantile from 1e-100
  down at 8.3e-28, and a gamma with shape 1/2 tilted to a mean every quantile from 1e-90 down at
  1.1e-42. Against exact answers they all now agree to 1e-9 down to probabilities of 1e-300, or
  to where the quantile is subnormal, and `cdf` no longer underflows where `logcdf` is finite. A
  far quantile takes 0.07–0.3 ms (about 0.04 ms in 0.3.0, and wrong).
- **`tilting_ess` of a score tilt.** It was 0 whenever its quadrature missed its tolerance near
  the edge of where it exists: a log score on a Student-t baseline with five degrees of freedom
  had 0 for 0.037. It is now 0 exactly when `∫ p_j²/p_0` diverges, in a tail or at a finite end
  of the support (a gamma tilted on log y to half its shape or less), and it warns when the
  quadrature misses its tolerance. **An integral below 1, which it cannot be, is an error.**
- Building a score tilt costs more, mostly for the far quantiles of the tilt that are now among
  its knots: 1.8–4.5 ms on a skew-t baseline with 2.05 or three degrees of freedom (1.5–2.8 ms
  before), 0.25–0.8 ms for a mean on a normal baseline (0.2–0.4 ms), 1.2–2.2 ms on the December
  2007 baseline (1.1–1.5 ms), about the same on Student-t and Cauchy baselines.
- **Maximum-likelihood weights (`epsilon = 0`) are now found in cases where the search missed
  them while reporting convergence.**
  - With two nearly identical scenarios the search could leave one at zero and give its weight
    to the other, with `converged = true` and `unique = true`.
  - With a near copy of the baseline, the copy could keep weight while the baseline was tied
    with another scenario: up to 2e-11 below the optimum in log EMR, with weights up to 0.065
    apart. Some such problems instead ran to the limit of iterations.
  - With a scenario 35 to 45 standard deviations from a normal reference, the Hessian of the EMR
    was infinite and the search stopped with wrong weights, (0.5, 0.5, 0) instead of
    (0.641, 0.359, 0) in one case, and a warning. With a near copy of such a scenario added, the
    search ended with `converged = false`, a residual of NaN and wrong weights.

  The posterior-mode weights (the default) do not change, and no number of either paper changes.
  Between scenarios about 1e-5 apart or closer, how the weight is split is still not determined;
  `redundant` lists such pairs. With the modal constraint, near copies of two scenarios 1e-3 to
  4e-2 apart can still stop the search up to 3.3e-8 short of the optimum in log EMR, with weights
  up to 0.19 off and `converged = true`, as in 0.3.0; the posterior mode with `epsilon = 1e-15`
  is then higher (implementation §4.5).
- **`plot_contours` no longer draws a region of highest density wrong.** A range that cut a
  region was drawn with a level too low: on the default range, from the 1st to the 99th
  percentile of each variable, the region of 95 percent of a normal distribution held 95.65
  percent. The default range is now widened where a region goes beyond it, with as many more
  points as it is wider, up to ten times its width and 2000 points; a region that goes further
  is refused (the region of 99 percent with tails as heavy as a Cauchy distribution's). The grid
  has a point on each side of every jump of a marginal, where an even grid took the density at a
  node for a cell across the jump: with the credit crunch as a marginal the region of 99.9
  percent held 99.0 percent. A region that covers fewer than 1000 cells gets more points, up to
  2000 in each direction: a normal twenty times narrower than another drawn with it held 88.4
  percent for 90. **A range given in `limits` that cuts a region is now an error, and so is a
  grid too coarse for a density**: one whose cells add up to more than the whole distribution,
  or to less than its range holds, or on which a region still covers fewer than 1000 cells. The
  same holds for the two-variable panels of `plot_synthesis` and `plot_scenarios`. With the
  default probabilities (0.5, 0.9) the figures of the documentation do not change; the regions
  of 5 percent in `scripts/risks_figures.jl` are drawn on about 900 points instead of 300.
- **`fit_skewt` reaches the optimum when the shape ends on its bound.** With the shape at −30 or
  30 the search stopped short of the best degrees of freedom, once with `converged = true` and a
  residual 17 percent too high. A slow search at one point of the profile over the degrees of
  freedom, far from the optimum, marked the whole fit as not converged; `converged` is now that
  of the search that gives the result. On noisy percentiles fits are two to three times faster.
  The fits of the case studies move by less than 1e-7 of their values (implementation §4.2).
- **`fit_bvar` says when the mode of a hyperparameter is on a bound of its range, and
  `bvar_draws` samples such a posterior.** This happens when the posterior rises up to an end of
  the range: `alpha` at 5 with `estimate_alpha = true`, `mu` at 50 on white noise with flat
  hyperpriors, `psi` with data in units far from those its prior assumes. The mode used to be
  reported just inside the bound, with `converged = true` and no message, and its curvature was
  rounding noise: chains of `alpha` had effective sample sizes of 13 to 183 in 5,000 draws, `mu`
  on white noise accepted 2 percent of its proposals, and with `psi` on its bound `bvar_draws`
  threw an `ArgumentError`. `fit_bvar` now puts such a hyperparameter on the bound and names it in a
  warning. Its curvature is by one-sided differences, and no less than the square of the slope
  with which the posterior falls from the bound; no standard deviation of the proposal is above a
  quarter of the range of its hyperparameter. Fits with every mode inside its range, among them
  the run of the second paper, get the same curvature as before unless a `psi` is below about
  1e-3, where the difference step is now finer; with `estimate_alpha = true`
  the limit on the proposal usually binds for `alpha` (`docs/method/bvar.md`, §7.2, §7.3).
- **A skew-t with `Float32` parameters now works throughout.** Its `quantile`, `cquantile` and
  `median` threw a `MethodError`, and so did everything that needs them: `location_shift` of a
  skewed one, draws from a copula with such a marginal, and `synthesize` with such a reference.
  `tilt` and `synthesize` with such a baseline failed too. A function of the outcome is now
  computed in the type of the parameters widened to that of its argument when that is `Float32`
  or `Float64`; at `Float64` points a `SkewT{Float32}` gives exactly what the same parameters give
  as `Float64`. At `Float32` points the distribution function and the quantiles are computed in
  `Float64` and rounded once: in `Float32` they were off by up to 7e-3 near the location of a
  strongly skewed skew-t, as in 0.3.0. `SkewT(ξ, ω, α)` with `Float32` arguments is a
  `SkewT{Float32}`. `Float64` parameters at a `BigFloat` point still give a `Float64`, as before.
- `quantile` and `cquantile` of `SkewT` are finite wherever the quantile is. They were `-Inf` at
  the smallest positive probability, `nextfloat(0.0)`, and for quantiles beyond about 9e307. For
  `ν < 1` far quantiles were wrong: `p = 1e-100` with `ν = 0.5` gave −9.5e153 for every `α`,
  where the quantile is −1.0e199 for `α = 0`. No other `Float64` result changes, to the last bit.
- **Inputs that failed inside the package now work, or are refused with a reason.**
  - A number on one side of a percentile pair and a vector on the other is one percentile:
    `tilt(b, [0.5] => 1.0)`, `Scenario(name; percentiles = 0.5 => [1.0])`, and a single
    number as `probs` of `synthesize`, `backstop` and `fit_skewt`. They gave a `MethodError`.
  - `synthesize` takes a backstop given as a distribution without scenarios, which it refused,
    and `variables` as symbols or as one string, which gave a `MethodError`. Two percentile
    columns with the same name, from repeated `probs` or `variables`, are refused at once. The
    synthesis used to be computed, and then the table and the display of the result threw.
  - `redundant(baseline, scenarios)` takes `method`, so it works on draws for three or more
    variables. It always used quadrature, which is for one or two.
  - `MonteCarlo` in one variable refuses components that are not continuous univariate
    distributions. They gave a `MethodError` or a `DomainError`. Quadrature on a
    `GaussianCopulaDistribution` of one variable says to pass its marginal. It said "for 1 use
    `MonteCarlo`".
  - `fit_skewt` holds a parameter whose lower and upper bounds are equal at that value, as
    `fixed` does; it threw. With only the median of a symmetric skew-t at a given location, it
    says that the percentiles do not determine the scale. It said that no positive scale fits.
  - A percentile tilt whose baseline gives an interval a positive mass too small to scale
    (below about 1e-308, 38 standard deviations out on a normal) is refused. The tilt was built
    with an infinite scale, and its density, distribution function and draws were infinite or
    NaN.
  - `ess` is 0 for a component with no mass on the design: on draws not normalised, or for a
    mass below about 1e-154. It was NaN.
  - `fit_bvar` refuses an infinite `constant_variance` and positions in `stationary` that are not
    whole numbers, and takes a single position. These failed later, with errors that did not
    say why. `bvar_draws` checks its arguments before it makes the arrays for the draws: a
    negative number gave "invalid Array dimensions".
  - `RisksAndUncertainty.histogram_percentiles` gives an empty bin between two others one
    percentile, at the middle of its edges. Both edges were kept with the same probability, and
    `fit_skewt` refused them.
  - `plot_synthesis` of two variables with one range as `limits` says that it needs one range
    for each variable.
- `synthesis_weights` on a design in `Float32` solves in `Float64` and rounds the weights back.
  In `Float32` the search ran to `maxiter` without converging, because its stopping tests are
  below what a `Float32` resolves, and its weights were up to 4e-4 off.
- `redundant`: the documentation now says what `atol` means for two tilted scenarios. It said
  that `1e-6` flags medians about 0.004 baseline standard deviations apart and that `1e-3` is
  about the authors' rule, which holds for a scenario against its baseline and for shifts. Two
  tilts on the median jump at their medians, and the EMR between them falls linearly with the
  distance: on the December 2007 baseline, medians at −0.35 and −0.345 give 7.6e-4.
  Methodology §6.4 gives it in closed form, (6.9).
- The README and the home page no longer say that the quick start gives Table 4 to the last
  digit it prints. It gives 67 of its 74 numbers to the printed digit, 6 within one unit of the
  last digit, and one, the backstop's IS%, 1.3 units away. Methodology §10.5 gives these counts
  for each panel and lists the twelve numbers of the paper that are further away.
- **The lowest versions of the dependencies that the package accepts are now ones it works
  with**: QuadGK 2.9.4, Distributions 0.25.80 and SpecialFunctions 2.1.4. The bounds allowed:
  - QuadGK 2.0.0 and 2.0.1. There a score tilt that does not exist threw a `MethodError`
    instead of saying why (`tilt(TDist(1.5), identity => 0.5)`). So did one far from its
    baseline that does exist (`tilt(Normal(), identity => 30.0)`).
  - QuadGK before 2.9.4. There a score tilt of a baseline whose density is infinite at an end
    of its support, such as a beta with a shape below 1, was refused as if it did not exist.
  - Distributions before 0.25.80. There a reflected distribution (`-d`) threw a `DomainError`.
    The package handles reflected distributions, and its tests use them.
  - Distributions before 0.25.57 and SpecialFunctions before 2.1.4, which cannot be installed
    together with the other dependencies.
- `SkewT` prints as `SkewT(ξ, ω, α, ν)` whatever the version of Distributions. Before 0.25.133
  Distributions printed it as `SkewT{Float64}(ξ=…, ω=…, α=…, ν=…)`. The display of a fit, of a
  synthesis and of a copula did the same, unlike the README.
- A quadrature design no longer repeats a node. For about two skew-t references in three, the
  quantile at 1/2 and the median computed from the upper tail differ by a few units in the last
  place. The nodes of the piece between them then rounded onto the same few numbers. Such nodes
  are now one node, with their masses added. Results change only by rounding.
- For contributors: the `docs` environment, for the site and the figure scripts, declares that
  it needs Julia 1.11, and the README says so. It said that development needs Julia 1.10. On
  1.10 that environment cannot be instantiated: it finds the package through `[sources]`, which
  1.10 does not read. Even with the package added to it by hand, the site does not build on
  1.10.
- For contributors: test discovery is limited to `test/` by a root `JuliaTestItems.toml`, so
  that a worktree of the repository under `.claude/` does not put its tests in place of ours.
  The test environment needs TestItemRunner 1.3.
- `scripts/risks_figures.jl` now draws the synthesis with the maximum-likelihood weights, as
  the second paper's Figures 4, 6 and 9 do. It drew the posterior mode, which the paper's
  tables report. Against the Tealbook reference of 2018 the synthesis is now the baseline, as
  in the published Figure 6.
- Documentation: the reasons given for two inputs of the second paper were wrong. Neither is
  where a search by the authors stopped. The Tealbook reference's degrees of freedom, 30.8, are
  printed in the paper, while the authors' code refits at 30. For inflation the code fits
  them freely and stops near 31.2; the package uses 30. Both inputs stay, and no number
  changes. With the code's values the count of numbers matched would be 85/10/5 instead of
  80/12/8 (methodology §13.2, §13.3, §13.5).
- **The skew-t is accurate for large degrees of freedom, in its light tail and next to its
  location.**
  - Its density and its moments subtracted nearly equal log-gamma values. At ν = 1e14 the density
    integrated to 1.18. At 1e15 the mean was 1.42 instead of 0.564 and the variance −1.02.
    They now use the log of a beta function, which has no such difference.
  - `logcdf` and `logccdf` were −∞ on the light side where the value is finite:
    `logcdf(SkewT(0, 1, 5), -8)` is −842.17. So was `logpdf` for large ν with a large shape, and
    with it the `logpdf` of a copula with such a marginal. The distribution function is now
    integrated relative to the peak of its integrand.
  - The distribution function was flat within about 5e-8 of the location, and a quantile near
    the probability of the location stopped at the edge of that flat stretch (2.05e-8 for
    2.7e-10). Next to the location it is now the probability there less the integral of the
    density.
  - `pdf` and `logpdf` at a `BigFloat` point now work. Only `quantile` and `cquantile` with a
    finite ν still need StatsFuns, which has no `BigFloat` methods from version 2 on.

  The distribution function costs about 40% more (5.6 µs instead of 4.1), the density about 15%
  more. No number of either paper changes.
- **Score tilts that exist are no longer refused, and a refusal gives the right reason.**
  - Bounded scores on a baseline with very heavy tails (`tilt(TDist(0.5), tanh => 0.3)`), and
    `log(1 + y²)` on TDist(5) near the end of its domain, were refused with "no finite variance".
    Quadrature had missed its tolerance on the tails, which are now integrated in the logarithm
    of the distance.
  - Indicators of events the baseline makes unlikely, tilted to probabilities far from theirs,
    were refused: `P(y > 4) = 0.8` and `P(y > 8) = 0.01` on a normal baseline, and
    `P(y < -1) = 0.9` on the December 2007 one ("at the edge", "constant"). A step went too far,
    and the variance of the score cancelled to a negative number. Steps are now limited and must
    achieve part of the fall that their model predicts, and the variance is computed again about
    the mean when it cancels. The tilting vectors match the closed forms to 1e-9.
  - Quadrature that misses its tolerance is no longer reported as an integral that is infinite,
    and the reverse. A target at the edge of what a score can take is refused when the score
    would vary under the tilt by less than a millionth of its standard deviation under the
    baseline; the message now says "or too close to it to compute", and methodology §6.3 gives
    the threshold. An indicator of probability 1/2 can be tilted to 2.6e-13, not to 2.4e-13.
  - Jumps between the outermost knots and a finite end of the support are now looked for, and
    a stretch next to such an end that the baseline makes very unlikely can be tilted:
    `P(y > 1 - 1e-9) = 0.01` on Beta(0.5, 2), which gives that stretch 4e-19, and
    `P(y > 1 - 1e-12) = 0.1` on a uniform baseline, both refused before. The effective sample
    size of the second left out what lies beyond the jump.

  A solution is polished by one more Newton step, and the tilting vector is closer to exact:
  a tilt a hundred times narrower than its normal baseline has its distribution function seven
  standard deviations out to 6e-12 instead of 8.5e-10. Building a tilt costs about what it did.
  A tilt built inside the integrand of a quadrature (`quadgk(y -> pdf(tilt(...), y), ...)`) no
  longer spends half a minute or more in type inference on its first call.
- **The effective sample size by quadrature, when a tail decides it.** The tails were extended
  until two pieces in a row added less than the tolerance, and the rest was dropped. For a tail
  that falls slowly that rest is many times the last piece, and `∫ p_j²/p` was off by up to
  about eleven times the tolerance. The rest is now added as a geometric series; on three pairs
  with heavy tails the ESS is within the tolerance at every `rtol` from 1e-3 to 1e-8.
- **The two-variable grid reports convergence on an exact design.** It dropped the outermost
  pieces of each axis that held nothing and then tested whether the outermost pieces left held
  a share of a mass; they did, and `converged` was false. One piece is now kept beyond those
  that hold something.
- **`synthesis_weights` refuses an `epsilon` between 0 and 1e-150.** The weights such an
  `epsilon` keeps positive are of its order, and below about 1e-161 their squares underflowed:
  a weight shrank a hundredfold a step until the search ended with NaN.
  `epsilon = 0` gives the maximum-likelihood weights.
- **`GaussianCopulaDistribution` refuses a correlation matrix that is singular or nearly so**:
  one whose smallest eigenvalue is below 1e-10, in two variables a correlation beyond
  ±(1 − 1e-10). Ninety of two hundred random singular 3×3 matrices were accepted, as their
  Cholesky factorisation succeeded on rounding, and the densities that followed were meaningless.
- **`synthesize` warns when the backstop is one of the scenarios again.** A scenario tilted on
  its median, or on a band at the 15th and 85th percentiles, is the tilt of the baseline to its
  own three percentiles, and so is the backstop built from it alone (or from three scenarios
  whose middle one is also the widest). The mixture then held the same density twice, each copy
  capped by the baseline's weight but not their sum, and a weight on the backstop said nothing
  about the scenarios. The backstop is kept, and the warning names the scenario it copies
  (methodology §7).
- **`fit_skewt` puts the shape on its bound when the bound fits as well.** Next to ±30 the
  objective can be flat to rounding, and the search stopped at −29.999998 with `at_bound`
  empty. **`dof_interval` no longer collapses when the best fit misses the tolerance**: it held
  the degrees of freedom whose residual is within `tolerance`, so a best fit outside it gave its
  own alone, (50, 50) for the Tealbook reference of December 2018, which read as sharp
  identification of a flat profile. It now holds those within `tolerance` of the best fit in that case, (20, 50)
  there; where the best fit is within the tolerance nothing changes.
- **The two-variable grid accepts a coarse `rtol`.** It required every mass to be 1 within 1e-6
  whatever `rtol` was, and flagged designs at `rtol = 1e-4` whose masses were 4e-6 off. The
  limit is now the larger of 1e-6 and ten times `rtol`.
- **The test suite refuses a selection that runs nothing.** `TI_TAGS` naming a tag no test item
  has (a typo) and filters that match no item now stop the run with an error, which lists the
  tags; before, the run passed with no tests.
- **Documentation.** Among the corrections: the effective sample size by quadrature when
  `∫ p_j²/p` diverges at a finite end of the support has three outcomes, which the `ess`
  docstring now lists, with the advice to check `converged`; the EMR of a design is accurate to
  `rtol` in absolute terms, not relative to itself; the error of `MonteCarlo`'s EMR grows as a
  component's effective sample size falls; `Quadrature` covers two variables on a copula too;
  the example of `tilt` gives the numbers the code gives; the display formulas (3.2)–(3.4) of
  the methodology page, which the site showed as code, and five sentences that it split at an
  opening formula, are fixed, and the build now stops on the first kind; the methodology lists
  more quirks of the authors' code (the regions of [P2]'s joint figures hold their probability
  of the plotting box only, the redundancy rules of both papers, the skew-normal branch, the
  copula's far tails, the conditional forecast with several draws); bvar.md corrects what it
  said of the authors' sampler, normalising constant and normal equations, and the numbers of
  its §12.1 and §12.3, where the correlation of growth with core PCE inflation is now compared
  over nine runs of the authors' script: the package's is 0.9 standard errors from theirs, not
  two, as four runs had suggested. On the site, every page but the first named as its canonical
  address one that does not exist (`…/ScenarioSynthesis.jl/api/`); it now names its page in
  `/stable/`. A legend no longer covers a curve on the page of the second paper.

## 0.3.0 — 2026-12-03

The vector autoregression with which the second paper prepares its inputs. Nothing computed by
0.2.1 changes.

- **A Bayesian vector autoregression.** The second paper takes the correlation of its copula and
  the quantiles for its conversion of CPI into core PCE inflation from a large vector
  autoregression with the priors of Giannone, Lenza and Primiceri (2015). That model is now in
  the package: `fit_bvar` finds the mode of the hyperparameters of the Minnesota,
  sum-of-coefficients and single-unit-root priors, `bvar_draws` samples them and the
  coefficients, and `bvar_forecast` simulates the model forward. The package ships no data for
  it; the inputs of the second paper stay as numbers.
- **Conditional forecasts.** `bvar_forecast(...; condition = weights => target)` restricts a
  linear combination of the path, which may reach back into the sample: to a number, to one
  number a draw, or to a distribution, each draw then keeping its rank. The last is how the
  second paper converts two forecast distributions for growth in annual averages into
  distributions for growth over four quarters.
- The two histograms that conversion starts from, `RisksAndUncertainty.dec2007.annual_average`,
  and `RisksAndUncertainty.histogram_percentiles`, which puts a histogram in the form
  `fit_skewt` takes.
- Run on the authors' data, which are not in the package, the model gives numbers close to
  those the paper uses and not the same: the comparison is in `docs/method/bvar.md`, §12. The
  inputs of `RisksAndUncertainty` are the authors', as before.

## 0.2.1 — 2026-12-03

No change to the package or to any result.

- One rule now counts how close the published numbers of both papers are to the exact ones: the
  distance between the published number and the exact value before rounding, at most half a
  unit of the last printed digit, at most one unit, or more. The second paper had been counted
  after rounding. By the common rule its 100 numbers are 80 to the printed digit, 12 within one
  unit and 8 further away, where 0.2.0 said 80, 17 and 3; the first paper stays at 226, 26 and
  12 of 264. Both replication scripts print the count, and a test pins each.

## 0.2.0 — 2026-12-02

The method of the authors' second paper, Adrian, Giannone, Luciani and West (2026), *Risks and
Uncertainty in Monetary Policy*, next to that of the first. Nothing computed by 0.1.1 changes.

- **Scenarios by location shift.** `Scenario(name; median = m, method = :shift)` is the baseline
  moved to the forecast, with its width and tails; the default remains the tilt.
  `location_shift(baseline, m)` gives the density itself.
- **Several variables.** `GaussianCopulaDistribution(marginals, correlation)` builds a joint
  distribution from a density for each variable and a Gaussian copula. `synthesize`, `emr`,
  `ess`, `discretize`, `backstop` and `redundant` take joint distributions; a scenario is then a
  forecast for each variable, `Scenario(name; median = [m1, m2], method = :shift)`. The keyword
  `variables` of `synthesize` names them, and `summary_table` has percentile columns for each.
- **Evaluation.** `MonteCarlo` works for joint distributions of any number of variables.
  `Quadrature`, the default, is exact for two.
- **`residual_divergence`**: how far the synthesis stays from the reference, 0.5 minus its
  misclassification rate.
- **Plots.** `plot_contours` and `plot_contours!` draw the regions of highest density of
  distributions of two variables; `plot_synthesis` and `plot_scenarios` take a synthesis of two
  variables.
- **The second paper's case study.** Its inputs are in `ScenarioSynthesis.RisksAndUncertainty`,
  with the conversion of CPI into core PCE percentiles, `core_pce_percentiles`. Its tables are
  reproduced: December 2007 against the Blackbook and the Survey of Professional Forecasters,
  December 2018 for growth against two references and for growth and inflation jointly. A page
  of the documentation goes through them, and two scripts in `scripts/` compare the published
  tables with exact and simulated computations and redraw Figures 3 to 9.
- The distribution function and the quantiles of `SkewT` are several times faster. Results are
  unchanged.
- `SynthesisResult` has a new field, `variables`, and its `reference` and `densities` can be
  joint distributions.

Known limits:

- A joint density cannot be tilted: with several variables a scenario is a shift or a density
  of its own.
- Deterministic evaluation of several variables is for two, and for distributions built with
  `GaussianCopulaDistribution`; otherwise use `MonteCarlo`.

## 0.1.1 — 2026-12-02

No change to the code or to any result.

- Documentation: a page that applies the method to the November 2019 Tealbook, which the paper
  does not cover, from the inputs to a scenario of one's own.
- The Outlook-at-Risk percentiles shipped in `ScenarioSynthesis.Tealbook` have been checked
  against the series the New York Fed publishes. No number changed.

## 0.1.0 — 2026-12-02

First release. The method of Adrian, Giannone, Luciani and West (2025), *Scenario Synthesis and
Macroeconomic Risk*, for one outcome variable, from published percentiles to the result table and
its plots.

- **Synthesis.** `synthesize` takes a reference density, a baseline and a list of scenarios and
  returns the weights (maximum likelihood and posterior mode), the concordance of each component
  with the reference and the measure of how incomplete the scenario set is. `summary_table` gives
  the table as columns, `mixture` the synthesis as a distribution.
- **Scenarios.** A `Scenario` is a full density, a point forecast taken as the median, a set of
  percentiles, a mean, a probability or any other expected value. Those that are not densities
  become one by entropic tilting of the baseline (`tilt`, `scenario_density`). `backstop` builds
  the wide synthetic scenario of the paper; `redundant` lists scenarios that cannot be told apart.
- **Distributions.** `SkewT`, the Azzalini–Capitanio skew-t, and `fit_skewt`, its fit to a few
  percentiles. Tilted densities are distributions too, with `pdf`, `cdf`, `quantile`, `rand` and
  moments.
- **Concordance and weights.** `emr`, `ess`, `discretize`, `synthesis_weights`, by deterministic
  quadrature (the default) or on draws from the reference (`MonteCarlo`, the paper's method).
- **Plots**, with a Makie backend loaded: `plot_synthesis`, `plot_scenarios`, `plot_densities`,
  `plot_cdfs`.
- **The paper's case study.** Its inputs are in `ScenarioSynthesis.Tealbook`. Tables 3 to 6 are
  reproduced from them, and `scripts/` redraws Figures 1 to 5 and compares the published tables
  with exact and simulated computations.

Known limits:

- One outcome variable. Several at once are not implemented.
- A tilt on a mean exists only for a baseline with light tails; on Student-t tails it is refused,
  with an explanation.
- The effective sample sizes of the paper's Table 5 are not matched: the published Monte Carlo
  estimate overstates them (methodology, §10.5).
