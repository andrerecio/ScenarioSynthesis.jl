# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

`ScenarioSynthesis.jl` is a Julia library implementing the Scenario Synthesis of Adrian, Giannone,
Luciani and West: given a reference predictive density, a baseline forecast and a set of
alternative scenarios, find the mixture weights that make the scenario mixture best match the
reference, with concordance measured by the expected misclassification rate (EMR).

It implements **two papers** by those authors (the author's decision of 2 December 2026; before
it the second was explicitly not a source):

- **[P]** *Scenario Synthesis and Macroeconomic Risk* (arXiv:2505.05193; FEDS 2025-036):
  scenarios by entropic tilting of the baseline, a backstop, one variable. Methodology §2–§11.
- **[P2]** *Risks and Uncertainty in Monetary Policy* (arXiv:2606.16708; FEDS 2026-061):
  scenarios as the baseline moved to a point forecast, no backstop, and growth and inflation
  jointly through a Gaussian copula. Methodology §12–§14.

The two share the mixture, the EMR and the weights. Keep them apart everywhere else: a default,
an input or a table of one is never taken from the other, and each has its own data module.

**Status: versions 0.1.0, 0.1.1, 0.2.0, 0.2.1, 0.3.0 and 0.3.1 are released (tags `v0.1.0` to `v0.3.1`);
between releases `main` is `0.4.0-DEV`. Milestones M1–M8 and M10–M14 of the first fourteen (M9,
tilting a joint density, is not started), and the four of the vector autoregression, M15–M18,
two of them matching the authors' code on the authors' data but not the results they saved (below)
— the method of [P] runs end to end in one dimension, from published percentiles to the result
table and its plots, by quadrature or on draws, and reproduces the paper's Tables 3–6 and Figures
1–5; the method of [P2] runs end to end in one and two variables and reproduces its three result
tables. [P] is in every release, [P2] since 0.2.0, the vector autoregression since 0.3.0.**
Implemented:

- `SkewT` (`src/distributions/skewt.jl`; `test/test_skewt.jl`) and its fit to percentiles,
  `fit_skewt` → `SkewTFit` (`src/distributions/quantile_fit.jl`; `test/test_fit.jl`);
- entropic tilting on percentiles, `tilt` → `PercentileTilt`, `tilting_ess`
  (`src/distributions/tilted.jl`), `Scenario`, `scenario_density`, `backstop`
  (`src/scenarios/scenario.jl`; `test/test_tilting.jl`);
- entropic tilting on general scores (a mean, a probability, any expected value),
  `tilt(baseline, score => target)` → `ScoreTilt` (`src/distributions/score_tilt.jl`),
  `Scenario(name; mean)` and `Scenario(name; score, target)`, and the diagnostic for scenarios
  that cannot be told apart, `redundant` (`src/scenarios/redundancy.jl`; both in
  `test/test_scores.jl`);
- moments of the tilted distributions, `mean`, `var`, `std`, `skewness`, `kurtosis`
  (`src/distributions/moments.jl`; `test/test_moments.jl`);
- the evaluation layer, `EvaluationDesign`, `discretize` with `Quadrature` (deterministic, the
  default) or `MonteCarlo` (draws from the reference, the paper's method), `emr`, `ess`,
  `captured_mass` (`src/evaluation/`; `test/test_evaluation.jl`, `test/test_montecarlo.jl`);
- the weight optimiser, `synthesis_weights` → `SynthesisWeights`, `default_epsilon`
  (`src/optimize/`; `test/test_weights.jl`);
- the front end, `synthesize` → `SynthesisResult`, `summary_table`, `mixture` (`src/synthesis.jl`),
  and the case-study inputs `ScenarioSynthesis.Tealbook` (`src/data/tealbook.jl`), with the
  replication of the paper's Tables 4, 5 and 6 from the raw percentiles in
  `test/test_synthesis.jl`;
- `scripts/replicate_paper.jl`: the paper's tables next to three computations of them — exact,
  on draws, and by the authors' own sampling procedure (`authors_procedure`) repeated several
  times. Not part of the package; a test loads it and runs it on a small sample;
- plots, `plot_synthesis`, `plot_scenarios`, `plot_densities`, `plot_cdfs` and the last two
  with `!`: declared and documented in `src/plots.jl`, with methods in the Makie extension
  `ext/ScenarioSynthesisMakieExt.jl` (`test/test_plots.jl`); `scripts/paper_figures.jl` redraws
  the paper's Figures 1–5 with them;
- the documentation site (`docs/make.jl`, `docs/src/`) and CI (`.github/workflows/CI.yml`:
  tests on Julia 1.10 and the current release, docs build, deployment to `gh-pages` from
  `main` and from tags). The site is live: `https://andrerecio.github.io/ScenarioSynthesis.jl/`
  with `/stable/`, `/dev/` and one folder a release (`/v0.3.1/`); GitHub redirects that address to the author's own
  domain, so a link check sees a 301 first;
- `docs/src/tealbook_2019.md`: the method on the November 2019 Tealbook, which the paper does
  not cover. The page reads its results in words (which scenarios are tied with the baseline,
  what the backstop gets, what a recession scenario adds), and every such statement is pinned
  by the test item "Synthesis: December 2019, what the documentation says"
  (`test/test_synthesis.jl`). Change the two together;
- for [P2]: scenarios by location shift, `location_shift` and `Scenario(name; median, method =
  :shift)` (`src/distributions/copula.jl`, `src/scenarios/scenario.jl`; `test/test_shift.jl`);
  joint distributions `GaussianCopulaDistribution(marginals, correlation)`
  (`src/distributions/copula.jl`; `test/test_copula.jl`); the evaluators for joint
  distributions — `MonteCarlo` in any number of variables (`src/evaluation/montecarlo.jl`),
  `Quadrature` on a grid for two (`src/evaluation/grid.jl`); `synthesize`, `summary_table`,
  `backstop`, `redundant`, `emr`, `ess` for joint distributions; `residual_divergence`;
  `plot_contours`, `plot_contours!` and the two-variable forms of `plot_synthesis` and
  `plot_scenarios`; the inputs `ScenarioSynthesis.RisksAndUncertainty`
  (`src/data/risks_and_uncertainty.jl`) with `core_pce_percentiles`; the replication of the
  three result tables of [P2], five panels with one reference each, in `test/test_risks.jl`;
  the page `docs/src/risks_and_uncertainty.md`;
- `scripts/replicate_risks.jl` prints those tables next to the exact computation and to the
  paper's own, on draws from the reference, repeated; `scripts/risks_figures.jl` redraws its
  Figures 3–9, with the synthesis at the maximum-likelihood weights as the published figures
  have it (the paper's tables report the posterior mode; methodology §14 item 13). Neither is
  part of the package; a test loads each and runs it.

- the vector autoregression behind the inputs of [P2] (the author's decision of 3 December 2026;
  until then out of scope), in the package since 0.3.0: `fit_bvar` → `BVARFit`, `bvar_draws` →
  `BVARDraws`, `bvar_forecast` (`src/bvar/bvar.jl`; `test/test_bvar.jl`, on simulated data
  only). Its specification is a document of its own, `docs/method/bvar.md`, cited in the code
  as "bvar §n": the priors of Giannone, Lenza and Primiceri (2015) [GLP], the settings of the
  authors' run, the comparison with their results, and milestones M15–M18. M15 (model, priors,
  marginal likelihood, mode) and M16 (sampler, draws, simulation) are done; M17 (the objects of
  [P2] for December 2018) has been run locally and agrees with the authors' saved results only
  in part (below); M18: conditional forecasts, `bvar_forecast(...; condition = weights =>
  target)`, are done, and the conversion of the references of December 2007 that uses them has
  been run locally and agrees with the saved references in shape, not in location (below). In
  both cases the authors' own code, run locally, gives the package's numbers (bvar §12.3). The
  histograms the conversion starts from are
  `RisksAndUncertainty.dec2007.annual_average`, with `histogram_percentiles`
  (`test/test_risks.jl`).

Not yet: tilting a joint density on percentiles of its variables (M9), on hold by the author's
decision of 3 December 2026: do not start it unasked. The milestone table in `docs/method/implementation.md` is the
source of truth for what is done, and `CHANGELOG.md` for what each release contains.

## Commands

```bash
julia --project=. -e 'using Pkg; Pkg.test()'                 # whole suite
TI_TAGS=evaluation julia --project=. -e 'using Pkg; Pkg.test()'   # items with a tag (comma-separated list; tags so far: core, aqua, skewt, fit, tilting, scores, evaluation, montecarlo, weights, synthesis, replication, plots, moments, shift, copula, joint, risks, bvar)
TI_NAME=Aqua julia --project=. -e 'using Pkg; Pkg.test()'    # items whose name contains the text
julia --project=. scripts/replicate_paper.jl [draws] [runs]  # the paper's tables four ways; 10^6 and 8 by default, about two minutes
julia --project=. scripts/replicate_risks.jl [draws] [runs]  # the second paper's tables three ways; 10^6 and 4 by default, about ten minutes
julia --project=docs -e 'using Pkg; Pkg.instantiate()'       # once: the environment with Documenter and CairoMakie
julia --project=docs docs/make.jl                            # the documentation site into docs/build; runs every example
julia --project=docs scripts/paper_figures.jl [dir] [format] # the paper's figures; ./figures and png by default
julia --project=docs scripts/risks_figures.jl [dir] [format] # the second paper's Figures 3–9, as risks_figureN
julia +1.10 --project=. -e 'using Pkg; Pkg.test()'           # the oldest supported Julia (juliaup channel 1.10); see below
```

Tests are `@testitem`s (TestItems + TestItemRunner) in `test/test_*.jl`; `test/runtests.jl` applies the
`TI_TAGS` / `TI_NAME` filters, and stops with an error when `TI_TAGS` names a tag no item has
or nothing matches (a typo used to pass with no tests run). `JuliaTestItems.toml`, at the root, restricts discovery to `test/`:
the runner reads every test snippet and module it finds before it filters the items, so without
it those of a worktree under `.claude/` would replace ours (same names). It needs TestItemRunner
1.3, where the worktree's own copy of the file cannot widen it; a test item runs a mock package
through it. There is no formatter config.

CI (`.github/workflows/CI.yml`) runs the suite on Julia 1.10 and the current release and builds
the documentation on every pull request; on `main` it deploys the site to `gh-pages`, and on a
tag the pages of that version (`/stable/`, `/vX.Y.Z/`). The run on the current release measures
coverage of `src/` and `ext/` and uploads it to Codecov (the secret `CODECOV_TOKEN`); a failed
upload does not fail the run. `CompatHelper.yml` opens a pull request
when a dependency leaves the bounds of a `Project.toml` (root, `test`, `docs`); CI does not start
on those by itself: close and reopen one.

Releases: between releases `main` carries the next version with `-DEV` (`0.4.0-DEV`). A release
is a pull request that sets the version in `Project.toml`, dates the entry in `CHANGELOG.md` and
updates the pinned install command in the README; then a signed tag `vX.Y.Z` on the merge
commit, pushed, and a GitHub release with the changelog entry as notes. Released so far: 0.1.0, 0.1.1,
0.2.0, 0.2.1, 0.3.0, 0.3.1. After a release a second pull request puts the development version on `main`: the next
minor one after a minor release, the one `main` carried before after a patch release.
The package is not in Julia's General registry, by the author's decision (2 December 2026): do
not propose registering it or add TagBot; it is installed from its URL.

To run the suite on 1.10 locally, do it in a copy of the tree without `Manifest.toml` (the one
in the working directory is written by the current Julia and is not committed):
`git ls-files -co --exclude-standard -z | rsync -a --from0 --files-from=- . <copy>`.
The `docs` environment needs 1.11 (`julia = "1.11"` there). 1.10 does not read its `[sources]`
("expected package `ScenarioSynthesis` to be registered"). Even with the package developed
into it, the site does not build on 1.10: the Markdown parser of 1.10 reads `[P] (…)` in the
methodology as a link.

A Kaimon MCP session can be used for Julia work (`start_session` on this project, then `ex`). The
shell command guard on this machine has blocked long inline `julia - <<EOF` and `python3 - <<EOF`
scripts (short ones pass) and redirects to `$TMPDIR`; prefer Kaimon for exploratory
numerics, the file-editing tools for edits, and literal scratch paths for temporary files. It
also refuses to delete a branch (`git branch -d`) and to write inside `.git/`: leave those to
the author. After a
source edit Revise can lag one evaluation behind: if a Kaimon cell reports stale behaviour or a
missing new name, run it again before debugging.

## Where the specification lives

- `docs/method/methodology.md` — **authoritative spec.** Formula-level description of the method, all
  input numbers, the published tables to replicate, and the list of discrepancies between the paper
  and the MATLAB code. Implement from this; if code and spec disagree, fix one of them deliberately.
  Statements marked *(own derivation)* / *(own note)* / *(own check)* are not in the paper.
  §2–§11 are [P]; §12 (shift, copula, residual divergence, the grid evaluator), §13 (inputs and
  tables) and §14 (discrepancies) are [P2]; §15 the references. Comments in the code cite these
  numbers: renumbering a section means changing them.
- `docs/method/bvar.md` — the specification of the vector autoregression, with its own section
  numbers ("bvar §n" in the code), its milestones M15–M18 and, in §12.1, what the package gives
  on the authors' data.
- `docs/method/implementation.md` — component inventory, planned API, numerical methods, dependency
  list, test strategy, milestones M1–M18 and open questions. Follow the milestone order; update the
  document when a decision changes.

## Reference material (local only)

`docs/reference/` is gitignored, read-only and never committed.

- `paper/arXiv-2505.05193v1/ScenarioSynthesis2025.tex` — **the paper** (LaTeX source).
- `code/AGLW_ReplicationFiles/` — the authors' MATLAB replication files and the FEDS PDF of the same
  paper.
- `tealbook/` — the three Federal Reserve documents the inputs come from (Dec 2007 Greenbook Part 1,
  Dec 2018 Tealbook A, Nov 2019 Tealbook A). The input numbers in the spec have been checked against
  them. `pdftotext -layout -f N -l N file.pdf -` extracts a page as text (poppler is installed; PDF
  page = printed page + 3 for the two Tealbooks). The Outlook-at-Risk percentiles have no local
  copy: they were checked on 2 December 2026 against the file behind the New York Fed's
  interactive page (`oar-growth-time.csv`, one row a month; methodology §10.2).
- `paper/feds2026033/` — Herbst, Konzem and Scofield (2026), *Alternative Scenarios at the Federal
  Reserve from 1968 to 2020* (FEDS 2026-033). Background on the scenarios (history, models used, a
  six-category taxonomy, scenario deviations from the baseline); it contains no method for this
  package and the folder holds no dataset, only the PDF and its HTML version.
- `paper/arXiv-2606.16708v1/AGLW_RisksAndUncertaintyInMonetaryPolicy_WP.tex` — **the second
  paper**, [P2] (LaTeX source). A source for methodology §12–§14 only; §2–§11 follow [P].
- `code/RiskAndUncertaintyInMonetaryPolicy/` — the authors' replication package for [P2]
  ([M2]: `AGLW_Univariate2007.m`, `AGLW_Univariate_v1.m`, `AGLW_Multiivariate_v1.m`,
  `AGLW_LargeBVAR.m`, `functions/`, `LargeBVAR/results/*.mat`). Licensed **CC BY-ND 4.0**
  (NoDerivatives): read it for input numbers and compare outputs, adapt no code from it. Some
  inputs exist only in its `.mat` files (the 2007 reference parameters, the model quantiles for
  the CPI conversion, the copula correlation); they were read once with MAT.jl in a scratch
  environment, which is not a dependency of anything here.

`replication/`, at the root, is local too, and is **not** ignored: it shows as untracked and must
stay that way (stage files by name, never `git add -A`). It holds a Typst document that sets
every table and figure of the two papers next to the package's, and in a third part the vector
autoregression on the authors' data next to the results they saved (`replication.typ`, built with
`julia --project=docs replication/make.jl` for the first two parts,
`julia --project=docs replication/bvar/make.jl` for the third, and then
`typst compile --root . replication/replication.typ`). It embeds the papers' own figures from
`docs/reference/`, and its third part holds numbers computed from commercial data, which is why
it cannot be committed as it is. For the document to name a released version while `main` is on
`-DEV`, run the two scripts with the docs project of an export of the tree at the tag
(`git archive`), not of the working directory.

Implement from the papers' formulas as written in `methodology.md`. The MATLAB code is a source of
input numbers (`auxfiles/AGLW_SelectRBS.m`) and a black box for comparing outputs — do not port it
line by line. Its known quirks are listed in methodology §11, those of [M2] in §14.

## Architecture of the method

1. Densities: reference `p`, baseline `p_0`, alternative scenarios `p_j`, optional synthetic backstop;
   mixture `f(y|α) = Σ α_j p_j`.
2. Scenarios given only as a point forecast (taken as the median) or a few percentiles become
   densities by **entropic tilting** of the baseline. For percentile regions the tilt has a closed
   form: the baseline rescaled piecewise so that each region carries its target probability.
3. The **backstop** is a tilt of the baseline to (median of the scenario P50s, min of their P15s, max
   of their P85s). For a single median tilt (or three whose middle one is the widest) it is that
   scenario again; `synthesize` keeps it and warns (`_warn_copied_backstop`: identical columns
   of the design), as the author decided on 7 December 2026, and methodology §7 says why.
4. Concordance: `π(α) = ∫ f p / (f + p) ∈ (0, 0.5]` (EMR), plus importance-sampling ESS;
   `100 − ESS` of the synthesis is the scenario-set incompleteness measure.
5. Weights: maximise `log π(α) + ε Σ log α_j` on the simplex, with `α_0 ≥ α_j` in all published
   results. `ε = 0` gives the maximum-likelihood weights (sparse), `ε = 0.005 / K` the posterior mode,
   `K` = number of mixture components. The problem is strictly concave with analytic gradient and
   Hessian.
6. Everything depends on the densities only through component masses at a set of nodes, so one
   internal "evaluation design" serves both evaluators: deterministic quadrature (1-D) and Monte Carlo
   importance sampling from the reference (any dimension; the paper's method).
7. In [P2], step 2 is a **location shift** instead: the scenario is the baseline with its median
   moved to the forecast (`method = :shift`; the default stays `:tilt`), the baseline is symmetric
   (`fit_skewt(target; fixed = (location = forecast, shape = 0, dof = 50))`), and step 3 is left
   out (`backstop = false`). For two variables every density is a `GaussianCopulaDistribution`:
   skew-t marginals, one correlation shared by reference, baseline and scenarios; a scenario moves
   each marginal. The design is then built on a product grid (exact) or on draws.

Facts that are easy to get wrong:

- The last two columns of the paper's result tables are the maximum-likelihood and posterior-mode
  weights; the note under Table 4 ("with and without the backstop") is stale.
- Dec 2007 scenario medians are unrounded half-year averages (0.95, −0.35, 1.55), not the one-decimal
  values printed in the tables.
- Skew-t fits: never test against published fitted parameters to several decimals; the tests
  assert agreement to the printed decimal and a residual no worse than the published parameters'.
  The degrees of freedom are well identified for the Outlook-at-Risk references (two-decimal
  percentiles, ν̂ ≈ 3.0–3.4) and weakly for the Tealbook reference (one decimal, ends at the bound
  50). Near zero the shape is weakly identified too; `fit_skewt` returns exactly 0 when that fits
  as well, and the bound ±30 when the search stops next to it and the bound fits as well (it
  stopped at −29.999998 with `at_bound` empty). `dof_interval` holds the degrees of freedom
  within `tolerance`, or within `tolerance` of the best fit when the best misses it: with the
  first rule alone the Tealbook reference of 2018 had (50, 50), now (20, 50).
- `fit_skewt` names its parameters in ASCII (`location`, `scale`, `shape`, `dof`) and returns a
  `SkewTFit`; the distribution is `.distribution`. Its search (`_levenberg_marquardt`) holds a
  variable on a bound whose gradient points outward and solves the step for the other, and
  corrects the length of an accepted step by a parabola; `converged` is that of the final search
  only. Do not go back to clamping the full step (with the shape at ±30 it stopped short, once
  with a residual 17% too high) or drop the correction (Gauss–Newton's step in the shape is
  twice too long where residuals are large).
- The skew-t distribution function (`_loglower` in `skewt.jl`) is (5.4) with u = cot φ, its
  integrand divided by its peak and integrated in units of the scale on which it falls there
  (`_loglower_tail`): in φ the peak underflowed (`logcdf(SkewT(0, 1, 5), -8)` was −Inf, not
  −842.17) or fell between nodes. Within 1e-5/(1 + |α|) of the location it is F(0) less the
  integral of the density (`_loglower_near`): the integral missed the change of its integrand
  there and the c.d.f. was flat within 5e-8. The Student-t log density and b_ν use `logbeta`,
  not differences of `loggamma` (the density integrated to 1.18 at ν = 1e14). Below −600, and
  for types StatsFuns lacks, the Student-t log c.d.f. is `_student_logcdf`, which the density
  calls through `_STUDENT_LOGCDF`, a `Ref{Any}`: called directly, the quadrature it holds made
  inference give up, and every QuadGK integral of a skew-t density had return type `Any` (the
  `@inferred` tests fail in a fresh process, not in a warm session).
- `SkewT` computes in its parameter type widened to its argument's only when the result is
  `Float32` or `Float64` (`_evaltype`, `_standardised`); otherwise in the parameter type, with
  `(x − ξ)/ω` or the probability rounded to it. StatsFuns has its Student-t functions for those
  two types only. At `Float64` points a `SkewT{Float32}` is the `Float64` distribution bit for
  bit, which is what makes its tilts and syntheses work. In the quantile solver keep literals in
  the parameter type (`one(T) / 2`): a `Float64` `1 / 2` turned `Float32` quantiles into
  `Float64` ones. StatsFuns' `Float32` `tdistinvcdf` is −Inf from p = 1e-20 at ν = 1, so the
  bracket is widened from its finite end (`_widen_and_solve`) with the ends stopped at
  `floatmax`; bisection from `-floatmax(Float64)` would need more than its 200 iterations.
- Entropic tilting of an unbounded score (a mean) does not exist for a Student-t-type baseline.
  `tilt` refuses it with an explanation; there is deliberately no option to force it. The check
  is on the tail of the integrand (`_integrable_end` in `score_tilt.jl`), not on whether a
  quadrature returns a number: for a small tilting vector the divergence is too far out to see.
- Redundant scenarios are reported as a diagnostic, never dropped automatically. The measure is
  the EMR between two components, and the default `atol = 1e-6` means "the same density". It is
  quadratic near 0.5 only for a scenario against its baseline and for shifts; there `1e-3` is
  about the authors' rule (forecasts within 0.1). Two tilts on the median jump at their medians
  and are linear in the distance, (6.9): −0.35 and −0.345 on the 2007 baseline give 7.6e-4
  (pinned in `test/test_scores.jl`), 1.5 and 1.6 in 2018 give 5.6e-3.
- `tilt` picks its method by the left-hand side of the pair: numbers give a `PercentileTilt`
  (closed form), functions a `ScoreTilt` (Newton on quadrature). Scores are stored as
  `Vector{Any}` so that a new anonymous function compiles nothing anew; keep it that way.
- Adaptive quadrature does not see a jump that falls between its nodes. `ScoreTilt` locates the
  jumps of its scores itself (`_jumps`) and makes them knots; a tilt on an indicator had its
  median wrong by 2e-4 before that. Each gap between knots is searched in 64 steps, and the
  search is repeated next to the jumps it found (`_find_jumps!`, at most eight passes): one pass
  finds only one step of a staircase of two jumps in one step, and nothing else shows the miss
  (the masses agree, the distribution function is wrong by 4e-4). A change of up to eight units
  in the last place, in the precision the score returns, is rounding, not a jump
  (`_JUMP_ROUNDING`): tanh, logistics and Φ level off in single ulps. So is a step at most
  `_JUMP_SLOPE = 16` times the change over the `_JUMP_NEIGHBOURS = 8` numbers on either side: a
  smooth score of a quantised argument (log y next to 1, log(y − 1e5)) steps at every number,
  and without that rule each step was a jump and the passes made 840,328 knots for log y on
  Beta(0.8, 0.8). The passes stop at `_JUMP_PASSES = 8` or `_JUMP_KNOTS = 1000` knots added,
  and a search still finding jumps then is an error asking for `breakpoints`: never stop
  silently (a crowding staircase was left 5e-5 wrong). Once the tilt is solved, the gaps its
  own quantiles add beyond the baseline's knots are searched too (`_find_jumps_beyond!`), and
  the tilt solved again if a jump is found there. A score computed in `Float32` and returned
  as `Float64` is refused at the limit of the passes; that is intended. Three jumps in one step
  that go up, down and up are still not seen (implementation §4.3).
  `_tabulate` integrates each piece whole and in eighths and refuses the tilt
  when they disagree; do not drop that check to save time, it turns a missed interval into an
  error. It skips pieces narrower than 512 ulps and pieces that end where the baseline density
  is infinite (Beta(1/2, 1/2) at 1). Kinks are not looked for, and an interval narrower than a
  step that starts at a knot can still be missed: both need `breakpoints`.
- A `ScoreTilt` can have a tilting ESS of exactly 0 and still be a proper density (a gamma or
  Laplace baseline tilted far enough): the square of the density ratio is not integrable.
  `tilting_ess` is 0 exactly when `_integrable_end` (in a tail) or `_integrable_bound` (at a
  finite end: a gamma tilted on log y to half its shape or less) says the integral diverges. The
  integral is taken in a log-stretched variable beyond the outer knots and in the logarithm of
  the distance from a finite end, relative to the largest value met (`_log_stretched_integral`).
  The existence test at a finite end is on the scale of the end, not of 0 (a bounded baseline
  far from 0 had an ESS of 0 for every tilt). Closer to the end than the stretch, a power of the
  distance is assumed only where the integrand is unbounded; where it stays bounded
  (`_bounded_towards`) that piece is integrated in the outcome (a power law was 9% short for a
  truncated normal of width 0.001 at 1e5), cut at the knots the stretch leaves out and tested
  from the last of them: tested from the stretch's edge, the jump of y > 1 − 1e-12 on a uniform
  looked unbounded and the mass beyond it was lost.
  A missed tolerance warns; an integral of 0, NaN or below 1 is an error, never an ESS of 0 or
  1. The quadrature evaluator's `ess` gives a huge finite cross moment in the finite-end case
  instead (below): the two differ on purpose.
- The knots of a `ScoreTilt` include quantiles of the tilt itself (`_unresolved_quantiles`), not
  only of the baseline. Beyond the outermost knot towards an infinite end, `cdf`, `ccdf` and
  their logarithms come from `_log_tail`, relative to the density at the point, whatever the
  size of the probability; far quantiles are searched on the logarithm of a distance (to a
  finite end, or from inside the outer knot), not on y (`_tail_point`). A quadrature from −∞ in
  the outcome lost e^-100 at 1e60 on a Student-t with three degrees of freedom, and quantiles of
  an exponential stopped at 4e-132. Test far tails against exact answers, not against the
  tilt's own inverse: a tanh tilt is the baseline times a constant beyond |y| = 20, and a tilt
  of an exponential or a gamma on y is an exponential or a gamma. Those far quantiles make a
  score tilt on a skew-t baseline with few degrees of freedom 1.5–2 times as costly to build as
  in 0.3.0 (implementation §4.3).
- The shell guard also blocks long heredocs that append Julia code to a file; write test files
  with the file tool.
- Plots: Makie is a weak dependency. Everything that can be tested without it (where a curve is
  evaluated, the range) is in `src/plots.jl`; the extension only draws. A new distribution type
  with jumps needs a `_jump_points` method there, or its jumps are drawn as slopes. The ends of
  a bounded support are deliberately not jump points: `pdf(Gamma(0.5), nextfloat(0.0))` is
  about 1e161 and would set the scale of the plot. The wrappers of Distributions look inside
  (below); a jump of the inner distribution mapped by `μ + σv` can miss the wrapper's jump by an
  ulp, because the wrapper evaluates at a rounded `(x − μ)/σ`, so `_mapped_jump` moves it onto
  the jump.
- `mean`, `var`, `skewness`, `kurtosis` of `PercentileTilt` and `ScoreTilt` are computed by
  quadrature (`src/distributions/moments.jl`; `test/test_moments.jl`), with the conventions of
  the Student-t of Distributions.jl, whatever the baseline, when a moment does not exist (`NaN`;
  `Inf` for a variance with a finite mean and for a kurtosis with a finite variance). Three
  things there are not optional: the tails are integrated in the logarithm of the outcome (in
  the outcome itself the variance of a Student-t
  with 2.05 degrees of freedom came out 16% low); density times power is formed in logs (the
  density underflows long before the product does); and what lies beyond 1e140 is added from the
  rate of decay there (densities square the outcome, so they return zero beyond 1e154 — 70% of
  the variance at 2.001 degrees of freedom). Existence is decided by a tail test with a margin,
  as for the tilt itself, not by whether the quadrature returns a number.
- A tilt on the median moves the mean much less than the median: "Credit crunch" has median
  −0.35 and mean 0.29. Do not describe a scenario's point forecast as its mean.
- A `ScoreTilt` cannot start from a baseline under which its score has no variance (`y²` on a
  Cauchy), even where the tilted density would exist: the Newton search starts at no tilt.
- The search for a `ScoreTilt`'s τ (`_solve_tilt`, `_tilt_integrals`; implementation §4.3):
  - `_tilt_integrals` returns a `status`: `:infinite` only when a stretched tail does not fall
    where it is cut, `:inaccurate` when quadrature misses its tolerance. The refusals differ
    ("infinite", "no finite variance" against "could not compute"); do not merge them again,
    that refused tilts that exist (L6 of the review).
  - Between the knots the integrals are in the outcome, not in QuadGK's own map of an infinite
    interval: that map is not scaled, and the knots of TDist(0.5) at ±1e20 went to its ends.
    Beyond the outermost knot they are in u, scaled by the last gap between knots
    (`_side_width`), not by the span of the knots: with a breakpoint at 1e6 the other tail fell
    before every node of the first piece. Terms are formed in logarithms; a score that is not
    finite where the weight is 0 adds 0 (y⁴ overflows far out).
  - The covariance is computed again about the mean when it has cancelled (variance below a
    thousandth of the second moment about the target), held to 1e-3 of itself: it only steers.
  - Steps are cut to a reach of τ's(y) over the knots, the middles of the gaps (an indicator
    of the last 1e-9 below 1 is 0 at every knot) and one span beyond them, which grows
    fourfold when a cut step is taken whole, and halved until K falls by a tenth of the
    quadratic model. A fixed reach made tilts far narrower than their baseline (y² to 1e-3)
    run out of iterations; the old Armijo test with 1e-4 let a step overshoot into saturation.
  - The edge threshold (a millionth of the score's standard deviation under the baseline) is
    checked at a solution, or twice running with the deviation not growing: once may be an
    overshoot. Methodology §6.3 gives the threshold; tests pin 2.6e-13 against 2.4e-13.
  - A solution gets one more Newton step, kept if it lowers the residual (`_polish`).
  - `_score_tilt` builds through `_BUILD_SCORE_TILT`, a `Ref{Any}`, so that inference stops
    there: a tilt built inside the integrand of a `quadgk` had its own nested quadratures
    inferred again with the types widened for the recursion, and a test item spent four minutes
    in inference (half a minute before the stretched tails added more of them).
  - Jumps are searched up to a finite end of the support, not beyond the outermost knot towards
    an infinite one: the search reaches a tilt on a far event without it, and a search out to a
    tail of 1e-300 refused `floor` on Gamma(2, 1) for its thousand steps.
- The methodology page of the site is `docs/method/methodology.md`, converted by
  `docs/make.jl` at build time (`docs/src/methodology.md` is generated and ignored). Keep its
  display formulas between double dollar signs on lines of their own (a formula on the line of
  its dollar signs showed as inline code, "math\pi_{pf}=…", and now stops the build), its
  tables free of blank lines between rows, and its section links in GitHub's anchor form; a
  link to a section that does not exist stops the build. Inline math that opens a paragraph or
  a list item is a display formula to Julia's Markdown, which splits the sentence: `make.jl`
  writes it as ``` ``x`` ``` on those lines only (the built page has as many math blocks as the
  text has `$$` pairs). `[text](@ref)` to a heading that occurs on two pages (Plots,
  Scenarios) fails: link to the file instead.
- In an `@example` block of the docs a figure is shown by ending the block with it; the
  examples run at every build, so keep them fast (no `MonteCarlo(10^6)`).
- `cdf(TDist(ν), x)` from Distributions/StatsFuns loses relative accuracy in far tails (about
  eps·x²/ν). Do not use it as a reference in tail tests; `SkewT(0, 1, 0, ν)` is accurate there.
- How close the replication is: of the 264 numbers printed in the paper's Tables 4–6, the exact
  computation gives 226 to the printed digit, 26 within one unit of the last digit and 12 further
  away (ten of them effective sample sizes relative to the reference, six of those in Table 5).
  All twelve are within the sampling error of the authors' procedure (methodology §10.5). A
  change that moves these counts has changed a result; the test of
  `scripts/replicate_paper.jl` pins them. The README and `docs/src/index.md` give the counts of
  the Dec-2007 panel of Table 4 (67/6/1), and that test checks the two pages against them:
  change the three together.
- The tables of the replication scripts hold NaN by design (blank cells), and `A != B` is true
  for two identical such tables. Compare them with `!isequal`, or only on cells never NaN.
- One rule counts closeness for both papers (`agreement`, the same function in the two
  replication scripts; the author's decision of 3 December 2026): the distance between the
  published number and the *unrounded* exact value, in units of the last printed digit — at most
  half a unit, at most one, more. Do not compare after rounding: 33.16 rounds to 33.2 but is 1.4
  units from a published 33.3, and the second paper was counted that way until then (80/17/3).
- ESS is `(mass'α)² / (α' C α)` from the design's cross-moment matrix `C = ∫ p_j p_k / p`, not a sum
  over nodes: the integrand of `C` can peak where the densities underflow, so it is accumulated in
  logs over a wider range than the stored nodes. `C[j, j] = Inf` (ESS exactly 0) is a legitimate
  result for a component heavier-tailed than the reference.
- The IS% column of the paper's Table 5 (Tealbook reference) is not a target for quadrature: the
  published Monte Carlo ESS is biased upwards there (baseline: 77.7 published, 67.8 exact with the
  fitted densities, mostly 74–80 and as low as 60 from the paper's estimator on the same
  densities, which has a long lower tail; methodology §10.5).
  EMR and weights of that table are targets and agree. That ESS is also very sensitive to the
  reference scale (49% at 1.10, 82% at 1.20), which is why one-decimal parameters give 40–50%.
- The weight optimiser is an active-set Newton method, not the barrier method first planned. Three
  of its rules exist because of failures found by testing (implementation §4.5): the relative step
  tolerance, taking unmeasurably short steps on trust, and requiring a measurable gain before
  releasing a weight from zero. Do not simplify them away; the adversarial cases are in
  `test/test_weights.jl`. Near copies make the objective so flat that a wrong configuration can
  have every multiplier within 1e-9. The solver then tries two more moves, each only where both
  the quadratic model and the objective find a measurable gain: releasing a tie
  (`_flat_untie`, `_flat_release`) and moving weight from one component alone to another
  (`_flat_move!`). A release must be predicted for the step `_nudge!` actually tries, and a
  refused release must not reset the count of blind steps (it did, and the search cycled to
  maxiter). In `_newton_direction` the step of the block with the largest terms comes from the
  sum constraint: for a component of curvature 1e-211 the direct difference had the wrong sign.
  Every weight a step sends to zero joins the zero set, not only the one that stopped the step
  (a far component's near copy, free at zero with an unbounded curvature, made the direction
  NaN), and the gain predicted for releasing a tie leaves out the components that do not move
  (`_quadratic`: infinity times a zero step is NaN). Between two components about 1e-5 apart
  (L1) or closer, how the weight is split is not identified: a copy can hold 0.06 of it at a
  cost below what is measurable. With `epsilon = 0` and the modal constraint, near copies of two
  components 1e-3 to 4e-2 apart can stop the search up to 3.3e-8 short in log π with
  `converged` true, as in 0.3.0: a configuration that only moves on both pairs at once. Not
  fixed on purpose (implementation §4.5); compare with the posterior mode at `epsilon = 1e-15`.
- In `_emr_derivatives!`, where `β_i + F_i` is below `sqrt(floatmin)`, the Hessian term is formed
  as `2 v_j v_k` with `v = (b / s) m / sqrt(s)`. Do not fold it back into `w2 = 2 w1 / s`: for a
  component about 38 sd out in a normal reference `s` is subnormal and `w2` overflows (the
  Hessian had −Inf and NaN, and the weights came out wrong). Above the threshold the arithmetic
  is the old one, kept for speed.
- The keyword is ASCII `epsilon`, on purpose: `\epsilon` in the Julia REPL gives `ϵ`, not `ε`.
  A positive `epsilon` below 1e-150 (`_epsilon_floor`) is refused: the weights it keeps positive
  are of its order and their squares underflow (below about 1e-161 the search ended in NaN).
- `≈` on vectors compares the Euclidean norm of the difference, and on Julia 1.13 ignores the
  `norm` keyword. Tests that mean "each element within tol" use an explicit helper (`within`).
- The replication tests build the densities from the raw percentiles with `fit_skewt`
  (`fitted_reference`, `fitted_baseline` in `test/test_synthesis.jl`). The distributions in
  `Tealbook.*.published` carry the paper's one-decimal parameters and do **not** reproduce the
  tables (the Dec-2007 baseline scale is 1.146, printed as 1.1; effective sample sizes come out a
  point or two low). Use them only to compare with Table 3.
- An `EvaluationDesign` has two mass vectors: `mass`, the column sums of `M` (what the ESS formula
  uses), and `captured`, the mass found on the nodes before any normalisation (what
  `captured_mass` returns). They differ only for `MonteCarlo` with `normalize = true`, where
  `mass` is 1 by construction.
- `MonteCarlo` holds its random number generator and advances it: the same object gives a new
  sample at every `discretize`. Tests build it with a fresh `StableRNG` each time.
- The Monte Carlo evaluator with the package's exact tilts is far less noisy than the published
  tables (weights within 0.001 of quadrature at 2×10⁵ draws). The noise in the paper comes from
  the authors' procedure — tilts estimated on a baseline sample, percentiles by resampling —
  which exists only in `scripts/replicate_paper.jl`, on purpose: do not move it into
  `synthesize`. With indicator scores its twenty Newton steps equal a closed form, which the
  script uses. For [P2] there is no such procedure to imitate: its densities are in closed form
  and its computation is the Monte Carlo evaluator itself, which is what
  `scripts/replicate_risks.jl` repeats.
- The scripts need `Printf` and `Random` in `test/Project.toml` because tests include them; they
  must stay loadable into a bare module (no top-level side effects beyond the `main()` guard).
- Sample estimates of the ESS look fine when they are wrong: a component heavier-tailed than
  the reference, or with mass outside its support, gives a plausible number. The tests in
  `test/test_montecarlo.jl` ("what a sample cannot see") pin these cases; they are documented
  pitfalls, not bugs to fix in the evaluator.
- When `∫ p_j²/p` diverges at a finite end of the support quadrature does not see it, and gives
  one of three: an ESS of exactly 0 when the first pass already overflows (Gamma(0.7, 1.5)
  against LogNormal(0, 0.6)); a huge finite cross moment, ESS about 1e-283, with
  `converged = true`; or, for a small power or a logarithm, a plausible-looking ESS with
  `converged = false` (Uniform(0, 1) against Beta(2, 2): 0.061; Beta(0.5, 2) against a normal:
  0.004). Only divergence in an infinite tail is detected as such. The `ess` docstring lists
  the three; keep it in step.
- A new distribution type with jumps or a nested baseline needs a `_mesh_points!` method in
  `src/evaluation/quadrature.jl` (see the one for `PercentileTilt`), or quadrature will find the
  jumps the slow way. `location_shift` of anything but a skew-t returns Distributions'
  `AffineDistribution`, and `truncated` a `Truncated`: both have `_mesh_points!` and
  `_jump_points` methods that look through to the distribution inside (without them a narrow
  part of a shifted mixture lost its mass with `converged = true`). A new wrapper type needs the
  same two methods.
- `AffineDistribution` evaluates its base at a rounded `(x − μ)/σ` and does not check its own
  support. Next to a moved end where the base is unbounded, `logpdf` is `+Inf` on a whole run of
  numbers, outside the support too (Beta(2, 0.5) − 1: from −5.6e-17 to 1.1e-16). `_finite_near`
  gives a node outside `[minimum(d), maximum(d)]` density 0 and searches only towards the
  inside, doubling and then bisecting, for the first number where the density is finite. Do not
  go back to doubling on both sides (it steps over the support), and do not clamp nodes into
  their piece and drop pieces with no number inside (that lost 1.7e-8 of the mass of
  Beta(2, 0.6)). What lies within one unit in the last place of such an end cannot be resolved.
  A mixture is searched part by part, and so is a mixture inside an `AffineDistribution` (what
  `location_shift` makes of one), each part moved: searched as one distribution, a node just
  outside a moved part got the density inside it.
- When halving gives up (depth 40, a piece with no number inside, the piece limit) the quadrature
  records which integrals disagree, and `_settle!` decides `converged` at the end: a `∫ p_j²/p`
  that came out infinite does not count. A density taken further than the next number from its
  node (`_Panel.near`) clears `converged` at once; it is the only signal for a moved end where
  numbers are dense.
- Exported names avoid `density` (Makie and StatsPlots export it): `scenario_density`. Inside
  `synthesize` the keyword `backstop` hides the function `backstop`; the body calls
  `_build_backstop`.
- A compound `@test a ≈ b atol = t && c ≈ d atol = t` is not valid; one comparison per `@test`.
- In the quadrature evaluator the rounding-noise floor applies to the `C` integrals only. Any
  change to the refinement test must keep the captured masses at 1 to the tolerance for densities
  of very different widths (`test/test_evaluation.jl`).
- Quadrature extends each tail by doubling pieces until two in a row add less than rtol, and
  then adds the rest of `∫ p_j²/p` as a geometric series of the last two (`_rest_negligible`,
  `_add_rest!`); without it a slowly falling tail left C about 11 rtol short.
- Quadrature grades its mesh (`_grade!`, `_tail_width`): beyond the 1e-11 quantiles of each
  density no piece is more than `_GRADE = 16` times as wide as its distance from them plus an
  eighth of their range. A far breakpoint or a much wider component used to leave a piece whose
  nodes all lay beyond where `∫ p_j²/p` had died out (ESS 0.264 instead of 0.00449, converged).
  Do not remove it; a factor of 8 was as accurate but changed a design of [P]. Score tilts grade
  their knots the same way. The log density of a normal, Student-t or skew-t is −Inf beyond about
  1.3e154 standard deviations (the outcome is squared) while a slightly wider component's is
  still finite: `_grade!` places no point there. A node counts as such an overflow
  (`_overflowed`) when it is in `insupport(reference, x)`, more than `_OVERFLOW_IQRS = 1e50`
  interquartile ranges from the reference's median, and a component's log density there is
  finite. Every component is left out of `∫ p_j²/p` at that node (the true log p is unknown:
  about −711 for a Student-t with ν = 1 at 1.5e154), not of the masses, and the design is
  flagged unless each such component's integral is infinite anyway (`_left_out!`, `_settle!`).
  Do not go back to "strictly inside the reference's range": a mixture with a gap between its
  parts was flagged though every number was exact. Nor to leaving out only components whose
  density is 0 there: 1.3 t(0.8) against t(1) had an ESS of 0 instead of 0.9016.

And for the second paper:

- [P2]'s text says `ε = 0.05`; its tables and code use `0.005 / K`, the package's default. With
  0.05 no weight could be below 0.037 and the tables have 0.009 (a test pins this). Do not
  "correct" the default from the text.
- The inputs of `RisksAndUncertainty` reproduce the tables only as the tests use them: the 2007
  references at the precision of [M2] (the printed one-decimal parameters in `.published` do
  not); the Tealbook reference of 2018 fitted with `dof = 30.8`; the inflation reference fitted
  to the *converted* percentiles (`core_pce_percentiles`) with `dof = 30`. The parameters
  printed in [P2]'s figure for inflation, (0.9, 1.4, 1.0, 30), are the fit of the unconverted
  CPI percentiles and do not give the table.
- Neither degrees of freedom is where a search of the authors stopped (methodology §13.2,
  §13.3, §14 item 4). 30.8 is only printed in [P2]: the shipped code runs to the bound and
  refits at 30. For inflation the shipped joint script fits freely and stops at 31.24. Both
  inputs stay as they are (the author's decision of 5 December 2026). With the code's values
  the count below would be 85/10/5: changing them changes results, it does not fix anything.
- The December 2007 scenario sets differ: [P2] keeps "More room to grow" and drops "With better
  export performance", [P] the reverse (same forecast, 1.9, so the same density). `Tealbook` and
  `RisksAndUncertainty` each follow their paper; do not merge them.
- How close the replication of [P2] is: of the 100 numbers in the five panels of its three
  result tables, 80 to the printed digit, 12 within one unit, 8 further away: five against the
  Tealbook reference of 2018 (effective sample sizes 62.8/62.9, 33.1/33.3, 39.7/39.9, 88.2/88.6
  and one EMR, 0.1359/0.137) and three effective sample sizes of the joint panel, each 0.1 away.
  A change that moves these counts has changed a result; the test of
  `scripts/replicate_risks.jl` pins them, panel by panel. On four runs of 10⁶ draws every
  published number is within three standard deviations of the runs, but the five of the
  Tealbook panel sit at or just above the highest run: sampling accounts for them only loosely,
  and the degrees of freedom of that reference are the other candidate (with 30, three of them
  land on the printed digit; methodology §13.5).
- A shift and a tilt to the same median are different densities: the shift moves every
  percentile, the tilt leaves the tails where the baseline's are (Credit crunch: P85 0.85 against
  1.98; distance from the baseline 16.5% against 28.8%). `tilting_ess` in a result is the
  effective sample size relative to the baseline whatever the construction; for a shift it is
  computed by quadrature, not by (6.7).
- `location_shift` moves the *median* to the forecast, not the location: for a skewed baseline
  the two differ. For a symmetric skew-t the new location is the forecast exactly (no rounding),
  and a scenario with the forecast of the baseline is the baseline object itself (`===`), which
  is what makes `redundant` report an EMR of exactly 0.5.
- A `GaussianCopulaDistribution` refuses a correlation matrix whose smallest eigenvalue is below
  1e-10 (`_MIN_EIGENVALUE`; in two variables |ρ| > 1 − 1e-10): a Cholesky factorisation
  succeeds on rounding for many singular matrices (90 of 200 rank-2 3×3 ones).
- The correlation of a `GaussianCopulaDistribution` is that of the normal scores, not the
  Pearson correlation of the variables. Its normal scores are computed from the log of the
  nearer tail probability (`norminvlogcdf` / `norminvlogccdf`); do not replace that by
  `quantile(Normal(), cdf(m, y))`, which saturates in the tails ([M2] clamps at ±8 instead).
- The grid evaluator for two variables (`src/evaluation/grid.jl`) cuts each axis by the *final
  pieces of the one-variable quadrature on the marginals, tail extension included*. A first
  version cut at quantiles and had `∫ p_j²/p` wrong in the fifth digit for a distant component:
  that integral lives beyond where either density has mass. `C[j, j]` is set to `Inf` when a
  marginal's is (χ² cannot decrease when a variable is added). Each axis takes only the
  `breakpoints` within its own range. Each cell is compared with its four quarters
  (`_quarters_tracked!`, `_grid_agree`) and cut up to `_GRID_MAX_DEPTH = 8` times: at
  |ρ| ≥ 0.95 the densities differ along a band about 1/|Σ⁻¹δ| wide, and without the cuts the EMR
  of a shifted component was 1–4% off with `converged = true`. Nodes are kept or dropped cell by
  cell, counting the cell's masses and misclassification rates (`_GRID_DROP_SHARE` times rtol of
  a total); do not go back to a floor on the mass at each node, which dropped the cut cells and
  made rates of 1e-12 and below up to 99.9% low. `_axis_pieces` keeps one empty piece beyond
  those that hold something on each side: the test on the outermost pieces needs the true
  outermost ones (without it an exact design had `converged = false`). `converged = false` when a cell cannot be
  resolved in eight cuts, when the dropped cells hold more than rtol of a total, when a mass is
  not 1 to max(1e-6, 10 rtol) (with 1e-6 alone a coarse `rtol` was flagged: masses 3.8e-6
  off at 1e-4), or when the outermost pieces hold that share of a mass or a rate. On the joint
  panel of [P2] no cell is cut but most are compared: the design takes 0.31 s instead of 0.13 s.
  `converged = true` does not bound the error of the whole at strong correlation: each cell is
  held to rtol of a first-pass total, and across the ridge a converged rate is up to 3.5e-8 off
  at ρ = 0.999 and 3.8e-7 at 0.9999 (methodology §12.6). A rule with rtol/√(cells) would cut 9
  of the panel's 7,800 cells; it is not adopted.
- Quadrature for joint distributions is for two variables and for distributions built on a
  copula (and mixtures of them); anything else, and three or more variables, goes to
  `MonteCarlo`, and the error message says so. Sample ESS on few draws is noisy (70.2 exact,
  65.8 on 2×10⁴ draws for one component) while the weights are typically within 0.003 of the
  grid's and 0.01 at worst (over 30 seeds; the docs example, `Xoshiro(1)`, 0.008).
- A closure that captures a variable assigned in two branches is boxed, and every call
  allocates: `SkewT`'s `_loglower` was eight times slower for that reason until its two
  integrals were moved to functions of their own. The same care applies in `grid.jl`, where
  `_node_logdensity`, `_node_logmass!` and `_track!` are function barriers.
- A node of the grid at or beyond an end of a marginal's support, where the tail log probability
  is −Inf, has density 0 (`_at_end`): the axis pieces go down to one ulp next to an end where a
  density is unbounded, and half their nodes round onto it. Just inside a finite end of a
  moved or truncated marginal the tail rounds to −Inf too (Beta(1, 1) − 1 on the 5.6e-17 below
  0): within `_GRID_NEAR_END = 1e-8` interquartile ranges of the end it is taken as the density
  times the distance (`_score_near_end`). Further in, a score that is not finite is refused.
- `SynthesisResult.variables` is `[""]` for one variable; percentile columns of the table are
  then `P15`, `P50`, …, and `P15_<variable>` for several (a `Symbol` with spaces if the name has
  them: `table[Symbol("P50_GDP growth")]`).
- A joint density cannot be tilted (M9): a scenario of several variables is a shift or a full
  distribution, and the backstop of a joint baseline is built variable by variable with the
  baseline's copula — the package's own construction, [P2] defines none.
- `plot_contours` draws regions of highest density. Rather than draw a wrong outline it refuses a
  range given in `limits` that cuts a region or holds less than its probability, and a grid too
  coarse for a density: cells that add up to more than 1, or to less than the range holds by the
  marginals, within half a percent. The grid has a point a thousandth of a step on each side of
  every jump of a marginal (`_grid_axis`), each node standing for the outcome nearer to it
  (`_axis_lengths`): do not go back to allowing for jumps in the tolerance, which let regions
  through that were a percentage point off (the backstop panel of a joint synthesis). A region
  needs `_REGION_CELLS = 1000` cells; with fewer the grid gets more points (`_region_grid`), up
  to `_MAX_POINTS = 2000` in each direction, and is refused beyond: the sums of the cells are
  right on coarse cells over a smooth density, so they cannot show this. The default range
  (1st–99th percentile of the marginals) is widened instead, with as many more points as it is
  wider, up to ten times its width (`_WIDEN_MAX`) and 2000 points: at a fixed number of points
  the levels of heavy-tailed densities came out wrong, and a cap at four times refused regions
  of 99.9% for 2.5 and 3 degrees of freedom. `_widen_to_regions` and `_contour_limits` return
  the range and the number of points: draw with both.

And for the vector autoregression:

- It is written from the formulas of [GLP], not from the code in [M2]/`LargeBVAR/`, which is
  CC BY-ND like the rest of that package: read it for settings, adapt nothing. The package
  differs on purpose where bvar §11.3 says so (the hyperpriors are always applied when asked
  for; the exponent of the normalising constant; no eigenvalue threshold; the proposal).
- The data of the authors' run are Haver Analytics series in a spreadsheet of [M2]: commercial
  data, never to be copied into the repository, nor anything derived from them beyond the
  summary numbers of bvar §12. Tests are on simulated data only; the comparison with the
  authors' results is a local computation (`replication/bvar/compare.jl` and `convert2007.jl`
  print it, `make.jl` there writes it for the replication document; with the converter of
  the spreadsheet next to it) and is not pinned by any test. The runs of the authors' MATLAB
  code are local too: three drivers in `replication/bvar/matlab/`, run with `matlab -batch` in
  a copy of [M2], never in `docs/reference/` (their script writes over its own result file).
- That comparison does not come out clean, and bvar §12.1 says so: spreads and correlations
  agree, but GDP growth, unemployment and CPI inflation are centred 0.02–0.04 from the authors'
  saved draws, three to four standard errors. Neither the package nor its sampler is the cause:
  the authors' shipped script, run on their shipped data (MATLAB, four runs; bvar §12.3), gives
  the package's means, quantiles and mode, and a chain with the means of the posterior. The
  differences are between their saved results and their shipped code; where the saved results
  come from (another version of the script, stored parameters, other data) is not established.
  Say that the package matches the authors' code on the authors' data; do not say that M17
  reproduces the inputs of [P2], and do not replace the inputs of
  `RisksAndUncertainty` (the authors' numbers) by the package's own: the differences look small
  and cost the tables their digits. With the package's correlation and conversion the joint
  panel has 6 of its 20 numbers to the printed digit (13 with the authors'); with the package's
  references of December 2007 the two panels have 4 of 46 (42 with the authors'). The reading
  of the tables holds, bar one tie among the Blackbook's weights (bvar §12.1, §12.2).
- The marginal likelihood is a ratio, (5.4): the density of the sample with the artificial
  observations over that of the artificial observations alone. The shortcut that the second has
  no residuals fails for a `stationary` variable under the single-unit-root prior; the code
  evaluates it in full and a test covers the case. The tests check the closed form against an
  identity that does not use it.
- The prior enters as rows of the regression and everything comes from one QR factorisation
  (bvar §7.1). Do not form `X'X`: the variables are levels next to a constant with prior
  variance 10⁷.
- The mode is that of the posterior in the hyperparameters themselves; the logit transform is
  only the optimiser's parametrisation and its Jacobian is not part of the objective. The
  curvature for the sampler is a finite-difference Hessian in the hyperparameters at the mode,
  and the step is `2.38 / √q` of it times `scale`, with no standard deviation above a quarter of
  the range of its hyperparameter.
- A hyperparameter whose posterior rises up to a bound of its range has its mode on the bound,
  which the search in logits cannot reach (it stops 1e-5 to 1e-10 of the range inside).
  `fit_bvar` moves it onto the bound only if the posterior still rises up to it, warns and names
  it, and keeps `converged = true` (`_onto_bounds!`). Its row of the Hessian is by one-sided
  differences, and its diagonal entry is no less than the square of the slope with which the
  posterior falls from the bound (bvar §7.2): central differences next to a bound gave rounding
  noise, and without the slope a fit with data in tiny units froze. Tests of fits expected to
  have an interior mode wrap `fit_bvar` in `@test_logs`, so that a mode drifting onto a bound
  fails the test.
- `bvar_draws` keeps every coefficient (a gigabyte for 34 variables, 5 lags, 20,000 draws);
  `bvar_forecast(fit, horizon)` samples and simulates without keeping them. For the run of
  [P2]: `fit_bvar(Y; lags = 5, single_unit_root = false, estimate_psi = false)`.
- The forecast of growth is sensitive to the sum-of-coefficients hyperparameter μ, and the
  posterior of μ is skewed: a forecast at the mode of the hyperparameters is not the mean of
  the predictive distribution (1.30 against 1.27 on the authors' data).
- MATLAB's `quantile` is `quantile(x, p; alpha = 0.5, beta = 0.5)` in Julia.
- A conditional forecast is the unconditional path moved along a gain, bvar (10.2): the
  regression of the path on the restricted combination. It is exact (no simulation smoother,
  no small measurement variance), it holds whatever the target is, and the same generator gives
  the same unconditional path underneath, which is what the tests use. One restriction only.
- A distribution as target moves each draw to the quantile at its rank, (rank − ½)/M. The
  reference code uses rank/M and sends its highest draw to the end of a grid; do not copy that.
- The weights of a condition have the periods of the forecast in their *last* rows; rows before
  them are the last observations of the sample (annual-average growth needs four of them).
- The conversion of the 2007 references, on the authors' data, gives both references the
  authors' shape and a location lower than theirs: the Blackbook by 0.12, the survey by 0.06
  (bvar §12.2). The authors' script for it is not in [M2], only its result; what it did beyond
  the paper's five steps is not known. Their functions, called along those five steps, give
  the package's quantiles to 0.03 (bvar §12.3), so the shift is not in how the package
  conditions. Do not describe the references as reproduced, and keep the shipped
  references (`dec2007.blackbook`, `.spf`) the authors' parameters.
- The authors' sampler is not a reference for mixing: its proposal is what their optimiser
  leaves behind, and that depends on the random seed when the optimiser meets a cliff. On the
  sample to 2007:Q4 three seeds accepted 48, 33 and 1.4 percent, and the last chain covered
  less than half the spread of μ; nothing in the forecast draws shows it. On the sample to
  2018:Q4 it accepted 19 percent in four seeds. The package's proposal is the Hessian at the
  mode and accepts 36–37 percent on both.

## Conventions

- **Dependencies**: a small core on Distributions.jl and packages already in its tree (StatsFuns,
  SpecialFunctions, QuadGK, LogExpFunctions); optimisers and the quantile fit are written in-house;
  plotting only as a Makie package extension. Add a dependency to `[deps]` in the change that first
  uses it (Aqua fails on unused ones). Anything beyond this set needs the author's agreement.
- **Tests**: `@testitem` with `tags`; `StableRNG` for anything random, never the default RNG;
  replication tests compare against the published tables in methodology §10.4 with tolerances and
  structural assertions (which weights are tied or zero), not exact digits.
- Single module file with `include`s grouped by topic; `julia = "1.10"` compat; `Manifest.toml` is not
  committed.
- The author's `MicroMacroDynamics.jl` (sibling directory) is the model for conventions not restated
  here.
