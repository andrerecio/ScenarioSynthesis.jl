# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## What this repository is

`ScenarioSynthesis.jl` is a Julia library for the Scenario Synthesis of Adrian, Giannone, Luciani
and West: given a reference predictive density, a baseline forecast and a set of alternative
scenarios, it finds the weights that bring the mixture of baseline and scenarios closest to the
reference, closeness being the expected misclassification rate (EMR).

It implements two papers and the model behind the inputs of the second:

- **[P]** *Scenario Synthesis and Macroeconomic Risk* (arXiv:2505.05193; FEDS 2025-036):
  scenarios by entropic tilting of the baseline, a backstop, one variable. Methodology §2–§11.
- **[P2]** *Risks and Uncertainty in Monetary Policy* (arXiv:2606.16708; FEDS 2026-061):
  scenarios as the baseline moved to a point forecast, no backstop, growth and inflation jointly
  through a Gaussian copula. Methodology §12–§14.
- The Bayesian vector autoregression with which [P2] prepares its inputs, with the priors of
  Giannone, Lenza and Primiceri (2015) [GLP]. Specified in `docs/method/bvar.md`.

The two papers share the mixture, the EMR and the weights. Keep them apart everywhere else: a
default, an input or a table of one is never taken from the other, and each has its own data
module (`Tealbook`, `RisksAndUncertainty`).

A third paper, **[P3]** *Predictive Concordance for Parameter Optimisation and Mixture Synthesis*
(arXiv:2606.14382), treats the EMR and the weights in general. It is cited beside [P] in
methodology §3 and §4 (§1 says where); its example, on the Tealbook of December 2020, is not a
case study of the package.

**Status.** The last release is 0.4.0; `main` is `0.5.0-DEV`. Everything planned is implemented
except tilting a joint density on percentiles of its variables (M9), which is on hold by the
author's decision: do not start it unasked. The package reproduces Tables 3–6 and Figures 1–5 of
[P] and the three result tables of [P2]. The milestone table in `docs/method/implementation.md`
§10 is the source of truth for what is done, `CHANGELOG.md` for what each release contains.

## Commands

```bash
julia --project=. -e 'using Pkg; Pkg.test()'                      # whole suite
TI_TAGS=evaluation julia --project=. -e 'using Pkg; Pkg.test()'   # items with a tag (comma-separated)
TI_NAME=Aqua julia --project=. -e 'using Pkg; Pkg.test()'         # items whose name contains the text
julia --project=. scripts/replicate_paper.jl [draws] [runs]       # tables of [P]; 10^6 and 8, about two minutes
julia --project=. scripts/replicate_risks.jl [draws] [runs]       # tables of [P2]; 10^6 and 4, about ten minutes
julia --project=docs -e 'using Pkg; Pkg.instantiate()'            # once: Documenter and CairoMakie
julia --project=docs docs/make.jl                                 # the site into docs/build; runs every example
julia --project=docs scripts/paper_figures.jl [dir] [format]      # Figures 1–5 of [P]; ./figures, png
julia --project=docs scripts/risks_figures.jl [dir] [format]      # Figures 3–9 of [P2]
```

Tags: core, aqua, skewt, fit, tilting, scores, evaluation, montecarlo, weights, synthesis,
replication, plots, moments, shift, copula, joint, risks, bvar. `test/runtests.jl` stops with an
error when a tag or a name matches nothing. `JuliaTestItems.toml` restricts test discovery to
`test/`, so that the items of a worktree under `.claude/` do not replace ours.

**Julia versions.** The package supports 1.10. To run the suite on it locally (`julia +1.10`),
use a copy of the tree without `Manifest.toml`:
`git ls-files -co --exclude-standard -z | rsync -a --from0 --files-from=- . <copy>`.
The `docs` environment needs 1.11 or later: 1.10 does not read its `[sources]` entry, and its
Markdown parser reads `[P] (…)` in the methodology as a link.

**CI** (`.github/workflows/CI.yml`) runs the suite on 1.10 and the current release and builds
the site on every pull request; on `main` and on tags it deploys the site to `gh-pages`
(`/dev/`, `/stable/`, `/vX.Y.Z/`). Coverage goes to Codecov; a failed upload does not fail the
run. `CompatHelper.yml` opens pull requests on which CI does not start by itself: close and
reopen one.

**Releases.** A release is a pull request that sets the version in `Project.toml`, dates the
entry in `CHANGELOG.md` and updates the pinned install command in the README; then a signed tag
`vX.Y.Z` on the merge commit, pushed, and a GitHub release with the changelog entry as notes. A
second pull request then puts the development version on `main`: the next minor one after a
minor release, the one `main` carried before after a patch release.

**This machine.** The shell guard blocks long inline `julia - <<EOF` or `python3 - <<EOF`
scripts, heredocs that append code to a file, redirects to `$TMPDIR`, `git branch -d` and writes
inside `.git/`. Write files with the file tools, use literal scratch paths, and leave branch
deletion to the author. A Kaimon MCP session can serve for light exploratory numerics; after a
source edit Revise can lag one evaluation behind, so run a cell again before debugging it.

## Layout

| Area | Source | Tests |
|---|---|---|
| `SkewT`; `fit_skewt` → `SkewTFit` | `src/distributions/skewt.jl`, `quantile_fit.jl` | `test_skewt.jl`, `test_fit.jl` |
| `tilt` → `PercentileTilt` or `ScoreTilt`, `tilting_ess`, moments | `src/distributions/tilted.jl`, `score_tilt.jl`, `moments.jl` | `test_tilting.jl`, `test_scores.jl`, `test_moments.jl` |
| `location_shift`, `GaussianCopulaDistribution` | `src/distributions/copula.jl` | `test_shift.jl`, `test_copula.jl` |
| `Scenario`, `scenario_density`, `backstop`, `redundant` | `src/scenarios/` | `test_tilting.jl`, `test_scores.jl` |
| `EvaluationDesign`, `discretize`, `emr`, `ess`, `captured_mass` | `src/evaluation/`: `quadrature.jl` (one variable), `grid.jl` (two), `montecarlo.jl` (any) | `test_evaluation.jl`, `test_montecarlo.jl` |
| `synthesis_weights` → `SynthesisWeights` | `src/optimize/` | `test_weights.jl` |
| `synthesize` → `SynthesisResult`, `summary_table`, `mixture`, `residual_divergence` | `src/synthesis.jl` | `test_synthesis.jl`, `test_risks.jl` |
| Inputs: `Tealbook`, `RisksAndUncertainty` | `src/data/` | the same two |
| Plots | `src/plots.jl` (declared, documented, all that is testable without Makie), `ext/ScenarioSynthesisMakieExt.jl` (drawing only) | `test_plots.jl` |
| `fit_bvar`, `bvar_draws`, `bvar_forecast` | `src/bvar/bvar.jl` | `test_bvar.jl` (simulated data only) |

`scripts/` holds the replication tables and figures of the two papers. The scripts are not part
of the package, but tests load and run them: they must stay loadable into a bare module (no
top-level side effects beyond the `main()` guard), and `test/Project.toml` carries `Printf` and
`Random` for them. The site is `docs/make.jl` and `docs/src/`, live at
`https://andrerecio.github.io/ScenarioSynthesis.jl/` (a link check sees a 301 first).

## Where the specification lives

- `docs/method/methodology.md` — **the authoritative specification**: formulas, every input
  number, the published tables, and the discrepancies between each paper and its code (§11 for
  [P], §14 for [P2]). Implement from it; if code and specification disagree, fix one of them
  deliberately. Statements marked *(own derivation)*, *(own note)*, *(own check)* are not in the
  papers. Comments in the code cite its section numbers: renumbering a section means changing
  them.
- `docs/method/bvar.md` — the vector autoregression, with its own section numbers ("bvar §n" in
  the code) and, in §12, the comparison with the authors' results.
- `docs/method/implementation.md` — components, numerical methods and their limits (§4),
  dependencies, test strategy, milestones (§10), open questions. Update it when a decision
  changes.

## Local material, never committed

`docs/reference/` is gitignored and read-only: the three papers (LaTeX), the authors' MATLAB
replication files for [P] and [P2] ([M], [M2]) and the script of the example of [P3], the three
Federal Reserve documents the inputs come from
(`pdftotext -layout -f N -l N file.pdf -`; PDF page = printed page + 3 for the two Tealbooks),
and background on the scenarios (FEDS 2026-033, no method in it). The script of [P3] has no
public address, so the method documents, the site, the README and the code do not cite it.

- Committed files (method documents, site, README, docstrings, comments) cite this material by
  its tag and its public address, listed in methodology §1, never by a path under
  `docs/reference/` or `replication/`: a reader has neither. A computation that needs them is
  described as local.
- The MATLAB code is a source of input numbers and a black box for comparing outputs. Do not
  port it. [M2] is licensed **CC BY-ND 4.0**: adapt no code from it, the vector autoregression
  included, which is written from the formulas of [GLP] and differs from [M2] on purpose where
  bvar §11.3 says so.
- The data of the authors' vector autoregression are Haver Analytics series: commercial, never
  to be copied into the repository, nor anything derived from them beyond the summary numbers
  of bvar §12. Runs of the authors' MATLAB code are made in a copy of [M2], never in
  `docs/reference/` (their script writes over its own result file).
- `replication/`, at the root, is local and **not** ignored: it must stay untracked. Stage files
  by name, never `git add -A`. It is a Typst document that sets the papers' tables and figures
  next to the package's (`julia --project=docs replication/make.jl`,
  `julia --project=docs replication/bvar/make.jl`, then
  `typst compile --root . replication/replication.typ`). To name a released version in it, run
  the scripts with the docs project of a `git archive` of the tag.

## The method

1. Densities: reference `p`, baseline `p_0`, scenarios `p_j`, an optional backstop; the mixture
   `f(y|α) = Σ α_j p_j`.
2. A scenario known by a point forecast (taken as the median) or a few percentiles becomes a
   density by **entropic tilting** of the baseline: for percentiles, the baseline rescaled
   piecewise (closed form); for the expected value of a score, by Newton's method.
3. The **backstop** is a tilt of the baseline to the lowest P15, the median P50 and the highest
   P85 of the scenarios.
4. Concordance: `π(α) = ∫ f p / (f + p) ∈ (0, 0.5]`, and the importance-sampling effective
   sample size (ESS); `100 − ESS` of the synthesis measures the incompleteness of the scenario
   set.
5. Weights: maximise `log π(α) + ε Σ log α_j` on the simplex, with `α_0 ≥ α_j` in all published
   results. `ε = 0` gives the maximum-likelihood weights (sparse), `ε = 0.005 / K` the posterior
   mode, `K` being the number of components. Strictly concave, with analytic gradient and
   Hessian.
6. Everything depends on the densities only through their masses at a set of nodes: one
   `EvaluationDesign` serves deterministic quadrature and Monte Carlo importance sampling from
   the reference (the papers' method).
7. In [P2], step 2 is a **location shift**: the baseline with its median moved to the forecast
   (`method = :shift`; the default stays `:tilt`). The baseline is symmetric
   (`fit_skewt(target; fixed = (location = forecast, shape = 0, dof = 50))`) and there is no
   backstop (`backstop = false`). For two variables every density is a
   `GaussianCopulaDistribution`: skew-t marginals and one correlation shared by reference,
   baseline and scenarios.

## Decisions that stand

Do not reopen these unasked.

- The package is not in Julia's General registry: do not propose registering it or add TagBot.
- Dependencies: Distributions.jl and packages already in its tree (StatsFuns, SpecialFunctions,
  QuadGK, LogExpFunctions); optimisers and the quantile fit are written in-house; Makie only as
  an extension. Anything more needs the author's agreement. Add a dependency in the change that
  first uses it (Aqua fails on unused ones).
- `ε = 0.005 / K` is the default. The text of [P2] says 0.05; its tables and code use
  `0.005 / K`.
- The inputs of `RisksAndUncertainty` are the authors' numbers and stay so, including the two
  degrees of freedom that are not where any search stopped (30.8 for the Tealbook reference of
  2018, 30 for inflation; methodology §13, §14 item 4) and the references of December 2007.
  Never replace them by the package's own estimates: the tables lose their digits.
- The scenario sets of December 2007 differ between the papers ([P2] keeps "More room to grow",
  [P] "With better export performance"). Do not merge them.
- A backstop that copies a scenario is kept, with a warning (methodology §7).
- `tilt` refuses the mean of a baseline with Student-t tails, and there is no option to force
  it. Redundant scenarios are reported, never dropped.
- The authors' sampling procedure for [P] exists only in `scripts/replicate_paper.jl`. Do not
  move it into `synthesize`.
- Closeness to a published table is counted by one rule for both papers (`agreement` in the two
  scripts): the distance between the published number and the *unrounded* exact value, in units
  of the last printed digit — at most half a unit, at most one, more.
- The vector autoregression **matches the authors' code on the authors' data, not the results
  they saved** (bvar §12). Say exactly that. Do not write that it reproduces the inputs of [P2]
  or the references of December 2007.

## Numbers that tests pin

A change that moves one of these has changed a result.

- [P], Tables 4–6: of 264 printed numbers, 226 to the printed digit, 26 within one unit, 12
  further away, all within the sampling error of the authors' procedure (methodology §10.5).
  The December 2007 panel of Table 4 is 67/6/1: the README and `docs/src/index.md` state it in
  a sentence that the test of `scripts/replicate_paper.jl` reads. Change the three together.
- [P2]: of 100 numbers, 80/12/8, pinned panel by panel by the test of
  `scripts/replicate_risks.jl` (methodology §13.5).
- The IS% column of Table 5 of [P] is not a target: the published Monte Carlo ESS is biased
  upwards there. EMR and weights of that table are targets.
- `docs/src/tealbook_2019.md` reads its results in words, and the test item "Synthesis: December
  2019, what the documentation says" pins each statement. Change the two together.

## Things that are easy to get wrong

The code comments give the failure behind each rule, and implementation §4 the method and its
limits; read them before simplifying anything named here.

**The papers and their inputs**

- The last two columns of the result tables are the maximum-likelihood and posterior-mode
  weights; the note under Table 4 of [P] is stale.
- The December 2007 scenario medians are unrounded half-year averages (0.95, −0.35, 1.55), not
  the one-decimal values printed.
- The replication tests build the densities from the raw percentiles with `fit_skewt`. The
  distributions in `Tealbook.*.published` and `RisksAndUncertainty.*.published` carry printed
  one-decimal parameters and do **not** reproduce the tables.
- For [P2] the inflation reference is fitted to the *converted* percentiles
  (`core_pce_percentiles`) with `dof = 30`; the parameters printed in its figure are the fit of
  the unconverted ones.
- A tilt on the median moves the mean much less ("Credit crunch": median −0.35, mean 0.29). Do
  not call a scenario's point forecast its mean.
- A shift and a tilt to the same median are different densities. `location_shift` moves the
  *median*, not the location; a scenario with the baseline's forecast is the baseline object
  itself (`===`), which is why `redundant` reports exactly 0.5.

**Skew-t and its fit**

- Never test a fit against published parameters to several decimals: assert the printed decimal
  and a residual no worse than the published parameters'. The degrees of freedom are weakly
  identified for the Tealbook reference, and the shape near zero.
- `fit_skewt` names its parameters in ASCII (`location`, `scale`, `shape`, `dof`). Its search
  holds a variable on a bound and corrects the step length by a parabola: keep both.
- `_STUDENT_LOGCDF` and `_BUILD_SCORE_TILT` are `Ref{Any}` so that inference stops there.
  Calling the functions directly breaks `@inferred` tests, and only in a fresh process.
- `SkewT` computes in its parameter type: keep literals in it (`one(T) / 2`, not `1 / 2`).
- `cdf(TDist(ν), x)` loses accuracy in far tails; use `SkewT(0, 1, 0, ν)` as the reference in
  tail tests.

**Tilting**

- `tilt` picks its method by the left-hand side of the pair: numbers give a `PercentileTilt`,
  functions a `ScoreTilt`. Scores are stored as `Vector{Any}` so that a new anonymous function
  compiles nothing anew.
- Quadrature does not see a jump between its nodes. `ScoreTilt` finds the jumps of its scores
  and makes them knots; a search that cannot finish is an error asking for `breakpoints`, never
  a silent stop. `_tabulate` integrates each piece whole and in eighths and refuses the tilt
  when they disagree: do not drop that check.
- Whether a tilt, a moment or an ESS exists is decided by a test on the tail of the integrand
  (`_integrable_end`, `_integrable_bound`), never by whether quadrature returns a number.
- A `ScoreTilt` can have a tilting ESS of exactly 0 and be a proper density. The quadrature
  evaluator's `ess` gives a huge finite cross moment in the same case; the two differ on
  purpose.
- `_tilt_integrals` returns `:infinite` or `:inaccurate`, and the refusals differ. Do not merge
  them.
- A `ScoreTilt` cannot start from a baseline under which its score has no variance (`y²` on a
  Cauchy).
- Test far tails against exact answers, not against the tilt's own inverse.

**Evaluation**

- ESS is `(mass'α)² / (α' C α)` with `C = ∫ p_j p_k / p`, accumulated in logs over a wider range
  than the stored nodes. `C[j, j] = Inf`, an ESS of exactly 0, is a legitimate result.
- A design has two mass vectors: `mass` (column sums, used by the ESS) and `captured` (before
  normalisation, what `captured_mass` returns).
- `MonteCarlo` holds its random number generator and advances it: tests build it with a fresh
  `StableRNG` each time.
- A sample estimate of the ESS looks fine when it is wrong (a heavier-tailed component, mass
  outside the support). The tests "what a sample cannot see" document this; it is not a bug.
- A new distribution type with jumps, or one that wraps another, needs a `_mesh_points!` method
  (`quadrature.jl`) and a `_jump_points` method (`plots.jl`).
- In `quadrature.jl`, keep the grading of the mesh (`_grade!`), the treatment of nodes where
  the reference's log density overflows (`_overflowed`), the one-sided search next to a moved
  end (`_finite_near`) and the geometric rest of the tails (`_add_rest!`). The rounding-noise
  floor applies to the `C` integrals only: the captured masses must stay 1 to the tolerance.
- Divergence of `∫ p_j²/p` is detected in an infinite tail, not at a finite end of the support.
  The `ess` docstring lists what comes out instead; keep it in step.
- Joint distributions: quadrature is for two variables built on a copula, on a grid cut by the
  final pieces of the one-variable quadrature on the marginals; anything else goes to
  `MonteCarlo`. On the grid, `converged = true` does not bound the error at strong correlation
  (methodology §12.6).
- The normal scores of a copula come from the log of the nearer tail probability. Do not
  replace that by `quantile(Normal(), cdf(m, y))`. Its correlation is that of the normal
  scores, not of the variables.
- A closure that captures a variable assigned in two branches is boxed and allocates at every
  call: the function barriers in `skewt.jl` and `grid.jl` are there for that.

**Weights**

- The optimiser is an active-set Newton method. Its rules for near copies (the relative step
  tolerance, steps taken on trust, the measurable gain before a release, `_flat_untie`,
  `_flat_release`, `_flat_move!`) each answer a failure found by testing, with the adversarial
  cases in `test/test_weights.jl` (implementation §4.5). Do not simplify them away.
- In `_emr_derivatives!` the Hessian term below `sqrt(floatmin)` is formed as `2 v_j v_k`; do
  not fold it back into `w2`.
- Known and left on purpose: with `epsilon = 0`, the modal constraint and near copies of two
  components, the search can stop 3.3e-8 short in log π with `converged` true.
- A positive `epsilon` below 1e-150 is refused.

**Results and plots**

- `SynthesisResult.variables` is `[""]` for one variable; the percentile columns are then
  `P15`, …, and `P15_<variable>` for several. `tilting_ess` in a result is the ESS relative to
  the baseline whatever the construction.
- A joint density cannot be tilted: a scenario of several variables is a shift or a full
  distribution, and the backstop of a joint baseline is built variable by variable with the
  baseline's copula (the package's own construction).
- A synthesis without a baseline, `synthesize(reference, scenarios)`, has `has_baseline ==
  false`, an empty `tilting_ess` and no backstop. `result.mode.baseline` is 1 there and stands
  for nothing: whatever presents a result asks `has_baseline` before it reads that index. Its
  scenarios are never passed to `scenario_density` with the reference in the baseline's place:
  one known by its median would come out as a tilt of the reference.
- `plot_contours` refuses a range or a grid that would draw a wrong region instead of drawing
  it. `_widen_to_regions` and `_contour_limits` return a range and a number of points: draw
  with both.
- The ends of a bounded support are deliberately not jump points in the plots.

**Vector autoregression**

- For the run of [P2]:
  `fit_bvar(Y; lags = 5, single_unit_root = false, estimate_psi = false)`. `bvar_draws` keeps
  every coefficient (a gigabyte for 34 variables, 5 lags, 20,000 draws);
  `bvar_forecast(fit, horizon)` does not.
- The marginal likelihood is a ratio, bvar (5.4), and the code evaluates both terms in full.
  The prior enters as rows of the regression, with one QR factorisation: do not form `X'X`.
- The mode is that of the posterior in the hyperparameters themselves; the logit transform is
  the optimiser's parametrisation and its Jacobian is not in the objective. A mode on a bound
  is moved onto it with a warning (`_onto_bounds!`), so tests of fits with an interior mode wrap
  `fit_bvar` in `@test_logs`.
- A conditional forecast is the unconditional path moved along a gain, bvar (10.2): exact, one
  restriction. A distribution as target moves each draw to the quantile at (rank − ½)/M. The
  weights of a condition have the periods of the forecast in their *last* rows.
- A forecast at the mode of the hyperparameters is not the mean of the predictive distribution.
  The authors' sampler is not a reference for mixing.
- MATLAB's `quantile` is `quantile(x, p; alpha = 0.5, beta = 0.5)` in Julia.

**The documentation site**

- The methodology page is `docs/method/methodology.md`, converted by `docs/make.jl`
  (`docs/src/methodology.md` is generated and ignored). Keep its display formulas between
  double dollar signs on lines of their own, its tables free of blank lines between rows, and
  its section links in GitHub's anchor form: a link to a section that does not exist stops the
  build.
- `[text](@ref)` to a heading that occurs on two pages (Plots, Scenarios) fails: link to the
  file.
- A figure is shown by ending an `@example` block with it. The examples run at every build:
  keep them fast (no `MonteCarlo(10^6)`).

## Conventions

- Tests are `@testitem`s with `tags`; `StableRNG` for anything random, never the default
  generator. Replication tests compare with the published tables in methodology §10.4 and
  §13.4 with tolerances and structural assertions (which weights are tied or zero).
- `≈` on vectors compares the norm of the difference: for "each element within a tolerance" use
  the helper `within`. One comparison in each `@test` (`a ≈ b atol = t && …` is not valid).
- The tables of the replication scripts hold NaN for blank cells: compare them with `isequal`.
- Names: the keyword is ASCII `epsilon`; exported names avoid `density` (`scenario_density`);
  inside `synthesize` the keyword `backstop` hides the function, so the body calls
  `_build_backstop`.
- A single module file with `include`s grouped by topic; `julia = "1.10"` compat; no formatter
  configuration; `Manifest.toml` is not committed.
- The author's `MicroMacroDynamics.jl` (sibling directory) is the model for conventions not
  restated here.
