# Changelog

Changes that matter to someone using the package. Versions follow
[semantic versioning](https://semver.org); before 1.0 a change of the second number may break
code written for the one before.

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
