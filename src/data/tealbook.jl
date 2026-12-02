# Inputs of the case study of the paper: docs/method/methodology.md §10.1–10.3.

"""
    ScenarioSynthesis.Tealbook

Inputs of the case study of Adrian, Giannone, Luciani and West (2025): one-year-ahead real GDP
growth in the Federal Reserve Board's Tealbooks, with their alternative scenarios, and the
reference percentiles used in the paper. The numbers are those of the authors' replication files
and have been checked against their sources: the Federal Reserve Board's documents and the series
of the Outlook-at-Risk published by the New York Fed.

Three datasets, each a `NamedTuple`:

- `Tealbook.dec2007`: December 2007 Greenbook, growth in 2008.
- `Tealbook.dec2018`: December 2018 Tealbook, growth in 2019.
- `Tealbook.dec2019`: November 2019 Tealbook (for the December meeting), growth in 2020. It is in
  the replication files but not in the paper, so there are no published results to compare with.

# Fields

- `description`.
- `baseline`: `probs => values`, the staff point forecast (taken as the median) and the bounds of
  the 70 percent interval from the FRB/US stochastic simulations.
- `scenarios`: the alternative scenarios used in the paper, as [`Scenario`](@ref)s with the point
  forecast as median. For December 2007 the forecast is the unrounded average of the two halves of
  the year.
- `excluded`: scenarios left out because their forecast equals the baseline's or another
  scenario's, as `name => forecast`.
- `outlook_at_risk`: `probs => values`, percentiles of the New York Fed's Outlook-at-Risk.
- `tealbook_risk`: `probs => values`, percentiles of the Tealbook's own time-varying
  macroeconomic risk, or `nothing` where it does not exist.
- `published`: the skew-t distributions of Table 3 of the paper, with parameters to one decimal as
  printed (`reference`, `baseline`, and `tealbook_reference` for December 2018), or `nothing`.

# Examples

```julia
tb = ScenarioSynthesis.Tealbook.dec2007
reference = fit_skewt(tb.outlook_at_risk).distribution
baseline = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution
result = synthesize(reference, baseline, tb.scenarios)          # Table 4 of the paper
```
"""
module Tealbook

using ..ScenarioSynthesis: Scenario, SkewT

const _BASELINE_PROBS = [0.15, 0.50, 0.85]
const _OAR_PROBS = [0.10, 0.25, 0.50, 0.75, 0.90]
const _TVMR_PROBS = [0.05, 0.15, 0.50, 0.85, 0.95]

_scenarios(pairs) = [Scenario(name; median = forecast) for (name, forecast) in pairs]

const dec2007 = (
    description = "December 2007 Greenbook: real GDP growth in 2008, Q4 over Q4, percent",
    baseline = _BASELINE_PROBS => [0.10, 1.30, 2.50],
    scenarios = _scenarios(["Greater housing correction" => 0.95,
                            "Credit crunch" => -0.35,
                            "Stronger domestic demand" => 1.70,
                            "With better export performance" => 1.90,
                            "Greater cost pressure" => 1.20,
                            "Market-based federal funds rate" => 1.55]),
    excluded = ["More room to grow" => 1.90],
    outlook_at_risk = _OAR_PROBS => [-1.69, 0.23, 1.84, 3.31, 4.80],
    tealbook_risk = nothing,
    published = (reference = SkewT(2.7, 2.2, -0.5, 3.4), baseline = SkewT(1.3, 1.1, 0.0, 50.0)),
)

const dec2018 = (
    description = "December 2018 Tealbook: real GDP growth in 2019, Q4 over Q4, percent",
    baseline = _BASELINE_PROBS => [1.20, 2.40, 3.90],
    scenarios = _scenarios(["Financial-based recession" => -0.7,
                            "Stronger supply side" => 3.1,
                            "Greater interest rate sensitivity" => 1.5,
                            "Foreign slowdown" => 1.6]),
    excluded = ["Supply constraints" => 2.4, "Lower oil prices" => 2.4],
    outlook_at_risk = _OAR_PROBS => [-0.03, 1.14, 2.12, 3.03, 4.01],
    tealbook_risk = _TVMR_PROBS => [0.7, 1.3, 2.5, 3.6, 4.3],
    published = (reference = SkewT(2.5, 1.3, -0.3, 3.0), baseline = SkewT(1.2, 1.9, 2.1, 50.0),
                 tealbook_reference = SkewT(2.1, 1.1, 0.5, 50.0)),
)

const dec2019 = (
    description = "November 2019 Tealbook: real GDP growth in 2020, Q4 over Q4, percent",
    baseline = _BASELINE_PROBS => [0.80, 2.10, 3.60],
    scenarios = _scenarios(["Weaker labor demand" => 1.8,
                            "Positive hysteresis" => 2.3,
                            "Lower long-run equilibrium federal funds rate" => 1.9,
                            "Stronger demand" => 3.1,
                            "Foreign slowdown" => 1.4,
                            "Easing of trade tensions" => 2.5]),
    excluded = Pair{String,Float64}[],
    outlook_at_risk = _OAR_PROBS => [-0.62, 0.58, 1.57, 2.49, 3.47],
    tealbook_risk = _TVMR_PROBS => [0.6, 1.2, 2.3, 3.5, 4.2],
    published = nothing,
)

end # module Tealbook
