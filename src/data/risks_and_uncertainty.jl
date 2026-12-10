# Inputs of the case study of the second paper: docs/method/methodology.md §13.1–13.3.

"""
    ScenarioSynthesis.RisksAndUncertainty

Inputs of the case study of Adrian, Giannone, Luciani and West (2026), *Risks and Uncertainty in
Monetary Policy*: the December 2007 Greenbook against two references of the time, the New York
Fed's Blackbook and the Survey of Professional Forecasters, and the December 2018 Tealbook
against the Outlook-at-Risk and the Tealbook's own assessment, for growth alone and for growth
and core inflation jointly.

In that paper a scenario is the baseline moved to its point forecast, the baseline is symmetric
around the staff forecast, and there is no backstop. The scenarios here are therefore defined
with `method = :shift`, and the baselines are fitted with location, shape and degrees of freedom
fixed (see the examples).

Two datasets, each a `NamedTuple`.

`RisksAndUncertainty.dec2007`, growth in 2008:

- `description`.
- `baseline`: `probs => values`, the staff forecast and the bounds of its 70 percent interval.
- `scenarios`: the six scenarios of the paper, as [`Scenario`](@ref)s moved to their forecasts.
- `excluded`: the scenario left out, as `name => forecast`.
- `blackbook`, `spf`: the two reference distributions, skew-t distributions with the parameters
  in the authors' replication files. They cannot be rebuilt from public numbers: the authors read
  the Blackbook histogram off a chart and converted both references from annual averages to
  growth over the four quarters with a large Bayesian vector autoregression.
- `annual_average`: what that conversion starts from, the two histograms for growth of 2008 on
  2007 in annual averages as the paper prints them: `edges` of the bins, and the probabilities
  `blackbook` and `spf` in percent, the first for growth below the first edge and the last for
  growth above the last. See [`histogram_percentiles`](@ref).
- `published`: the skew-t parameters as printed in the paper, to one decimal.

`RisksAndUncertainty.dec2018`, growth and core PCE inflation in 2019:

- `description`, `variables`.
- `baseline`, `baseline_inflation`: `probs => values` for growth and for core PCE inflation.
- `scenarios`, `excluded`: the four scenarios of the analysis of growth alone, and the two left
  out of it.
- `joint_scenarios`, `joint_excluded`: the five scenarios of the joint analysis, with a forecast
  for each variable, and the one left out.
- `outlook_at_risk`, `tealbook_risk`: `probs => values`, percentiles of the two references for
  growth.
- `outlook_at_risk_cpi`: percentiles of the Outlook-at-Risk for CPI inflation, which the paper
  converts into percentiles for core PCE inflation: see [`core_pce_percentiles`](@ref).
- `var_quantiles`: what the conversion needs, quantiles of CPI and of core PCE inflation in the
  forecasts of the authors' vector autoregression, at the probabilities of the Outlook-at-Risk.
- `cpi_projection`: the Tealbook's projection of CPI inflation, which centres the conversion.
- `correlation`: the correlation of the Gaussian copula between growth and core inflation, from
  the same vector autoregression.
- `tealbook_risk_dof`, `inflation_dof`: the degrees of freedom of two of the references, which
  their percentiles identify weakly (the Tealbook's not at all: a free fit runs to the bound).
  For the Tealbook's assessment, 30.8, as printed in the paper;
  the authors' code refits it at 30. For core PCE inflation, 30; the authors' joint script fits
  it freely and stops near 31.2. The tables are reproduced with them (methodology §13.2, §13.3).
- `published`: the skew-t parameters as printed in the paper.

# Examples

```julia
ru = ScenarioSynthesis.RisksAndUncertainty.dec2007
symmetric(target) = fit_skewt(target; fixed = (location = last(target)[2], shape = 0, dof = 50)).distribution
baseline = symmetric(ru.baseline)
synthesize(ru.blackbook, baseline, ru.scenarios; backstop = false)     # the paper's first table
```
"""
module RisksAndUncertainty

using ..ScenarioSynthesis: Scenario, SkewT

const _BASELINE_PROBS = [0.15, 0.50, 0.85]
const _OAR_PROBS = [0.10, 0.25, 0.50, 0.75, 0.90]
const _TVMR_PROBS = [0.05, 0.15, 0.50, 0.85, 0.95]

_moved(pairs) = [Scenario(name; median = forecast, method = :shift) for (name, forecast) in pairs]

"""
    ScenarioSynthesis.RisksAndUncertainty.histogram_percentiles(edges, percent)

A histogram as percentiles, `probs => values`, the form
[`fit_skewt`](@ref ScenarioSynthesis.fit_skewt) takes: `percent` holds the probability of each
bin, in percent, the first bin being everything below `edges[1]` and the last everything above
`edges[end]`, so that there is one more bin than edges. The value at each edge is the probability of being below
it. Edges where that is 0 or 1 say nothing about a continuous distribution and are left out.
An empty bin between two others gives its two edges the same probability: they become one
percentile, at their midpoint (the middle of the run if several bins in a row are empty).

# Examples

```julia
h = ScenarioSynthesis.RisksAndUncertainty.dec2007.annual_average
annual = fit_skewt(ScenarioSynthesis.RisksAndUncertainty.histogram_percentiles(h.edges, h.spf)).distribution
```
"""
function histogram_percentiles(edges::AbstractVector{<:Real}, percent::AbstractVector{<:Real})
    length(percent) == length(edges) + 1 ||
        throw(DimensionMismatch("$(length(edges)) edges make $(length(edges) + 1) bins; got $(length(percent)) probabilities"))
    # Finite first: `issorted` lets NaN through, and [NaN, 1.0] became the percentile values.
    all(isfinite, edges) || throw(ArgumentError("the edges must be finite; got $edges"))
    issorted(edges; lt = <=) || throw(ArgumentError("the edges must increase"))
    all(>=(0), percent) || throw(ArgumentError("probabilities cannot be negative"))
    abs(sum(percent) - 100) <= 0.5 ||
        throw(ArgumentError("the probabilities are in percent and must add to 100; they add to $(sum(percent))"))
    below = cumsum(percent)[1:(end - 1)] ./ sum(percent)
    keep = findall(p -> 1.0e-9 < p < 1 - 1.0e-9, below)
    # An empty bin between two others gives its two edges the same probability; a run of such
    # edges becomes one percentile, at the middle of the run.
    probs, values = Float64[], Float64[]
    i = 1
    while i <= length(keep)
        j = i
        while j < length(keep) && below[keep[j + 1]] == below[keep[i]]
            j += 1
        end
        push!(probs, below[keep[i]])
        push!(values, (edges[keep[i]] + edges[keep[j]]) / 2)
        i = j + 1
    end
    return probs => values
end

"""
    ScenarioSynthesis.RisksAndUncertainty.core_pce_percentiles(cpi, var_cpi, var_core; shift = 0)

Percentiles of a predictive distribution of core PCE inflation derived from those of CPI
inflation, as in Adrian, Giannone, Luciani and West (2026): `cpi` holds an odd number of
percentiles at probabilities symmetric around one half, the median in the middle. `var_cpi` and
`var_core` are the quantiles of the two inflation rates at the same probabilities in the
forecasts of a model that has both.

For each pair of probabilities `(τ, 1 - τ)` the distance between the two percentiles is scaled by
the ratio of the corresponding distances in the model, core over CPI, and the pair is placed
around the median so as to keep the asymmetry of the CPI distribution. `shift` is then added to
every percentile: the difference between the projections of the two inflation rates.

The three vectors must be finite and strictly increasing; the conversion is computed in
`Float64`, whatever their type, and a result that overflows is an error. Each pair has its own
ratio, and ratios far apart can put an outer pair inside an inner one: converted percentiles that
are not increasing are an error, which names the positions where they cross and the ratio of each
pair.

# Examples

```julia
ru = ScenarioSynthesis.RisksAndUncertainty.dec2018
probs, cpi = ru.outlook_at_risk_cpi
core = ScenarioSynthesis.RisksAndUncertainty.core_pce_percentiles(
    cpi, ru.var_quantiles.cpi, ru.var_quantiles.core_pce;
    shift = last(ru.baseline_inflation)[2] - ru.cpi_projection)
reference = fit_skewt(probs => core; fixed = (dof = ru.inflation_dof,)).distribution
```
"""
function core_pce_percentiles(cpi::AbstractVector{<:Real}, var_cpi::AbstractVector{<:Real},
                              var_core::AbstractVector{<:Real}; shift::Real = 0.0)
    n = length(cpi)
    isodd(n) || throw(ArgumentError("an odd number of percentiles is needed, the median in the middle; got $n"))
    length(var_cpi) == n && length(var_core) == n ||
        throw(DimensionMismatch("the model quantiles must match the $n percentiles"))
    for (name, x) in (("cpi", cpi), ("var_cpi", var_cpi), ("var_core", var_core))
        all(isfinite, x) && issorted(x; lt = <=) ||
            throw(ArgumentError("`$name` must be finite and strictly increasing, quantiles at increasing probabilities; got $x"))
    end
    isfinite(shift) || throw(ArgumentError("`shift` must be finite; got $shift"))
    # In Float64 whatever the type of the inputs: in Int8, 90 + 110 overflowed in the asymmetry,
    # and the conversion of [90, 100, 110] by equal model quantiles was refused as crossed.
    c, vc, vk = collect(Float64, cpi), collect(Float64, var_cpi), collect(Float64, var_core)
    q = copy(c)
    mid = (n + 1) ÷ 2
    ratios = zeros(mid - 1)
    for lower in 1:(mid - 1)
        upper = n + 1 - lower
        ratio = (vk[upper] - vk[lower]) / (vc[upper] - vc[lower])
        range = (c[upper] - c[lower]) * ratio
        asymmetry = (c[upper] + c[lower] - 2 * c[mid]) / (c[upper] - c[lower])
        q[lower] = c[mid] + range * (asymmetry - 1) / 2
        q[upper] = q[lower] + range
        ratios[lower] = ratio
    end
    q .+= shift
    # Inputs near the largest number overflow in the arithmetic, and NaN passes the test of the
    # order below: [-1e308, 0, 1e308] for all three was converted to [NaN, 0, NaN].
    all(isfinite, q) ||
        throw(ArgumentError("the converted percentiles $q are not finite: the arithmetic of the conversion overflows for these inputs"))
    # Each pair is scaled by its own ratio: with ratios far apart an outer pair falls inside an
    # inner one, and percentiles converted from increasing ones are not increasing.
    crossed = [i for i in 1:(n - 1) if q[i] >= q[i + 1]]
    if !isempty(crossed)
        where = join(("$i and $(i + 1)" for i in crossed), ", ")
        pairs = join(("$(round(ratios[l]; sigdigits = 4)) for positions $l and $(n + 1 - l)" for l in 1:(mid - 1)), ", ")
        throw(ArgumentError("the converted percentiles $q are not increasing: they cross at positions $where. " *
                            "Each pair is scaled by its own ratio of model distances, core over CPI: $pairs. " *
                            "Check `var_cpi` and `var_core`"))
    end
    return q
end

const dec2007 = (
    description = "December 2007 Greenbook: real GDP growth in 2008, Q4 over Q4, percent",
    baseline = _BASELINE_PROBS => [0.10, 1.30, 2.50],
    scenarios = _moved(["Greater housing correction" => 0.95,
                        "Credit crunch" => -0.35,
                        "Stronger domestic demand" => 1.70,
                        "More room to grow" => 1.90,
                        "Greater cost pressure" => 1.20,
                        "Market-based federal funds rate" => 1.55]),
    excluded = ["With better export performance" => 1.90],
    blackbook = SkewT(4.214887661, 3.591812139, -2.311981546, 14.43207879),
    spf = SkewT(3.010497361, 1.525678754, -0.5742662034, 8.803071906),
    published = (blackbook = SkewT(4.2, 3.6, -2.3, 14.3), spf = SkewT(3.0, 1.5, -0.6, 8.8),
                 baseline = SkewT(1.3, 1.1, 0.0, 50.0)),
    # [P2, appendix C]: the survey's own probabilities and the third reading of the Blackbook chart.
    annual_average = (edges = collect(-2.0:1.0:6.0),
                      blackbook = [4.5, 3.5, 8.5, 18.0, 24.0, 20.5, 15.0, 5.5, 0.5, 0.0],
                      spf = [0.22, 0.44, 2.13, 7.28, 25.00, 45.02, 17.18, 2.10, 0.47, 0.16]),
)

const dec2018 = (
    description = "December 2018 Tealbook: real GDP growth and core PCE inflation in 2019, Q4 over Q4, percent",
    variables = ["GDP growth", "Core PCE inflation"],
    baseline = _BASELINE_PROBS => [1.20, 2.40, 3.90],
    baseline_inflation = _BASELINE_PROBS => [1.20, 2.00, 2.80],
    scenarios = _moved(["Financial-based recession" => -0.7,
                        "Stronger supply side" => 3.1,
                        "Greater interest rate sensitivity" => 1.5,
                        "Foreign slowdown" => 1.6]),
    excluded = ["Supply constraints" => 2.4, "Lower oil prices" => 2.4],
    joint_scenarios = _moved(["Financial-based recession" => [-0.7, 1.9],
                              "Stronger supply side" => [3.1, 2.0],
                              "Supply constraints" => [2.4, 2.6],
                              "Greater interest rate sensitivity" => [1.5, 2.0],
                              "Foreign slowdown" => [1.6, 1.7]]),
    joint_excluded = ["Lower oil prices" => [2.4, 1.9]],
    outlook_at_risk = _OAR_PROBS => [-0.03, 1.14, 2.12, 3.03, 4.01],
    tealbook_risk = _TVMR_PROBS => [0.7, 1.3, 2.5, 3.6, 4.3],
    outlook_at_risk_cpi = _OAR_PROBS => [0.24, 0.93, 1.72, 2.55, 3.34],
    var_quantiles = (cpi = [0.5501810196, 1.363340932, 2.237971364, 3.121887842, 3.892910119],
                     core_pce = [0.9657423946, 1.385997843, 1.844499774, 2.299413302, 2.708349422]),
    cpi_projection = 2.0,
    correlation = 0.004986686402,
    tealbook_risk_dof = 30.8,
    inflation_dof = 30.0,
    published = (outlook_at_risk = SkewT(2.5, 1.3, -0.3, 3.0), tealbook_risk = SkewT(2.2, 1.1, 0.4, 30.8),
                 baseline = SkewT(2.4, 1.3, 0.0, 50.0), baseline_inflation = SkewT(2.0, 0.8, 0.0, 50.0)),
)

end # module RisksAndUncertainty
