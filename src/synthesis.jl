# The synthesis in one call, and its results: docs/method/methodology.md §2, §8 and §10.4.

"""
    SynthesisResult

Result of [`synthesize`](@ref).

# Fields

- `names`: names of the mixture components — the baseline if there is one, the scenarios, and
  the backstop if any.
- `reference`: the reference distribution.
- `densities`: the distribution of each component.
- `design`: the [`EvaluationDesign`](@ref) on which everything was computed.
- `mode`: the posterior-mode weights, a [`SynthesisWeights`](@ref) — the headline result.
- `mle`: the maximum-likelihood weights, typically zero for several components.
- `tilting_ess`: effective sample size of each component relative to the baseline (1 for the
  baseline itself): how far the scenario is from the baseline. Exact for one variable and for
  two on `GaussianCopulaDistribution`s; otherwise estimated on draws from the baseline with the
  `method` of the synthesis. Empty when there is no baseline.
- `probs`: probabilities of the percentiles reported in the table.
- `has_baseline`: whether the first component is a baseline. It is not for a synthesis of
  scenarios alone, `synthesize(reference, scenarios)`: no component is then set apart, and the
  `baseline` that `mode` and `mle` carry stands for nothing.
- `has_backstop`: whether the last component is the backstop.
- `variables`: names of the outcome variables, one for a synthesis of one variable.

`result.mode.weights`, `result.mode.emr` and `1 - result.mode.ess` (how incomplete the scenario
set is) are the main numbers. [`summary_table`](@ref) returns everything as columns;
[`mixture`](@ref) returns the synthesis itself as a distribution;
[`residual_divergence`](@ref) is the distance of the synthesis from the reference.
"""
struct SynthesisResult{D<:EvaluationDesign,W<:SynthesisWeights}
    names::Vector{String}
    reference::_Density
    densities::Vector{<:_Density}
    design::D
    mode::W
    mle::W
    tilting_ess::Vector{Float64}
    probs::Vector{Float64}
    has_baseline::Bool
    has_backstop::Bool
    variables::Vector{String}
end

# The probabilities of the percentiles to report.
function _report_levels(probs)
    levels = _float_vector(probs)
    all(p -> 0 < p < 1, levels) ||
        throw(ArgumentError("`probs` must be strictly between 0 and 1; got $levels"))
    return levels
end

# The names of the `n` outcome variables: those given, or their numbers. The columns of the
# table are named from them and from the percentiles `levels`.
function _variable_names(variables, n::Int, levels::Vector{Float64})
    labels = variables === nothing ? (n == 1 ? [""] : string.(1:n)) :
             variables isa Union{AbstractString,Symbol} ? [string(variables)] : [string(v) for v in variables]
    length(labels) == n || throw(DimensionMismatch("$n variables but $(length(labels)) names"))
    # Two columns of the same name would make the table fail.
    columns = [length(labels) > 1 ? _percent_label(p) * "_" * v : _percent_label(p) for v in labels for p in levels]
    allunique(columns) ||
        throw(ArgumentError("two percentile columns would have the same name, $(first(c for c in columns if count(==(c), columns) > 1)): give distinct `probs` (to six decimals of a percent) and distinct `variables`"))
    # Without percentiles there are no columns to tell two names apart: ["x", "x"] was accepted.
    allunique(labels) || throw(ArgumentError("the names of the variables must be distinct; got $labels"))
    return labels
end

"""
    synthesize(reference, baseline, scenarios; backstop = true, method = Quadrature(),
               epsilon = default_epsilon(K), modal_baseline = true, probs = (0.15, 0.5, 0.85),
               baseline_name = "Baseline", variables = nothing)

Scenario synthesis: weights on the `baseline` and on the alternative `scenarios` such that their
mixture is as concordant as possible with the `reference` distribution. Returns a
[`SynthesisResult`](@ref).

`reference` and `baseline` are distributions; `scenarios` is a collection of [`Scenario`](@ref)s
(distributions are accepted too and are named "Scenario 1", "Scenario 2", …). Scenarios known only
by a point forecast or a few percentiles become densities by entropic tilting of the baseline, or,
if they were defined with `method = :shift`, by moving the baseline to the forecast.

For several outcome variables at once — growth and inflation, say — `reference` and `baseline`
are joint distributions of the same variables, such as [`GaussianCopulaDistribution`](@ref)s, and
each scenario is a joint distribution or a point forecast for every variable
(`Scenario(name; median = [1.6, 1.7], method = :shift)`).

A set of scenarios with no baseline among them is synthesised by the method without that
argument, `synthesize(reference, scenarios)`, documented below.

# Keywords

- `backstop`: `true` adds the backstop scenario built by [`backstop`](@ref), which needs at
  least one scenario; `false` adds none; a distribution is used as the backstop, with or without
  scenarios. A backstop built from a single tilted scenario, or from scenarios whose widest one
  is also the middle one, is that scenario again: a warning says so (see [`backstop`](@ref)).
- `method`: how the densities are evaluated: [`Quadrature`](@ref), exact and the default, or
  [`MonteCarlo`](@ref), on draws from the reference as in the paper. The percentiles in the
  results are exact in both cases, and so is the distance of each scenario from the baseline for
  one variable and for two on `GaussianCopulaDistribution`s; otherwise that distance is
  estimated on draws from the baseline with `method`. Quadrature covers one variable, and two
  when the distributions are `GaussianCopulaDistribution`s; anything else needs `MonteCarlo`.
- `epsilon`: strength of the prior for the posterior-mode weights; by default `0.005 / K` with
  `K` the number of components, backstop included. See [`synthesis_weights`](@ref).
- `modal_baseline`: require that no component outweighs the baseline.
- `probs`: percentiles of each component to report: a number or a collection of numbers,
  distinct to six decimals of a percent (their columns are named `P15`, `P2.5`, …).
- `baseline_name`: name of the baseline in the results.
- `variables`: names of the outcome variables, strings or symbols, used in the columns of the
  table when there are several (`["growth", "inflation"]` gives `P50_growth`, `P50_inflation`,
  …; by default they are numbered). They must be distinct.

# Examples

```julia
reference = SkewT(2.7, 2.2, -0.5, 3.4)
baseline  = SkewT(1.3, 1.1, 0.0, 50.0)
scenarios = [Scenario("Credit crunch"; median = -0.35), Scenario("Stronger demand"; median = 1.7)]
result = synthesize(reference, baseline, scenarios)
result.mode.weights          # posterior-mode weights: baseline, the two scenarios, backstop
1 - result.mode.ess          # scenario-set incompleteness

# As in Adrian, Giannone, Luciani and West (2026): scenarios as the baseline moved, no backstop.
moved = [Scenario("Credit crunch"; median = -0.35, method = :shift),
         Scenario("Stronger demand"; median = 1.7, method = :shift)]
synthesize(reference, baseline, moved; backstop = false)
```
"""
function synthesize(reference::_Density, baseline::_Density, scenarios;
                    backstop::Union{Bool,_Density} = true,
                    method::EvaluationMethod = Quadrature(),
                    epsilon::Union{Nothing,Real} = nothing, modal_baseline::Bool = true,
                    probs = (0.15, 0.5, 0.85), baseline_name::AbstractString = "Baseline",
                    variables = nothing)
    _check_collection(scenarios, "synthesize(reference, baseline, scenarios)")
    levels = _report_levels(probs)
    Kind = baseline isa ContinuousUnivariateDistribution ? ContinuousUnivariateDistribution :
           ContinuousMultivariateDistribution
    (reference isa Kind && length(reference) == length(baseline)) ||
        throw(ArgumentError("the reference and the baseline must be distributions of the same variables"))
    backstop isa Bool || (backstop isa Kind && length(backstop) == length(baseline)) ||
        throw(ArgumentError("the backstop must be a distribution of the same variables as the baseline"))
    labels = _variable_names(variables, length(baseline), levels)

    names = String[baseline_name]
    densities = Kind[baseline]
    for (j, s) in enumerate(scenarios)
        push!(names, s isa Scenario ? s.name : "Scenario $j")
        push!(densities, _as_density(baseline, s))
    end
    has_backstop = backstop !== false
    if has_backstop
        push!(names, "Backstop")
        push!(densities, backstop === true ? _build_backstop(baseline, densities[2:end], (0.15, 0.5, 0.85)) : backstop)
    end
    _warn_repeated_names(names)

    design = discretize(reference, densities, method)
    K = length(densities)
    backstop === true && _warn_copied_backstop(design, names)
    ε = epsilon === nothing ? default_epsilon(K) : epsilon
    mode = synthesis_weights(design; epsilon = ε, modal_baseline, baseline = 1)
    mle = synthesis_weights(design; epsilon = 0, modal_baseline, baseline = 1)

    # Distance of each component from the baseline: exact for a tilt of it, by quadrature where
    # that exists, otherwise on draws from the baseline with `method` (`_distance_method`), which
    # uses up its random number generator.
    distance = map(densities) do d
        d === baseline ? 1.0 :
        (d isa Union{PercentileTilt,ScoreTilt} && d.baseline === baseline) ? tilting_ess(d) :
        Float64(ess(baseline, d; method = _distance_method(baseline, d, method)))
    end
    return SynthesisResult(names, reference, densities, design, mode, mle, distance, levels,
                           true, has_backstop, labels)
end

"""
    synthesize(reference, scenarios; method = Quadrature(), epsilon = default_epsilon(K),
               probs = (0.15, 0.5, 0.85), variables = nothing)

Scenario synthesis without a baseline: weights on the `scenarios` alone, such that their mixture
is as concordant as possible with the `reference` distribution. It is for a set of scenarios none
of which is a central projection. Returns a [`SynthesisResult`](@ref) with
`has_baseline == false`.

No scenario is set apart. The weights are free of the constraint that keeps a baseline at least
as heavy as every scenario, and they are the same in whatever order the scenarios are given. With
a baseline, `modal_baseline = false` and `backstop = false` give the same weights, but the first
component is still presented as the baseline.

What the method builds from a baseline is not there:

- Every scenario is a distribution of its own, or a [`Scenario`](@ref) that holds one
  (`Scenario(name, distribution)`). A scenario known by a point forecast, percentiles or scores
  is refused: it becomes a density only on a baseline. A point forecast can still be given a
  density by moving a distribution of one's choice to it, with [`location_shift`](@ref).
- There is no backstop, which is a tilt of the baseline. A wide density of one's own choice is
  one more scenario.
- No effective sample size relative to the baseline: `tilting_ess` is empty, and its column in
  [`summary_table`](@ref) holds `missing`.

The keywords `method`, `epsilon`, `probs` and `variables` are those of the synthesis with a
baseline; `K` is the number of scenarios. For several outcome variables the reference and the
scenarios are joint distributions of the same variables.

# Examples

```julia
reference = fit_skewt([0.10, 0.25, 0.50, 0.75, 0.90] => [2.0, 2.6, 3.2, 3.9, 4.8]).distribution
scenarios = [Scenario("A", SkewT(2.6, 0.6, 0.0, 50.0)), Scenario("B", SkewT(3.3, 0.6, 0.0, 50.0)),
             Scenario("C", SkewT(4.2, 0.8, 0.0, 50.0))]
result = synthesize(reference, scenarios)
result.mode.weights          # posterior-mode weights of A, B and C
1 - result.mode.ess          # scenario-set incompleteness
```
"""
function synthesize(reference::_Density, scenarios; method::EvaluationMethod = Quadrature(),
                    epsilon::Union{Nothing,Real} = nothing, probs = (0.15, 0.5, 0.85),
                    variables = nothing)
    # One distribution in the place of the scenarios is most likely a baseline whose scenarios
    # were left out: iterating it would fail with a MethodError that says nothing of the kind.
    scenarios isa Union{_Density,Scenario} &&
        throw(ArgumentError("`synthesize(reference, scenarios)` takes a collection of scenarios; got a single $(scenarios isa Scenario ? "Scenario" : "distribution"). With a baseline the call is `synthesize(reference, baseline, scenarios)`"))
    levels = _report_levels(probs)
    Kind = reference isa ContinuousUnivariateDistribution ? ContinuousUnivariateDistribution :
           ContinuousMultivariateDistribution
    labels = _variable_names(variables, length(reference), levels)

    names = String[]
    densities = Kind[]
    for (j, s) in enumerate(scenarios)
        push!(names, s isa Scenario ? s.name : "Scenario $j")
        push!(densities, _own_density(reference, s, names[end]))
    end
    isempty(densities) &&
        throw(ArgumentError("a synthesis without a baseline needs at least one scenario"))
    _warn_repeated_names(names)

    design = discretize(reference, densities, method)
    ε = epsilon === nothing ? default_epsilon(length(densities)) : epsilon
    mode = synthesis_weights(design; epsilon = ε, modal_baseline = false)
    mle = synthesis_weights(design; epsilon = 0, modal_baseline = false)
    return SynthesisResult(names, reference, densities, design, mode, mle, Float64[], levels,
                           false, false, labels)
end

# The density of a scenario that has one of its own, of the variables of the reference: without
# a baseline there is nothing to tilt or to move. Passed to `scenario_density` with the reference
# in the baseline's place, a scenario known by its median would have come out as a tilt of the
# reference.
function _own_density(reference::_Density, s, name::AbstractString)
    d = s isa Scenario ? s.spec : s
    s isa Scenario && !(d isa _Density) &&
        throw(ArgumentError("scenario \"$name\" is known by a point forecast, percentiles or scores, which become a density only on a baseline: give its distribution, `Scenario(name, distribution)`, or a baseline, `synthesize(reference, baseline, scenarios)`"))
    d isa _Density ||
        throw(ArgumentError("expected a continuous distribution, or a Scenario that holds one; got $(typeof(s))"))
    univariate = d isa ContinuousUnivariateDistribution
    (univariate == (reference isa ContinuousUnivariateDistribution) && length(d) == length(reference)) ||
        throw(ArgumentError("scenario \"$name\" must be a distribution of the same variables as the reference: it is a $(univariate ? "univariate" : "multivariate") distribution of $(length(d)), the reference a $(reference isa ContinuousUnivariateDistribution ? "univariate" : "multivariate") one of $(length(reference))"))
    return d
end

# How the distance from the baseline is computed: by quadrature wherever it exists, otherwise by
# the method of the synthesis.
_distance_method(::ContinuousUnivariateDistribution, d, method) = Quadrature()
_distance_method(baseline::ContinuousMultivariateDistribution, d, method) =
    (length(baseline) == 2 && _on_grid(baseline) && _on_grid(d)) ? Quadrature() : method

_weights(result::SynthesisResult, kind::Symbol) =
    kind === :mode ? result.mode : kind === :mle ? result.mle :
    throw(ArgumentError("weights must be :mode or :mle; got :$kind"))

"""
    mixture(result; weights = :mode)

The synthesis as a distribution: the mixture of the component densities of `result` with the
posterior-mode weights (`weights = :mode`) or the maximum-likelihood weights (`:mle`). The usual
functions apply — `pdf`, `cdf`, `quantile`, `rand`.
"""
mixture(result::SynthesisResult; weights::Symbol = :mode) =
    MixtureModel(result.densities, _weights(result, weights).weights)

"""
    residual_divergence(result; weights = :mode)

How far the synthesis is from the reference: `0.5` minus its expected misclassification rate, the
measure of Adrian, Giannone, Luciani and West (2026). It is zero when the scenario set spans the
reference exactly; a large value says that it does not. A small value establishes the numerical
fit, not that the scenarios cover the risks in an economic sense.

`1 - result.mode.ess`, the incompleteness measure of the 2025 paper, usually moves with it, on a
scale that is easier to read: the misclassification rate flattens near one half. They are
different functionals, though, and can rank two syntheses differently: for December 2018 the one
against the Tealbook's own reference has the smaller residual divergence (0.011 against 0.017
for the one against the Outlook-at-Risk) and the larger `1 - ess` (34% against 9%).
"""
residual_divergence(result::SynthesisResult; weights::Symbol = :mode) =
    0.5 - _weights(result, weights).emr

_percentile_name(p::Float64) = Symbol(_percent_label(p))

# Percentile columns of the table: one for each probability, and for each variable if several.
function _percentile_columns(result::SynthesisResult, rows)
    columns = Pair{Symbol,Vector{Union{Missing,Float64}}}[]
    several = length(result.variables) > 1
    for (k, variable) in enumerate(result.variables), p in result.probs
        name = several ? Symbol(_percent_label(p), "_", variable) : _percentile_name(p)
        marginals = [_marginal(d, k) for d in rows]
        push!(columns, name => Union{Missing,Float64}[m === nothing ? missing : quantile(m, p) for m in marginals])
    end
    return columns
end

"""
    summary_table(result)

The results of a synthesis as a table: a `NamedTuple` of equally long columns, one row for each
component followed by one row for the synthesis under the maximum-likelihood weights and one under
the posterior-mode weights. It is in the layout of the tables of the paper and can be passed as it
is to `DataFrame` or `pretty_table`.

# Columns

- `name`.
- One column for each reported percentile (`P15`, `P50`, `P85` by default). With several
  variables there is one for each percentile of each variable, named with the variable after an
  underscore (`P50_1`, `P50_2`, or `P50_growth` if the synthesis was given `variables`).
- `tilting_ess`: effective sample size relative to the baseline (`missing` for the synthesis rows,
  and in every row of a synthesis without a baseline).
- `ess`: effective sample size relative to the reference.
- `emr`: expected misclassification rate against the reference.
- `mle`, `mode`: maximum-likelihood and posterior-mode weights (`missing` for the synthesis rows).
"""
function summary_table(result::SynthesisResult)
    rows =[result.densities; mixture(result; weights = :mle); mixture(result; weights = :mode)]
    names = [result.names; "Synthesis (maximum likelihood)"; "Synthesis (posterior mode)"]
    columns = _percentile_columns(result, rows)
    percentiles = [all(!ismissing, c) ? Vector{Float64}(c) : c for c in last.(columns)]
    na = [missing, missing]
    # The same column, of the same type, with and without a baseline.
    distance = result.has_baseline ? [result.tilting_ess; na] :
               Vector{Union{Missing,Float64}}(missing, length(rows))
    return (; name = names,
            NamedTuple{Tuple(first.(columns))}(Tuple(percentiles))...,
            tilting_ess = distance,
            ess = [ess(result.design); result.mle.ess; result.mode.ess],
            emr = [emr(result.design); result.mle.emr; result.mode.emr],
            mle = [result.mle.weights; na],
            mode = [result.mode.weights; na])
end

redundant(result::SynthesisResult; atol::Real = 1.0e-6) = _redundant(result.design, result.names, atol)

function Base.show(io::IO, result::SynthesisResult)
    return print(io, "SynthesisResult(", length(result.densities), " components",
                 result.has_baseline ? "" : " without a baseline", ", emr = ",
                 round(result.mode.emr; digits = 4), ", ess = ", round(result.mode.ess; digits = 4), ")")
end

function Base.show(io::IO, ::MIME"text/plain", result::SynthesisResult)
    table = summary_table(result)
    K = length(result.densities)
    width = max(maximum(textwidth, table.name), 9)
    labels = string.(collect(keys(table))[2:(1 + length(result.probs) * length(result.variables))])
    quantiles = [table[Symbol(label)] for label in labels]
    widths = [max(8, textwidth(label) + 2) for label in labels]
    # Rounded first, so that a small negative number is not printed as "-0.00".
    cell(x, digits) = ismissing(x) ? "" : @sprintf("%.*f", digits, round(x; digits) + 0.0)

    # Without a baseline: no component numbered 0, and no column of distances from it.
    based = result.has_baseline
    println(io, "Scenario synthesis", based ? "" : " without a baseline", ": ", K,
            " components against the reference ", result.reference)
    print(io, rpad("", width + 4))
    for (label, w) in zip(labels, widths)
        print(io, lpad(label, w))
    end
    println(io, based ? lpad("ET%", 8) : "", lpad("IS%", 8), lpad("EMR", 8), lpad("MLE", 8), lpad("Mode", 8))
    for i in 1:(K + 2)
        i == K + 1 && println(io)
        print(io, i <= K ? lpad(string(based ? i - 1 : i), 2) * "  " : "    ", rpad(table.name[i], width))
        for (q, w) in zip(quantiles, widths)
            print(io, lpad(cell(q[i], 2), w))
        end
        scaled(x) = ismissing(x) ? missing : 100x
        println(io, based ? lpad(cell(scaled(table.tilting_ess[i]), 1), 8) : "",
                lpad(cell(scaled(table.ess[i]), 1), 8),
                lpad(cell(table.emr[i], 3), 8), lpad(cell(table.mle[i], 3), 8),
                lpad(cell(table.mode[i], 3), 8))
    end
    println(io)
    println(io, based ? "ET%: effective sample size relative to the baseline; IS%: relative to the reference;" :
                        "IS%: effective sample size relative to the reference;")
    println(io, "EMR: expected misclassification rate; MLE, Mode: maximum-likelihood and posterior-mode weights.")
    print(io, "Scenario-set incompleteness (100 − IS% of the synthesis, posterior mode): ",
          @sprintf("%.1f", 100 * (1 - result.mode.ess)), "%")
    tied = result.names[findall(result.mode.tied)]
    isempty(tied) || print(io, "\nHeld at the weight of the baseline: ", join(tied, ", "))
    same = redundant(result)
    isempty(same) || print(io, "\nNot distinguishable, so their weights are not separately meaningful: ",
                           join((pair.first * " = " * pair.second for pair in same), "; "))
    # The data cannot split the weight of the baseline and a copy of it. Where the constraint
    # holds a component at the baseline's weight it does, and not evenly (methodology §6.4).
    # Holding none, the constraint splits nothing: an uneven split is then the data's, of a near
    # copy that `redundant` counts as a copy. Without that condition the line was printed with
    # the constraint off, and with it on for a shift of 0.002 standard deviations that the data
    # split 0.542 to 0.458, with nothing tied.
    if result.mode.modal_baseline && any(result.mode.tied)
        b, w = result.mode.baseline, result.mode.weights
        uneven = [pair.first == b ? pair.second : pair.first
                  for pair in redundant(result.design) if b in (pair.first, pair.second)]
        filter!(j -> !isapprox(w[j], w[b]; rtol = 1.0e-6), uneven)
        isempty(uneven) ||
            print(io, "\n", result.names[b], " and ", join(result.names[uneven], ", "),
                  " are split by the constraint, not evenly: the weight of the baseline caps those held at it.")
    end
    (result.mode.converged && result.mle.converged) || print(io, "\nThe weight search did NOT converge.")
    result.design.converged || print(io, "\nThe evaluation of the densities did NOT reach its tolerance.")
    return nothing
end

# A backstop built from the scenarios can be one of them: a median tilt is reproduced exactly by
# tilting the baseline to its own 15th, 50th and 85th percentiles, and so is the widest scenario
# when it is also the middle one. The two then share one weight, each capped by the baseline's,
# and a weight on the backstop says nothing about what the scenarios miss. The test is on the
# design: the same masses at every node, to rounding (the two are built by different routes).
function _warn_copied_backstop(design::EvaluationDesign, names::Vector{String})
    M = design.M
    K = size(M, 2)
    top = maximum(view(M, :, K))
    for j in 2:(K - 1)
        if all(i -> abs(M[i, j] - M[i, K]) <= 1.0e-8 * top, axes(M, 1))
            @warn "The backstop is the same density as the scenario \"$(names[j])\": the percentiles it is built from are that scenario's own. The two share a weight, each held below the baseline's, and a weight on the backstop does not signal an incomplete set here. Pass `backstop = false` to leave it out."
        end
    end
    return nothing
end
