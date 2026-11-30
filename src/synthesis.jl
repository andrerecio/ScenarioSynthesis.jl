# The synthesis in one call, and its results: docs/method/methodology.md §2, §8 and §10.4.

"""
    SynthesisResult

Result of [`synthesize`](@ref).

# Fields

- `names`: names of the mixture components — the baseline, the scenarios, and the backstop if any.
- `reference`: the reference distribution.
- `densities`: the distribution of each component.
- `design`: the [`EvaluationDesign`](@ref) on which everything was computed.
- `mode`: the posterior-mode weights, a [`SynthesisWeights`](@ref) — the headline result.
- `mle`: the maximum-likelihood weights, typically zero for several components.
- `tilting_ess`: effective sample size of each component relative to the baseline (1 for the
  baseline itself): how far the scenario is from the baseline.
- `probs`: probabilities of the percentiles reported in the table.
- `has_backstop`: whether the last component is the backstop.

`result.mode.weights`, `result.mode.emr` and `1 - result.mode.ess` (how incomplete the scenario
set is) are the main numbers. [`summary_table`](@ref) returns everything as columns;
[`mixture`](@ref) returns the synthesis itself as a distribution.
"""
struct SynthesisResult{D<:EvaluationDesign,W<:SynthesisWeights}
    names::Vector{String}
    reference::ContinuousUnivariateDistribution
    densities::Vector{ContinuousUnivariateDistribution}
    design::D
    mode::W
    mle::W
    tilting_ess::Vector{Float64}
    probs::Vector{Float64}
    has_backstop::Bool
end

"""
    synthesize(reference, baseline, scenarios; backstop = true, method = Quadrature(),
               epsilon = default_epsilon(K), modal_baseline = true, probs = (0.15, 0.5, 0.85),
               baseline_name = "Baseline")

Scenario synthesis: weights on the `baseline` and on the alternative `scenarios` such that their
mixture is as concordant as possible with the `reference` distribution. Returns a
[`SynthesisResult`](@ref).

`reference` and `baseline` are distributions; `scenarios` is a collection of [`Scenario`](@ref)s
(distributions are accepted too and are named "Scenario 1", "Scenario 2", …). Scenarios known only
by a point forecast or a few percentiles become densities by entropic tilting of the baseline.

# Keywords

- `backstop`: `true` adds the backstop scenario built by [`backstop`](@ref); `false` adds none; a
  distribution is used as the backstop.
- `method`: how the densities are evaluated: [`Quadrature`](@ref), exact and the default, or
  [`MonteCarlo`](@ref), on draws from the reference as in the paper. The percentiles in the
  results and the distance of each scenario from the baseline are exact in both cases.
- `epsilon`: strength of the prior for the posterior-mode weights; by default `0.005 / K` with
  `K` the number of components, backstop included. See [`synthesis_weights`](@ref).
- `modal_baseline`: require that no component outweighs the baseline.
- `probs`: percentiles of each component to report.
- `baseline_name`: name of the baseline in the results.

# Examples

```julia
reference = SkewT(2.7, 2.2, -0.5, 3.4)
baseline  = SkewT(1.3, 1.1, 0.0, 50.0)
scenarios = [Scenario("Credit crunch"; median = -0.35), Scenario("Stronger demand"; median = 1.7)]
result = synthesize(reference, baseline, scenarios)
result.mode.weights          # posterior-mode weights: baseline, the two scenarios, backstop
1 - result.mode.ess          # scenario-set incompleteness
```
"""
function synthesize(reference::ContinuousUnivariateDistribution,
                    baseline::ContinuousUnivariateDistribution, scenarios;
                    backstop::Union{Bool,ContinuousUnivariateDistribution} = true,
                    method::EvaluationMethod = Quadrature(),
                    epsilon::Union{Nothing,Real} = nothing, modal_baseline::Bool = true,
                    probs = (0.15, 0.5, 0.85), baseline_name::AbstractString = "Baseline")
    levels = collect(Float64, probs)
    all(p -> 0 < p < 1, levels) ||
        throw(ArgumentError("`probs` must be strictly between 0 and 1; got $levels"))

    names = String[baseline_name]
    densities = ContinuousUnivariateDistribution[baseline]
    for (j, s) in enumerate(scenarios)
        push!(names, s isa Scenario ? s.name : "Scenario $j")
        push!(densities, _as_density(baseline, s))
    end
    has_backstop = backstop !== false
    if has_backstop
        length(densities) > 1 || throw(ArgumentError("a backstop needs at least one scenario"))
        push!(names, "Backstop")
        push!(densities, backstop === true ? _build_backstop(baseline, densities[2:end], (0.15, 0.5, 0.85)) : backstop)
    end

    design = discretize(reference, densities, method)
    K = length(densities)
    ε = epsilon === nothing ? default_epsilon(K) : epsilon
    mode = synthesis_weights(design; epsilon = ε, modal_baseline, baseline = 1)
    mle = synthesis_weights(design; epsilon = 0, modal_baseline, baseline = 1)

    # Distance of each component from the baseline: exact for a tilt of it, by quadrature otherwise.
    distance = map(densities) do d
        d === baseline ? 1.0 :
        (d isa Union{PercentileTilt,ScoreTilt} && d.baseline === baseline) ? tilting_ess(d) :
        Float64(ess(baseline, d))
    end
    return SynthesisResult(names, reference, densities, design, mode, mle, distance, levels,
                           has_backstop)
end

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

_percentile_name(p::Float64) = Symbol(_percent_label(p))

"""
    summary_table(result)

The results of a synthesis as a table: a `NamedTuple` of equally long columns, one row for each
component followed by one row for the synthesis under the maximum-likelihood weights and one under
the posterior-mode weights. It is in the layout of the tables of the paper and can be passed as it
is to `DataFrame` or `pretty_table`.

# Columns

- `name`.
- One column for each reported percentile (`P15`, `P50`, `P85` by default).
- `tilting_ess`: effective sample size relative to the baseline (`missing` for the synthesis rows).
- `ess`: effective sample size relative to the reference.
- `emr`: expected misclassification rate against the reference.
- `mle`, `mode`: maximum-likelihood and posterior-mode weights (`missing` for the synthesis rows).
"""
function summary_table(result::SynthesisResult)
    rows =[result.densities; mixture(result; weights = :mle); mixture(result; weights = :mode)]
    names = [result.names; "Synthesis (maximum likelihood)"; "Synthesis (posterior mode)"]
    percentiles = [[quantile(d, p) for d in rows] for p in result.probs]
    na = [missing, missing]
    return (; name = names,
            NamedTuple{Tuple(_percentile_name.(result.probs))}(Tuple(percentiles))...,
            tilting_ess = [result.tilting_ess; na],
            ess = [ess(result.design); result.mle.ess; result.mode.ess],
            emr = [emr(result.design); result.mle.emr; result.mode.emr],
            mle = [result.mle.weights; na],
            mode = [result.mode.weights; na])
end

redundant(result::SynthesisResult; atol::Real = 1.0e-6) = _redundant(result.design, result.names, atol)

function Base.show(io::IO, result::SynthesisResult)
    return print(io, "SynthesisResult(", length(result.densities), " components, emr = ",
                 round(result.mode.emr; digits = 4), ", ess = ", round(result.mode.ess; digits = 4), ")")
end

function Base.show(io::IO, ::MIME"text/plain", result::SynthesisResult)
    table = summary_table(result)
    K = length(result.densities)
    width = max(maximum(textwidth, table.name), 9)
    quantiles = [table[_percentile_name(p)] for p in result.probs]
    # Rounded first, so that a small negative number is not printed as "-0.00".
    cell(x, digits) = ismissing(x) ? "" : @sprintf("%.*f", digits, round(x; digits) + 0.0)

    println(io, "Scenario synthesis: ", K, " components against the reference ", result.reference)
    print(io, rpad("", width + 4))
    for p in result.probs
        print(io, lpad(string(_percentile_name(p)), 8))
    end
    println(io, lpad("ET%", 8), lpad("IS%", 8), lpad("EMR", 8), lpad("MLE", 8), lpad("Mode", 8))
    for i in 1:(K + 2)
        i == K + 1 && println(io)
        print(io, i <= K ? lpad(string(i - 1), 2) * "  " : "    ", rpad(table.name[i], width))
        for q in quantiles
            print(io, lpad(cell(q[i], 2), 8))
        end
        scaled(x) = ismissing(x) ? missing : 100x
        println(io, lpad(cell(scaled(table.tilting_ess[i]), 1), 8), lpad(cell(scaled(table.ess[i]), 1), 8),
                lpad(cell(table.emr[i], 3), 8), lpad(cell(table.mle[i], 3), 8),
                lpad(cell(table.mode[i], 3), 8))
    end
    println(io)
    println(io, "ET%: effective sample size relative to the baseline; IS%: relative to the reference;")
    println(io, "EMR: expected misclassification rate; MLE, Mode: maximum-likelihood and posterior-mode weights.")
    print(io, "Scenario-set incompleteness (100 − IS% of the synthesis, posterior mode): ",
          @sprintf("%.1f", 100 * (1 - result.mode.ess)), "%")
    tied = result.names[findall(result.mode.tied)]
    isempty(tied) || print(io, "\nHeld at the weight of the baseline: ", join(tied, ", "))
    same = redundant(result)
    isempty(same) || print(io, "\nNot distinguishable, so their weights are not separately meaningful: ",
                           join((pair.first * " = " * pair.second for pair in same), "; "))
    (result.mode.converged && result.mle.converged) || print(io, "\nThe weight search did NOT converge.")
    result.design.converged || print(io, "\nThe evaluation of the densities did NOT reach its tolerance.")
    return nothing
end
