# Scenarios that cannot be told apart: docs/method/methodology.md §6.4.

# EMR between components j and k of a design, each scaled to unit mass: 0.5 when they coincide.
function _pair_emr(design::EvaluationDesign, j::Int, k::Int)
    M, mass = design.M, design.mass
    total = 0.0
    @inbounds for i in axes(M, 1)
        a, b = M[i, j] / mass[j], M[i, k] / mass[k]
        a + b > 0 && (total += a * b / (a + b))
    end
    return total
end

function _redundant(design::EvaluationDesign, labels::AbstractVector, atol::Real)
    0 <= atol <= 0.5 || throw(ArgumentError("atol must be between 0 and 0.5; got $atol"))
    pairs = NamedTuple{(:first, :second, :emr),Tuple{eltype(labels),eltype(labels),Float64}}[]
    K = _ncomponents(design)
    for j in 1:K, k in (j + 1):K
        value = _pair_emr(design, j, k)
        value >= 0.5 - atol && push!(pairs, (first = labels[j], second = labels[k], emr = value))
    end
    # Equal up to rounding stay in the order of the components.
    return sort!(pairs; by = pair -> -round(pair.emr; digits = 12))
end

"""
    redundant(baseline, scenarios; atol = 1e-6, baseline_name = "Baseline")
    redundant(result; atol = 1e-6)
    redundant(design; atol = 1e-6)

Pairs of mixture components that cannot be told apart: those whose expected misclassification
rate against each other is within `atol` of 0.5, the value for two identical densities.

Redundant components — two scenarios with the same point forecast, or a scenario whose forecast
is the baseline's — have weights that are not separately meaningful: only their sum is determined
by the maximum-likelihood weights, and the posterior mode splits it evenly. The paper leaves such
scenarios out. Nothing is left out here: the pairs are reported and the choice is yours.

Returns a vector of `(first, second, emr)`, most alike first, and empty when no pair is that
close. The components are named by the scenarios' names, or numbered for a design.

- `redundant(baseline, scenarios)`: before a synthesis, the baseline and the scenarios (as for
  [`synthesize`](@ref)) compared pair by pair.
- `redundant(result)`: the components of a [`SynthesisResult`](@ref), backstop included.
- `redundant(design)`: the components of an [`EvaluationDesign`](@ref).

`atol` is on the scale of the EMR, which moves with the square of the difference between two
densities: for two scenarios given by their medians, `1e-6` flags medians closer than about 0.004
standard deviations of the baseline, and `1e-3` medians closer than about a tenth of one.
`atol = 0.5` lists every pair.

# Examples

```julia
baseline = SkewT(2.4, 1.3, 0.0, 50.0)
scenarios = [Scenario("Supply constraints"; median = 2.4), Scenario("Stronger demand"; median = 3.1)]
redundant(baseline, scenarios)     # [(first = "Baseline", second = "Supply constraints", emr = 0.5)]
```
"""
function redundant(design::EvaluationDesign; atol::Real = 1.0e-6)
    return _redundant(design, collect(1:_ncomponents(design)), atol)
end

function redundant(baseline::_Density, scenarios; atol::Real = 1.0e-6,
                   baseline_name::AbstractString = "Baseline")
    names = String[baseline_name]
    densities = _Density[baseline]
    for (j, s) in enumerate(scenarios)
        push!(names, s isa Scenario ? s.name : "Scenario $j")
        push!(densities, _as_density(baseline, s))
    end
    densities = [d for d in densities]                 # narrowed to the type they share
    # Against their equal-weight mixture, which covers every one of them.
    design = discretize(MixtureModel(densities), densities, Quadrature())
    return _redundant(design, names, atol)
end
