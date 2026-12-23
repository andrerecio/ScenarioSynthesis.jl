# Scenarios that cannot be told apart: docs/method/methodology.md §6.4.

# EMR between components j and k of a design, each scaled to unit mass by its sum in `sums`: 0.5
# when they coincide. Computed in Float64 at least, from sums formed in that precision, with each
# term as in `_emr`. In the design's type, a Float16 design lost its copies: the product of two
# masses of 1/8192 rounds to zero, and two identical columns of them gave 0; identical random
# columns gave 0.4964 at 1000 nodes, from the rounding of each term and of the stored sums.
function _pair_emr(M::Matrix{T}, sums::Vector{W}, j::Int, k::Int) where {T,W}
    total = zero(W)
    @inbounds for i in axes(M, 1)
        total += _harmonic(W(M[i, j]) / sums[j], W(M[i, k]) / sums[k])
    end
    return Float64(total)
end

function _redundant(design::EvaluationDesign{T}, labels::AbstractVector, atol::Real) where {T}
    0 <= atol <= 0.5 || throw(ArgumentError("atol must be between 0 and 0.5; got $atol"))
    pairs = NamedTuple{(:first, :second, :emr),Tuple{eltype(labels),eltype(labels),Float64}}[]
    K = _ncomponents(design)
    W = promote_type(T, Float64)
    sums = [sum(x -> W(x), view(design.M, :, j)) for j in 1:K]
    for j in 1:K, k in (j + 1):K
        value = _pair_emr(design.M, sums, j, k)
        value >= 0.5 - atol && push!(pairs, (first = labels[j], second = labels[k], emr = value))
    end
    # Equal up to rounding stay in the order of the components.
    return sort!(pairs; by = pair -> -round(pair.emr; digits = 12))
end

"""
    redundant(baseline, scenarios; atol = 1e-6, baseline_name = "Baseline", method = Quadrature())
    redundant(result; atol = 1e-6)
    redundant(design; atol = 1e-6)

Pairs of mixture components that cannot be told apart: those whose expected misclassification
rate against each other is within `atol` of 0.5, the value for two identical densities.

Redundant components — two scenarios with the same point forecast, or a scenario whose forecast
is the baseline's — have weights that are not separately meaningful, since the reference cannot
tell them apart. As a rule only their sum is determined by the maximum-likelihood weights, and the
posterior mode splits it evenly. The exception is the baseline and a copy of it when the
constraint that no component outweighs the baseline holds another component at the baseline's
weight: the constraint then sets their split, the baseline takes more of the sum, and the
maximum-likelihood weights give the copy none (methodology §6.4). For
`synthesize(Normal(3, 1), Normal(), [Normal(), Normal(3, 1)]; backstop = false)`, in which the
first scenario copies the baseline and the second is tied with it, the posterior mode is
`[0.498, 0.003, 0.498]` and the maximum-likelihood weights `[0.5, 0, 0.5]`. The paper leaves such
scenarios out. Nothing is left out here: the pairs are reported and the choice is yours.

Returns a vector of `(first, second, emr)`, most alike first, and empty when no pair is that
close. The components are named by the scenarios' names, or numbered for a design.

- `redundant(baseline, scenarios)`: before a synthesis, the baseline and the scenarios (as for
  [`synthesize`](@ref)) compared pair by pair, against their equal-weight mixture. `method` is
  as for `synthesize`: quadrature for one variable and for two on Gaussian copulas,
  [`MonteCarlo`](@ref) for anything else. On draws two identical densities still give 0.5,
  to rounding; other pairs are estimates.
- `redundant(result)`: the components of a [`SynthesisResult`](@ref), backstop included.
- `redundant(design)`: the components of an [`EvaluationDesign`](@ref).

`atol` is on the scale of the EMR, and the distance between two medians it stands for depends on
how the densities were built (methodology §6.4):

- a scenario against its baseline, or two shifts (`method = :shift`): 0.5 − EMR grows with the
  square of the distance. `1e-6` flags medians closer than about 0.003 standard deviations of the
  baseline, and `1e-3` medians closer than about a tenth of one, which is near the rule of the
  authors' code (forecasts less than 0.1 apart);
- two tilts on the median (the default): it grows linearly, because each density jumps at its
  median, and the faster the further the two are from the baseline's median. On the December
  2007 baseline, medians at −0.35 and −0.345 (0.004 standard deviations apart) give 7.6e-4. Two
  forecasts a tenth apart give 7.9e-4 at 1.8 and 1.9 on the December 2019 baseline (median 2.1),
  and 5.6e-3 at 1.5 and 1.6 on the December 2018 one (median 2.4).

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
                   baseline_name::AbstractString = "Baseline",
                   method::EvaluationMethod = Quadrature())
    _check_collection(scenarios, "redundant(baseline, scenarios)")
    names = String[baseline_name]
    densities = _Density[baseline]
    for (j, s) in enumerate(scenarios)
        push!(names, s isa Scenario ? s.name : "Scenario $j")
        push!(densities, _as_density(baseline, s))
    end
    densities = [d for d in densities]                 # narrowed to the type they share
    # Against their equal-weight mixture, which covers every one of them.
    design = discretize(MixtureModel(densities), densities, method)
    return _redundant(design, names, atol)
end
