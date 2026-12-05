# Deterministic evaluation design for two variables: docs/method/methodology.md §12.6.
#
# A joint density built from marginals and a Gaussian copula is, on a grid that is the product of
# two sets of points, a product of quantities known on each set: the marginal densities, and the
# normal scores that enter the copula. The expensive functions — the marginal c.d.f.s — are
# therefore evaluated a few hundred times and not once for every node.
#
# Each axis is cut into the pieces that the quadrature of one variable ends with for the
# marginals of that variable: refined until the masses, the misclassification rates and the
# integrals behind the effective sample sizes of the marginals have converged, and extended into
# the tails as far as those integrals need.

# Gauss–Legendre nodes on each piece of each axis, at most.
const _GRID_ORDER = 8
# A piece of an axis is used if it holds more than this share of one of the integrals of the
# marginals, a node of the grid if it holds more than `_GRID_DROP_SHARE` of the mass of a density.
const _GRID_PIECE_SHARE = 1.0e-15
const _GRID_DROP_SHARE = 1.0e-17
# The design is flagged when a density does not integrate to one within this, or when the
# outermost pieces hold more than this share of an integral.
const _GRID_TOLERANCE = 1.0e-6
# Entries of the table of masses (nodes times densities) beyond which the grid is refused.
const _GRID_MAX_ENTRIES = 60_000_000

_on_grid(d) = d isa GaussianCopulaDistribution ||
              (d isa Distributions.AbstractMixtureModel && all(_on_grid, Distributions.components(d)))

# Log density on the grid x₁ × x₂, as a matrix.
function _grid_logdensity(d::GaussianCopulaDistribution, x::NTuple{2,Vector{Float64}})
    lf = ntuple(k -> Float64[logpdf(d.marginals[k], v) for v in x[k]], 2)
    z = ntuple(k -> Float64[_normal_score(d.marginals[k], v) for v in x[k]], 2)
    # A score that is not finite where the density is: the marginal's log tail probability is
    # the logarithm of a probability that rounded to 0 or 1. Its density would be taken as zero
    # there, and an effective sample size as 0 or too high, with nothing to show for it.
    for k in 1:2, i in eachindex(x[k])
        isfinite(lf[k][i]) && !isfinite(z[k][i]) &&
            throw(ArgumentError("the normal score of marginal $k, a $(nameof(typeof(d.marginals[k]))), is not " *
                                "finite at $(x[k][i]), where its log density is $(lf[k][i]): its logcdf or " *
                                "logccdf there is the logarithm of a probability that rounds to 0 or 1. A " *
                                "two-variable grid needs marginals whose log tail probabilities stay accurate."))
    end
    a11, a12, a22 = d.form[1, 1], d.form[1, 2], d.form[2, 2]
    out = Matrix{Float64}(undef, length(x[1]), length(x[2]))
    @inbounds for j in eachindex(x[2]), i in eachindex(x[1])
        z1, z2 = z[1][i], z[2][j]
        l = lf[1][i] + lf[2][j]
        out[i, j] = (l == -Inf || !isfinite(z1) || !isfinite(z2)) ? -Inf :
                    l - (d.logdet + a11 * z1^2 + 2 * a12 * z1 * z2 + a22 * z2^2) / 2
    end
    return out
end

function _grid_logdensity(d::Distributions.AbstractMixtureModel, x::NTuple{2,Vector{Float64}})
    parts, prior = Distributions.components(d), Distributions.probs(d)
    out = fill(-Inf, length(x[1]), length(x[2]))
    for (part, weight) in zip(parts, prior)
        weight > 0 || continue
        l = _grid_logdensity(part, x)
        logw = log(weight)
        @inbounds for i in eachindex(out)
            a, b = out[i], l[i] + logw
            out[i] = a == -Inf ? b : b == -Inf ? a : max(a, b) + log1p(exp(-abs(a - b)))
        end
    end
    return out
end

# The pieces of one axis: those of the quadrature of the marginals that hold a share of the mass
# of a density or of an integral ∫ p_j² / p that is finite. Returned with the components whose
# integral is not. The breakpoints are those of both axes: each axis takes those in its range.
function _axis_pieces(reference, components, method::Quadrature)
    K = length(components)
    acc = _quadrature(reference, components, method; keep = true, clip = true)
    divergent = [!isfinite(acc.C[j, j]) for j in 1:K]
    pieces = NTuple{2,Float64}[]
    for P in acc.panels
        used = any(m -> P.q[m] > _GRID_PIECE_SHARE * acc.q[m], 1:(K + 1)) ||
               any(j -> !divergent[j] && P.q[2K + 1 + j] > _GRID_PIECE_SHARE * acc.C[j, j], 1:K)
        used && push!(pieces, (P.a, P.b))
    end
    isempty(pieces) && throw(ArgumentError("the densities have no mass to integrate over"))
    return sort!(pieces), divergent, acc.converged
end

# Gauss–Legendre rule on each piece.
function _composite_rule(pieces::Vector{NTuple{2,Float64}}, order::Int)
    gx, gw = gauss(order)
    x = Float64[]
    w = Float64[]
    for (a, b) in pieces
        half, mid = (b - a) / 2, (a + b) / 2
        append!(x, mid .+ half .* gx)
        append!(w, half .* gw)
    end
    return x, w
end

# Mass of each density, the cross moments ∫ p_j p_k / p, and the largest share of any of them
# that lies on the outermost pieces. The moments are formed in logs: the reference can underflow
# where they are not small.
function _grid_integrals(logmass::Vector{Matrix{Float64}}, outer::BitMatrix, divergent::BitVector)
    K = length(logmass) - 1
    totals = zeros(K + 1)
    edge = 0.0
    for c in 1:(K + 1)
        l = logmass[c]
        total = far = 0.0
        @inbounds for i in eachindex(l)
            term = exp(l[i])
            total += term
            outer[i] && (far += term)
        end
        totals[c] = total
        total > 0 && (edge = max(edge, far / total))
    end
    C = zeros(K, K)
    lp = logmass[1]
    for k in 1:K, j in 1:k
        lj, lk = logmass[j + 1], logmass[k + 1]
        total = far = 0.0
        @inbounds for i in eachindex(lp)
            a = lj[i] + lk[i]
            a == -Inf && continue
            term = exp(a - lp[i])
            total += term
            outer[i] && (far += term)
        end
        C[j, k] = C[k, j] = total
        j == k && isfinite(total) && !divergent[j] && (edge = max(edge, far / total))
    end
    # The integral for a marginal is a lower bound on the joint one: infinite if that is.
    for j in 1:K
        divergent[j] && (C[j, j] = Inf)
    end
    return totals, C, edge
end

# Nodes that hold more than a floor of the mass of some density.
function _grid_keep(logmass::Vector{Matrix{Float64}}, floor::Vector{Float64})
    keep = Int[]
    @inbounds for i in eachindex(logmass[1])
        for c in eachindex(logmass)
            if logmass[c][i] > floor[c]
                push!(keep, i)
                break
            end
        end
    end
    return keep
end

function discretize(reference::ContinuousMultivariateDistribution,
                    components::Union{AbstractVector,Tuple}, method::Quadrature)
    K = length(components)
    K >= 1 || throw(ArgumentError("at least one component is needed"))
    d = length(reference)
    all(c -> c isa ContinuousMultivariateDistribution && length(c) == d, components) ||
        throw(ArgumentError("the components must be continuous distributions of the same $d variables as the reference"))
    d == 2 ||
        throw(ArgumentError("quadrature is for one or two variables; for $d use `MonteCarlo`, which works in any dimension"))
    (_on_grid(reference) && all(_on_grid, components)) ||
        throw(ArgumentError("quadrature in two variables needs `GaussianCopulaDistribution`s (or mixtures of them); use `MonteCarlo` for other distributions"))

    order = min(method.order, _GRID_ORDER)
    axis = Quadrature(; rtol = method.rtol, order, breakpoints = method.breakpoints)
    divergent = falses(K)
    converged = true
    rules = NTuple{2,Vector{Float64}}[]
    for k in 1:2
        pieces, diverges, done = _axis_pieces(_marginal(reference, k),
                                              [_marginal(c, k) for c in components], axis)
        divergent .|= diverges
        converged &= done
        push!(rules, _composite_rule(pieces, order))
    end
    x = (rules[1][1], rules[2][1])
    w = (rules[1][2], rules[2][2])
    n1, n2 = length(x[1]), length(x[2])
    n1 * n2 * (K + 1) <= _GRID_MAX_ENTRIES ||
        throw(ArgumentError("the grid would have $n1 × $n2 nodes for $(K + 1) densities; use `MonteCarlo`, or `Quadrature` with a lower `order` or a larger `rtol`"))

    # Log of the mass of every density on every node, the reference first.
    logweight = [log(w[1][i]) + log(w[2][j]) for i in 1:n1, j in 1:n2]
    logmass = Matrix{Float64}[]
    for c in 0:K
        l = _grid_logdensity(c == 0 ? reference : components[c], x)
        any(v -> isnan(v) || v == Inf, l) &&
            throw(ArgumentError("a density is not finite at a node of the grid"))
        push!(logmass, l .+= logweight)
    end

    # The outermost piece of each axis: what it holds says whether the grid reaches far enough.
    outer = falses(n1, n2)
    outer[1:order, :] .= true
    outer[(n1 - order + 1):n1, :] .= true
    outer[:, 1:order] .= true
    outer[:, (n2 - order + 1):n2] .= true

    totals, C, edge = _grid_integrals(logmass, outer, divergent)
    all(>(0), totals) || throw(ArgumentError("a density has no mass on the grid"))
    keep = _grid_keep(logmass, log.(_GRID_DROP_SHARE .* totals))
    β = exp.(logmass[1][keep])
    M = Matrix{Float64}(undef, length(keep), K)
    for j in 1:K
        M[:, j] = exp.(logmass[j + 1][keep])
    end
    nodes = [[x[1][(i - 1) % n1 + 1], x[2][(i - 1) ÷ n1 + 1]] for i in keep]
    mass = totals[2:end]

    converged &= all(t -> abs(t - 1) <= _GRID_TOLERANCE, totals) && edge <= _GRID_TOLERANCE
    converged ||
        @warn "Quadrature in two variables did not reach its accuracy: a density does not integrate to one on the grid, or the outermost pieces still matter. The design is returned with `converged = false`." masses = totals outermost = edge
    return EvaluationDesign(nodes, β, M, mass, copy(mass), totals[1], C, converged)
end
