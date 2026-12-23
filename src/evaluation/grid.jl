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
# the tails as far as those integrals need. A cell of the grid, a piece of each axis, is then
# compared with its four quarters and refined where the two disagree, as a piece is in one
# variable: the joint integrands can change much faster than the marginal ones.

# Gauss–Legendre nodes on each piece of each axis, at most.
const _GRID_ORDER = 8
# A piece of an axis is used if it holds more than this share of one of the integrals of the
# marginals. The nodes of a cell of the grid are kept if the cell holds more than
# `_GRID_DROP_SHARE` times the tolerance of the mass of a density or of a misclassification rate.
const _GRID_PIECE_SHARE = 1.0e-15
const _GRID_DROP_SHARE = 1.0e-5
# The design is flagged when a density does not integrate to one within this, or ten times
# `rtol` if that is larger, or when the outermost pieces hold more than that share of an integral.
const _GRID_TOLERANCE = 1.0e-6
# Entries of the table of masses (nodes times densities) beyond which the grid is refused, and
# beyond which its cells are no longer refined.
const _GRID_MAX_ENTRIES = 60_000_000
# Halvings of a cell, at most.
const _GRID_MAX_DEPTH = 8
# Within this many interquartile ranges of a finite end of a marginal's support, a tail towards
# that end that rounds to 0 is taken from the density (`_score_near_end`).
const _GRID_NEAR_END = 1.0e-8
# A cell is compared with its quarters unless every integral it holds is below this share of the
# tolerance on that integral.
const _GRID_CHECK_SHARE = 1.0e-3

_on_grid(d) = d isa GaussianCopulaDistribution ||
              (d isa Distributions.AbstractMixtureModel && all(_on_grid, Distributions.components(d)))

# A density on the grid is a sum of copula distributions with weights: its parts, each with the
# logarithm of its weight and the constants of its log density.
struct _GridPart
    copula::GaussianCopulaDistribution
    logw::Float64
    a11::Float64
    a12::Float64
    a22::Float64
    logdet::Float64
    medians::NTuple{2,Float64}         # of the marginals: which tail gives the normal score
end

function _grid_parts!(parts::Vector{_GridPart}, d::GaussianCopulaDistribution, logw::Float64)
    medians = (Float64(quantile(d.marginals[1], 0.5)), Float64(quantile(d.marginals[2], 0.5)))
    push!(parts, _GridPart(d, logw, d.form[1, 1], d.form[1, 2], d.form[2, 2], d.logdet, medians))
    return parts
end

function _grid_parts!(parts::Vector{_GridPart}, d::Distributions.AbstractMixtureModel, logw::Float64)
    for (part, weight) in zip(Distributions.components(d), Distributions.probs(d))
        weight > 0 && _grid_parts!(parts, part, logw + log(weight))
    end
    return parts
end

# The terms of the log density of each part that depend on variable k only, at the points x: the
# log density of the marginal and the normal score. Parts with the same marginal share them.
function _axis_terms(parts::Vector{_GridPart}, k::Int, x::Vector{Float64})
    lf = Vector{Vector{Float64}}(undef, length(parts))
    z = Vector{Vector{Float64}}(undef, length(parts))
    done = IdDict{Any,Int}()
    for (p, part) in enumerate(parts)
        m = part.copula.marginals[k]
        q = get(done, m, 0)
        if q > 0
            lf[p], z[p] = lf[q], z[q]
            continue
        end
        done[m] = p
        lf[p] = Float64[logpdf(m, v) for v in x]
        # Above the median `_normal_score` takes the upper tail, after computing the lower one.
        med = part.medians[k]
        z[p] = Float64[v > med ? norminvlogccdf(_logccdf(m, v)) : _normal_score(m, v) for v in x]
        # A score that is not finite where the density is: the marginal's log tail probability is
        # -Inf, or too small for the normal quantile function (below -9.7e89). Its density
        # would be taken as zero there, and an effective sample size as 0 or too high, with
        # nothing to show for it. At an end of the support or beyond it a tail probability of 0
        # is exact: such a node, one of those that round onto the end of a piece a unit in the
        # last place wide, has density 0. Just inside a finite end the tail is taken from the
        # density (`_score_near_end`), and elsewhere the marginal is refused.
        for i in eachindex(x)
            (isfinite(lf[p][i]) && !isfinite(z[p][i])) || continue
            if _at_end(m, x[i])
                lf[p][i] = -Inf
            else
                z[p][i] = _score_near_end(m, k, x[i], x[i] > med, lf[p][i])
            end
        end
    end
    return lf, z
end

_at_end(m, v::Float64) = (v >= maximum(m) && _logccdf(m, v) == -Inf) ||
                         (v <= minimum(m) && _logcdf(m, v) == -Inf)

# The normal score at a node v inside the support where the tail towards a finite end is -Inf
# though the density is not 0: the upper tail above the median, the lower one below it. Next to
# the end that is a rounding of the outcome or of the distribution function, not a tail that
# small: (v - μ) / σ rounds onto the end of the distribution that `location_shift` or `d + c`
# moved (Beta(2, 1) - 1 on the 5.6e-17 below 0), or the two c.d.f.s whose difference is the
# tail of a `truncated` distribution are the same number (on the 7e-17 below the bound of
# `truncated(Normal(); upper = 0)`). Within `_GRID_NEAR_END` interquartile ranges of the end the
# tail is taken as the density times the distance to the end: right to that order for a density
# that does not change on so short a span. One unbounded at the end, as d^(-a) at a distance d,
# has a tail 1 / (1 - a) times that; the quadrature of its axis is flagged, as it is for every
# unbounded end that was moved (`_finite_near`). Density 0 would make ∫ p_j² / p infinite at a
# node of the reference wherever a component's density is not 0. Further from the end, on a
# side with no end, or where the tail is not -Inf, the score is refused.
function _score_near_end(m, k::Int, v::Float64, upper::Bool, lf::Float64)
    tail = upper ? _logccdf(m, v) : _logcdf(m, v)
    e = Float64(upper ? maximum(m) : minimum(m))
    if tail == -Inf && isfinite(e) &&
       abs(e - v) <= _GRID_NEAR_END * (Float64(quantile(m, 0.75)) - Float64(quantile(m, 0.25)))
        t = lf + log(abs(e - v))
        s = upper ? norminvlogccdf(t) : norminvlogcdf(t)
        isfinite(s) && (s > 0) == upper && return s
    end
    why = -Inf < tail < -1 ? ", too small for the normal quantile function" : ""
    throw(ArgumentError("the normal score of marginal $k, a $(nameof(typeof(m))), is not finite at $v, " *
                        "where its log density is $lf: the logarithm of its $(upper ? "upper" : "lower") " *
                        "tail probability there is $tail$why. A two-variable grid needs marginals whose " *
                        "normal scores are finite where their densities are not 0; within " *
                        "$(_GRID_NEAR_END) interquartile ranges of a finite end of the support a tail " *
                        "of 0 is taken from the density."))
end

# Log density of the parts in `range` at the pair (x₁[i], x₂[j]), from the terms of each axis.
@inline function _node_logdensity(parts::Vector{_GridPart}, range::UnitRange{Int},
                                  lf1::Vector{Vector{Float64}}, z1::Vector{Vector{Float64}}, i::Int,
                                  lf2::Vector{Vector{Float64}}, z2::Vector{Vector{Float64}}, j::Int)
    out = -Inf
    @inbounds for p in range
        part = parts[p]
        l = lf1[p][i] + lf2[p][j]
        u, v = z1[p][i], z2[p][j]
        b = (l == -Inf || !isfinite(u) || !isfinite(v)) ? -Inf :
            l - (part.logdet + part.a11 * u^2 + 2 * part.a12 * u * v + part.a22 * v^2) / 2 + part.logw
        out = out == -Inf ? b : b == -Inf ? out : max(out, b) + log1p(exp(-abs(out - b)))
    end
    return out
end

# Log density on the grid x₁ × x₂, as a matrix.
function _grid_logdensity(d, x::NTuple{2,Vector{Float64}})
    parts = _grid_parts!(_GridPart[], d, 0.0)
    lf1, z1 = _axis_terms(parts, 1, x[1])
    lf2, z2 = _axis_terms(parts, 2, x[2])
    return [_node_logdensity(parts, 1:length(parts), lf1, z1, i, lf2, z2, j) for i in eachindex(x[1]), j in eachindex(x[2])]
end

# The pieces of one axis: those of the quadrature of the marginals that hold a share of the mass
# of a density or of an integral ∫ p_j² / p that is finite. Returned with the components whose
# integral is not. The breakpoints are those of both axes: each axis takes those in its range.
function _axis_pieces(reference, components, method::Quadrature)
    K = length(components)
    acc = _quadrature(reference, components, method; keep = true, clip = true)
    divergent = [!isfinite(acc.C[j, j]) for j in 1:K]
    panels = sort(acc.panels; by = P -> P.a)
    used = map(panels) do P
        return any(m -> P.q[m] > _GRID_PIECE_SHARE * acc.q[m], 1:(K + 1)) ||
               any(j -> !divergent[j] && P.q[2K + 1 + j] > _GRID_PIECE_SHARE * acc.C[j, j], 1:K)
    end
    any(used) || throw(ArgumentError("the densities have no mass to integrate over"))
    # And one piece more on each side, the next one out, if there is one. The share of the
    # integrals on the outermost pieces says whether the grid reaches far enough; the outermost
    # piece used can hold a share that is part of an integral that has converged (the tail
    # extension doubles its pieces: 2.9e-5 of ∫ p_j² / p on it, 1.2e-17 on the next), and the
    # design was flagged although it was exact.
    lo, hi = findfirst(used), findlast(used)
    lo > 1 && (used[lo - 1] = true)
    hi < length(used) && (used[hi + 1] = true)
    return [(P.a, P.b) for (P, u) in zip(panels, used) if u], divergent, acc.converged
end

# The components whose ∫ p_j² / p is infinite for what the two variables do together far out,
# though it can be finite for each of them (methodology §12.6). The grid cannot tell: the integrand
# falls over the axes, which reach as far as the marginals need, and rises without bound further
# out. A component with marginals t(50) and t(50) against a reference with t(90) and t(5), all at
# correlation 0.5, had an ESS of 0.958 for 0, with `converged = true`; so had a normal component
# at correlation 0.72 against a reference with marginals t(3) and normal, 0.882 for 0.
#
# Towards the ends of the supports the log of a copula density with its marginals is −Q/2, with
# Q = z'R⁻¹z in the normal scores z of the outcome, but for terms that cancel in p_j² / p or are of
# a lower order. The square of a score grows like −2 log of the tail probability: like the tail
# index times the log of the outcome for a power tail, like the square of the outcome for a normal
# one, like the shape times the log of the distance to 0 for a gamma. With a common scale on each
# side of each variable, the scores of every density are fixed multiples of two numbers u, v ≥ 0,
# and the integral is infinite when 2Q_j ≤ Q_p in some direction (u, v) of one of the four corners.
# The larger density decides in a mixture: one part of the component is enough, and the
# inequality must hold for every part of the reference in the same direction.
_divergent_together(parts::Vector{_GridPart}, ranges::Vector{UnitRange{Int}}) =
    [any(p -> _diverges_in_a_corner(parts, p, ranges[1]), range) for range in ranges[2:end]]

function _diverges_in_a_corner(parts::Vector{_GridPart}, p::Int, reference::UnitRange{Int})
    # The coefficients of Q = A u² + B v² + 2D u v.
    form(c, a, b, sign) = ((parts[c].a11 + 1) * a, (parts[c].a22 + 1) * b, sign * parts[c].a12 * sqrt(a * b))
    rates1, rates2 = [[_tail_rates(parts, p, reference, k, side) for side in (-1, 1)] for k in 1:2]
    for (s1, (a, as)) in enumerate(rates1), (s2, (b, bs)) in enumerate(rates2)
        sign = s1 == s2 ? 1 : -1
        _outgrown(form(p, a, b, sign), [form(c, as[i], bs[i], sign) for (i, c) in enumerate(reference)]) &&
            return true
    end
    return false
end

# Whether 2Q ≤ Q_b, to rounding, for every b in the same direction (u, v) with u, v ≥ 0. A
# coefficient that is not a number (`_tail_rates`) leaves a direction that needs it untried in `q`,
# and does not bind in a `b`. The directions where one inequality holds are bounded by an axis or
# by a root of 2Q = Q_b, so that if some direction meets them all one of those does.
function _outgrown(q::NTuple{3,Float64}, bs::Vector{NTuple{3,Float64}})
    function holds(u, v)
        value(f) = (u > 0 ? f[1] * u^2 : 0.0) + (v > 0 ? f[2] * v^2 : 0.0) + (u > 0 && v > 0 ? 2 * f[3] * u * v : 0.0)
        a = value(q)
        isnan(a) && return false
        return all(bs) do b
            c = value(b)
            isnan(c) || 2a - c <= 1.0e-12 * (2a + c)
        end
    end
    (holds(1.0, 0.0) || holds(0.0, 1.0)) && return true
    for b in bs
        A, B, D = 2 .* q .- b
        disc = D^2 - A * B
        (isnan(disc) || D == 0 && A == 0) && continue
        disc >= -1.0e-12 * D^2 || continue
        root = sqrt(max(disc, 0.0))
        for u in (A == 0 ? (-B / (2D),) : ((-D + root) / A, (-D - root) / A))
            0 < u < Inf && holds(u, 1.0) && return true
        end
    end
    return false
end

# How fast the square of the normal score of variable k grows towards the end of the support of
# part p on one side, for that part and for each part of the reference, on a common scale: the
# tail indices where the types give them, and otherwise the log tail probabilities relative to
# that of the lightest tail. 0 for a part of the reference that goes on beyond that end, whose
# score stays finite there; NaN for one that ends before it, and has no mass there. NaN for part p
# where the tails cannot be compared.
#
# A ratio of log tail probabilities nears its limit only like one over the logarithm of the
# distance: two log-normal tails are 1% from theirs at 1e100. Two distances, at logarithms one
# twice the other, give the limit without that term.
function _tail_rates(parts::Vector{_GridPart}, p::Int, reference::UnitRange{Int}, k::Int, side::Int)
    m = parts[p].copula.marginals[k]
    marginals = ContinuousUnivariateDistribution[parts[c].copula.marginals[k] for c in reference]
    finish(d) = side * Float64(side > 0 ? maximum(d) : minimum(d))
    e = finish(m)
    rates = [finish(d) > e ? 0.0 : NaN for d in marginals]
    shared = findall(d -> finish(d) == e, marginals)
    tails = [m; marginals[shared]]
    indices = [_tail_index(d) for d in tails]
    if e == Inf && all(ν -> ν !== nothing && isfinite(ν), indices)
        rates[shared] = indices[2:end]
        return indices[1], rates
    end
    spread = Float64(quantile(m, 0.75)) - Float64(quantile(m, 0.25))
    (isfinite(spread) && spread > 0) || return NaN, rates
    # Out from the median, or in from a finite end: not so close that outcomes there are the end.
    at(distance) = e == Inf ? parts[p].medians[k] + side * distance * spread : side * e - side * spread / distance
    logtails(distance) = [Float64((side > 0 ? _logccdf : _logcdf)(d, at(distance))) for d in tails]
    for far in (e == Inf ? (1.0e100, 1.0e24, 1.0e8) : (1.0e200, 1.0e24, 1.0e10))
        a, b = logtails(sqrt(far)), logtails(far)
        all(l -> -Inf < l < 0, a) && all(l -> -Inf < l < 0, b) || continue
        lightest = argmin(b)
        limits = max.(2 .* b ./ b[lightest] .- a ./ a[lightest], 0.0)
        rates[shared] = limits[2:end]
        return limits[1], rates
    end
    return NaN, rates
end

# One piece of an axis: its Gauss–Legendre nodes, the logarithms of their weights, and the terms
# of every part there.
struct _AxisPiece
    a::Float64
    b::Float64
    x::Vector{Float64}
    logw::Vector{Float64}
    lf::Vector{Vector{Float64}}
    z::Vector{Vector{Float64}}
end

function _axis_piece(parts::Vector{_GridPart}, k::Int, a::Float64, b::Float64, gx::Vector{Float64},
                     gw::Vector{Float64})
    half, mid = (b - a) / 2, (a + b) / 2
    x = mid .+ half .* gx
    lf, z = _axis_terms(parts, k, x)
    return _AxisPiece(a, b, x, log.(half .* gw), lf, z)
end

struct _GridContext
    parts::Vector{_GridPart}
    ranges::Vector{UnitRange{Int}}     # the parts of each density, the reference first
    gx::Vector{Float64}
    gw::Vector{Float64}
    halves::NTuple{2,Dict{NTuple{2,Float64},_AxisPiece}}   # halves of pieces, once computed
    rtol::Float64
    # Work space for the comparison of a cell with its quarters.
    fine::Vector{Float64}
    l::Vector{Float64}
    noise::Vector{Float64}
end

# A cell: a piece of each axis, the log mass of every density at its nodes, and the integrals that
# steer the refinement, as in one variable (`_tracked`):
#   q = (mass of p; mass of each p_j; EMR of each p_j; ∫ p_j² / p; EMR of the equal-weight mixture).
struct _GridCell
    p1::_AxisPiece
    p2::_AxisPiece
    outer::Bool                        # on the outermost piece of an axis
    L::Vector{Matrix{Float64}}
    q::Vector{Float64}
    noise::Vector{Float64}             # relative rounding error of each ∫ p_j² / p
end

# Log mass of every density at node (i, j) of the cell of two axis pieces, into l.
@inline function _node_logmass!(l::Vector{Float64}, ctx::_GridContext, P1::_AxisPiece, i::Int,
                                P2::_AxisPiece, j::Int)
    @inbounds for (c, range) in enumerate(ctx.ranges)
        v = _node_logdensity(ctx.parts, range, P1.lf, P1.z, i, P2.lf, P2.z, j) + (P1.logw[i] + P2.logw[j])
        (isnan(v) || v == Inf) && throw(ArgumentError("a density is not finite at a node of the grid"))
        l[c] = v
    end
    return l
end

# Adds the integrands of q, and the rounding error of each ∫ p_j² / p, at one node with log masses l.
@inline function _track!(q::Vector{Float64}, noise::Vector{Float64}, l::Vector{Float64})
    K = length(l) - 1
    lp = l[1]
    p = exp(lp)
    @inbounds begin
        q[1] += p
        mix = 0.0
        for j in 1:K
            lj = l[j + 1]
            lj == -Inf && continue
            pj = exp(lj)
            mix += pj
            q[1 + j] += pj
            q[1 + K + j] += _harmonic(p, pj)
            # In logs: the reference can underflow where p_j² / p is still far from negligible.
            q[1 + 2K + j] += exp(2lj - lp)
            isfinite(lp) && (noise[j] = max(noise[j], 2 * abs(lj) + abs(lp)))
        end
        q[3K + 2] += _harmonic(p, mix / K)
    end
    return q
end

function _grid_cell(ctx::_GridContext, p1::_AxisPiece, p2::_AxisPiece, outer::Bool)
    n1, n2 = length(p1.x), length(p2.x)
    K = length(ctx.ranges) - 1
    L = [Matrix{Float64}(undef, n1, n2) for _ in 0:K]
    l = zeros(K + 1)
    q = zeros(3K + 2)
    noise = zeros(K)
    @inbounds for j in 1:n2, i in 1:n1
        _node_logmass!(l, ctx, p1, i, p2, j)
        for c in 1:(K + 1)
            L[c][i, j] = l[c]
        end
        _track!(q, noise, l)
    end
    noise .*= 8 * eps()
    return _GridCell(p1, p2, outer, L, q, noise)
end

# The halves of the two pieces of a cell; `nothing` when a piece is too short to halve.
function _halves(ctx::_GridContext, cell::_GridCell)
    halves = ntuple(2) do k
        P = k == 1 ? cell.p1 : cell.p2
        mid = P.a + (P.b - P.a) / 2
        P.a < mid < P.b || return nothing
        cache = ctx.halves[k]
        left = get!(() -> _axis_piece(ctx.parts, k, P.a, mid, ctx.gx, ctx.gw), cache, (P.a, mid))
        right = get!(() -> _axis_piece(ctx.parts, k, mid, P.b, ctx.gx, ctx.gw), cache, (mid, P.b))
        return (left, right)
    end
    (halves[1] === nothing || halves[2] === nothing) && return nothing
    return halves
end

# The integrals of q on the four quarters of a cell, together, without keeping the quarters.
function _quarters_tracked!(fine::Vector{Float64}, l::Vector{Float64}, noise::Vector{Float64},
                            ctx::_GridContext, halves)
    fill!(fine, 0.0)
    for P2 in halves[2], P1 in halves[1]
        @inbounds for j in eachindex(P2.x), i in eachindex(P1.x)
            _track!(fine, noise, _node_logmass!(l, ctx, P1, i, P2, j))
        end
    end
    return fine
end

# Does the rule on the whole cell agree with the same rule on its quarters?
function _grid_agree(cell::_GridCell, fine::Vector{Float64}, scale::Vector{Float64}, rtol::Float64)
    K = length(cell.noise)
    @inbounds for m in eachindex(cell.q)
        coarse = cell.q[m]
        (isfinite(fine[m]) && isfinite(coarse)) || continue
        j = m - (2K + 1)
        tol = 1 <= j <= K ? max(rtol, cell.noise[j]) : rtol
        abs(coarse - fine[m]) <= tol * max(scale[m], abs(fine[m])) || return false
    end
    return true
end

mutable struct _GridAccumulator
    nodes::Vector{Vector{Float64}}
    β::Vector{Float64}
    rows::Vector{Float64}              # component masses, one node after the other
    q::Vector{Float64}                 # totals of the integrals of a cell's q
    far::Vector{Float64}               # of which on the outermost pieces
    C::Matrix{Float64}                 # ∫ p_j p_k / p, upper triangle
    keep::Vector{Float64}              # what a cell must hold of an integral of q for its nodes to be kept
    dropped::Vector{Float64}           # the integrals of q on the cells whose nodes were not kept
    nodecount::Int                     # nodes of the cells stored and of those still to store
    maxnodes::Int
    converged::Bool
end

function _grid_store!(acc::_GridAccumulator, cell::_GridCell)
    L = cell.L
    K = length(L) - 1
    lp = L[1]
    acc.q .+= cell.q
    cell.outer && (acc.far .+= cell.q)
    # The cross moments over all nodes, also those not kept, in logs.
    @inbounds for k in 1:K, j in 1:k
        lj, lk = L[j + 1], L[k + 1]
        total = 0.0
        for i in eachindex(lp)
            a = lj[i] + lk[i]
            a == -Inf && continue
            total += exp(a - lp[i])
        end
        acc.C[j, k] += total
    end
    # The nodes are kept or dropped with their cell, on what it holds of the masses and of the
    # misclassification rates. A rule on the mass at each node dropped the cells cut along the
    # band where two densities cross: each cut leaves a node a quarter of its mass, and a rate of
    # 1e-17 lives where no node holds 1e-17 of a mass.
    if !any(m -> cell.q[m] > acc.keep[m], eachindex(cell.q))
        acc.dropped .+= cell.q
        return acc
    end
    n1 = length(cell.p1.x)
    @inbounds for i in eachindex(lp)
        push!(acc.nodes, [cell.p1.x[(i - 1) % n1 + 1], cell.p2.x[(i - 1) ÷ n1 + 1]])
        push!(acc.β, exp(lp[i]))
        for j in 1:K
            push!(acc.rows, exp(L[j + 1][i]))
        end
    end
    return acc
end

function _grid_refine!(acc::_GridAccumulator, ctx::_GridContext, cell::_GridCell, scale::Vector{Float64},
                       depth::Int)
    # A cell that holds next to nothing of anything is kept as it is.
    all(m -> !(cell.q[m] > _GRID_CHECK_SHARE * ctx.rtol * scale[m]), eachindex(cell.q)) &&
        return _grid_store!(acc, cell)
    halves = _halves(ctx, cell)
    halves === nothing && return _grid_store!(acc, cell)
    fine = _quarters_tracked!(ctx.fine, ctx.l, ctx.noise, ctx, halves)
    _grid_agree(cell, fine, scale, ctx.rtol) && return _grid_store!(acc, cell)
    quarters = [_grid_cell(ctx, P1, P2, cell.outer) for P2 in halves[2] for P1 in halves[1]]
    if depth >= _GRID_MAX_DEPTH || acc.nodecount >= acc.maxnodes
        acc.converged = false
        foreach(Q -> _grid_store!(acc, Q), quarters)
    else
        acc.nodecount += 3 * length(cell.L[1])
        foreach(Q -> _grid_refine!(acc, ctx, Q, scale, depth + 1), quarters)
    end
    return acc
end

function discretize(reference::ContinuousMultivariateDistribution,
                    components::Union{AbstractVector,Tuple}, method::Quadrature)
    K = length(components)
    K >= 1 || throw(ArgumentError("at least one component is needed"))
    d = length(reference)
    all(c -> c isa ContinuousMultivariateDistribution && length(c) == d, components) ||
        throw(ArgumentError("the components must be continuous distributions of the same $d variables as the reference"))
    d == 1 &&
        throw(ArgumentError("quadrature is for one variable as a univariate distribution: for a joint distribution of one variable, pass its marginal (`d.marginals[1]` of a GaussianCopulaDistribution), or use `MonteCarlo`"))
    d == 2 ||
        throw(ArgumentError("quadrature is for one or two variables; for $d use `MonteCarlo`, which works in any dimension"))
    (_on_grid(reference) && all(_on_grid, components)) ||
        throw(ArgumentError("quadrature in two variables needs `GaussianCopulaDistribution`s (or mixtures of them); use `MonteCarlo` for other distributions"))

    order = min(method.order, _GRID_ORDER)
    axis = Quadrature(; rtol = method.rtol, order, breakpoints = method.breakpoints)
    divergent = falses(K)
    converged = true
    pieces = Vector{Vector{NTuple{2,Float64}}}(undef, 2)
    for k in 1:2
        found, diverges, done = _axis_pieces(_marginal(reference, k), [_marginal(c, k) for c in components], axis)
        divergent .|= diverges
        converged &= done
        pieces[k] = found
    end
    m1, m2 = length(pieces[1]), length(pieces[2])
    n1, n2 = order * m1, order * m2
    n1 * n2 * (K + 1) <= _GRID_MAX_ENTRIES ||
        throw(ArgumentError("the grid would have $n1 × $n2 nodes for $(K + 1) densities; use `MonteCarlo`, or `Quadrature` with a lower `order` or a larger `rtol`"))

    # The parts of every density, and the terms of each on the pieces of each axis.
    parts = _GridPart[]
    ranges = UnitRange{Int}[]
    for c in 0:K
        start = length(parts) + 1
        _grid_parts!(parts, c == 0 ? reference : components[c], 0.0)
        push!(ranges, start:length(parts))
    end
    # The integral for a marginal is a lower bound on the joint one: infinite if that is.
    divergent .|= _divergent_together(parts, ranges)
    gx, gw = gauss(order)
    ctx = _GridContext(parts, ranges, gx, gw,
                       (Dict{NTuple{2,Float64},_AxisPiece}(), Dict{NTuple{2,Float64},_AxisPiece}()), method.rtol,
                       zeros(3K + 2), zeros(K + 1), zeros(K))
    rules = [[_axis_piece(parts, k, a, b, gx, gw) for (a, b) in pieces[k]] for k in 1:2]

    # First pass for the totals that the tolerance is relative to, then the refinement.
    cells = [_grid_cell(ctx, rules[1][i], rules[2][j], i == 1 || i == m1 || j == 1 || j == m2)
             for i in 1:m1, j in 1:m2]
    scale = zeros(3K + 2)
    foreach(cell -> scale .+= cell.q, cells)
    # What an infinite integral comes to on the grid means nothing, and no cell is cut for it.
    for j in 1:K
        divergent[j] && (scale[2K + 1 + j] = Inf)
    end
    # Masses and misclassification rates decide which nodes are kept; ∫ p_j² / p is summed over
    # all of them (`C`).
    keep = [1 + 2K < m < 3K + 2 ? Inf : _GRID_DROP_SHARE * method.rtol * scale[m] for m in eachindex(scale)]
    acc = _GridAccumulator(Vector{Float64}[], Float64[], Float64[], zeros(3K + 2), zeros(3K + 2), zeros(K, K),
                           keep, zeros(3K + 2), n1 * n2, _GRID_MAX_ENTRIES ÷ (K + 1), true)
    foreach(cell -> _grid_refine!(acc, ctx, cell, scale, 0), cells)

    totals, C = acc.q[1:(K + 1)], acc.C
    all(>(0), totals) || throw(ArgumentError("a density has no mass on the grid"))
    # The nodes kept must hold the masses and the misclassification rates that the refinement
    # judged, to the tolerance: they are what `emr` and the weights see.
    for m in eachindex(acc.q)
        isfinite(keep[m]) && acc.dropped[m] > method.rtol * acc.q[m] && (acc.converged = false)
    end
    # The share of each integral on the outermost pieces says whether the grid reaches far enough:
    # the masses, the misclassification rates and the integrals ∫ p_j² / p that are finite. Those
    # of two variables can reach further out than those of each variable, for which the axes are
    # cut: two heavy-tailed densities apart in the middle overlap in their tails.
    edge = 0.0
    for m in eachindex(acc.q)
        j = m - (2K + 1)
        1 <= j <= K && (divergent[j] || !isfinite(C[j, j])) && continue
        acc.q[m] > 0 && (edge = max(edge, acc.far[m] / acc.q[m]))
    end
    for k in 1:K, j in 1:(k - 1)
        C[k, j] = C[j, k]
    end
    for j in 1:K
        divergent[j] && (C[j, j] = Inf)
    end
    M = permutedims(reshape(acc.rows, K, length(acc.β)))
    mass = totals[2:end]

    # Not tighter than the tolerance asked for: with 1e-6 alone a grid at rtol = 1e-4 was flagged
    # while the quadrature of one variable at that rtol converged, and its EMR was within 4e-6.
    tolerance = max(_GRID_TOLERANCE, 10 * method.rtol)
    converged &= acc.converged && all(t -> abs(t - 1) <= tolerance, totals) && edge <= tolerance
    converged ||
        @warn "Quadrature in two variables did not reach its accuracy: a cell could not be refined further, the nodes kept miss part of a mass or a misclassification rate, a density does not integrate to one on the grid, or the outermost pieces still matter. The design is returned with `converged = false`." masses = totals outermost = edge
    return EvaluationDesign(acc.nodes, acc.β, M, mass, copy(mass), totals[1], C, converged)
end
