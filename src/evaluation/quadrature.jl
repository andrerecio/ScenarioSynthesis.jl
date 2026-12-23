# Deterministic evaluation design in one dimension: docs/method/methodology.md §8.3.

"""
    Quadrature(; rtol = 1e-10, order = 12, breakpoints = Float64[])

Deterministic evaluation of univariate densities by adaptive Gauss–Legendre quadrature; a method
for [`discretize`](@ref).

The real line is cut at quantiles of the reference and of every component, so that each density is
resolved where its own mass is, and every piece is halved until the integrals that matter — the
mass of each density, the expected misclassification rate of each component and the integrals
behind the effective sample size — change by less than `rtol` relative to their totals. The tails
are then extended outwards, by pieces of doubling width, until two in a row contribute less than
`rtol`; what lies beyond is added to the integrals behind the effective sample size as a geometric
series, which matters for tails that decay slowly. There is no sampling noise.

The tolerance is relative to those totals, so an expected misclassification rate far below the
masses is accurate in absolute terms, not relative to itself; and since pieces holding less than
1e-18 of every mass are not kept, a rate below that is not resolved: that of `Normal(20, 1)`
against `Normal()`, 1.2e-23, comes out as 2.7e-27.

Beyond the outermost cuts of each density the pieces grow geometrically, as in the tails: the
integral behind an effective sample size can lie there, outside every density, and a single
piece reaching to a far breakpoint, or across a much wider density, would place all its nodes
beyond it.

# Keywords

- `rtol`: relative tolerance, between `1e-13` and `1e-2`.
- `order`: number of Gauss–Legendre nodes on each piece.
- `breakpoints`: extra points at which to cut, for densities with jumps or kinks at known places.
  Jumps elsewhere are still found by the halving, at the cost of more nodes. A breakpoint far
  from the densities costs a few pieces, not accuracy.

The densities need `logpdf`, `quantile`, `minimum` and `maximum`. A density may be unbounded at
an end of its support. Away from 0 what lies within one unit in the last place of such an end
cannot be resolved, and when that is more than the tolerance on a mass, a misclassification rate
or an integral ``∫ p_j² / p`` that is finite, the design has `converged = false`. An unbounded
end moved by [`location_shift`](@ref) or `d + c` to where numbers are denser than at the end it
had is infinite on all the numbers that round onto it. There the density is taken at the first
number inside where it is finite, and part of what those numbers hold is lost: `Beta(2, 0.5) - 1`
loses 8e-9 of its mass on the numbers within 5.6e-17 below 0. The design then has
`converged = false`, whatever that loss is. Where `logpdf` gives infinity outside the support,
as it does next to such an end, the density is taken as 0.

The log density of a normal, Student-t or skew-t reference squares the standardised outcome and
is `-Inf` beyond about `1.3e154` scales, where that of a wider component is still finite. A node
there, more than `1e50` interquartile ranges from the reference's median, comes from a
breakpoint near that far or from a component with mass out there; it is left out of
``∫ p_j² / p``. The design then has `converged = false`, unless every component whose density
there is not 0 has that integral infinite anyway (a Cauchy component against a normal reference).

# Two variables

Joint distributions of two variables built from marginals and a Gaussian copula
([`GaussianCopulaDistribution`](@ref), and mixtures of them) are evaluated on a grid: each axis
is cut as described above for the marginals of that variable, tails included, and the nodes are
all the pairs. On such a grid a joint density is a product of quantities computed once on each
axis, so the marginal distribution functions are evaluated a few hundred times in all. To keep
the grid small there are at most 8 nodes on a piece. Each axis takes the `breakpoints` that fall
within the range of its own cuts: a breakpoint meant for one variable does not cut the other far
out, where it would only add pieces. The
pieces are chosen for the marginals, and the joint densities can change much faster than those:
at a strong correlation two densities differ along a band narrower than the pieces. Each cell of
the grid is therefore compared with its four quarters, on the masses, the misclassification
rates, the integrals ``∫ p_j² / p`` and the misclassification rate of the equal-weight mixture,
and cut in four until the two agree within `rtol` of the total of each (eight times at most).
At correlation 0.99 this takes the misclassification rate of a shifted normal distribution
from 1–4% off to within `6e-9`, relative. The agreement is asked of each cell, against totals
from the cells before they are cut, and not of the whole: closer to ±1 the errors of many
cells add up, and `converged = true` does not bound them. For normal distributions with
standard deviations 1 and 2 shifted across the band, the misclassification rate of a design
that has converged is up to `3.5e-8` off at correlation 0.999 and `4e-7` at 0.9999 (the last
`5e-9` with `rtol = 1e-12`). Near a correlation of ±1 a grid can hold millions of nodes: six
shifted components at 0.9999 take 8 million and 2.6 GB. The nodes of a cell are kept if it
holds more than `1e-5 * rtol` of a mass or of a misclassification rate. `converged` is false,
with a warning, when a cell still disagrees after eight cuts, when the cells dropped hold more
than `rtol` of a mass or a misclassification rate, when a density does not integrate to one
within `1e-6`, or when the
outermost pieces hold more than that share of a mass, a misclassification rate or a finite
``∫ p_j² / p``: such an integral can reach much further out in two variables than in either
alone (a component at correlation 0.99 against independent variables), and the grid does not
follow it there. An effective sample size is exactly 0 when it is for one of the two marginals,
and when ``∫ p_j² / p`` is infinite for the two variables together (see [`ess`](@ref)).
The marginals' normal scores must be finite where their densities are not zero, because the
copula needs them far into the tails: their `logcdf` and `logccdf` must not round to `-Inf`.
This holds for `SkewT`, normal, tilted and mixed marginals, and for shifted ones away from a
finite end of the support, as long as the log tail is above about `-9.7e89`, the least the
normal quantile function takes: a normal marginal is refused 1.4e45 standard deviations out,
where a Pareto component with index 0.05 puts nodes. At an end or beyond it a node has
density 0. Within `1e-8` interquartile ranges inside a finite end, where the tail of a marginal
moved by [`location_shift`](@ref) or `d + c`, or truncated, rounds to 0 on the numbers that
round onto the end, the tail is taken as the density times the distance to the end. Elsewhere
a marginal whose normal score is not finite where its density is not 0 is refused with an
error. For three variables or more, and for other joint distributions, use
[`MonteCarlo`](@ref).
"""
struct Quadrature <: EvaluationMethod
    rtol::Float64
    order::Int
    breakpoints::Vector{Float64}

    function Quadrature(; rtol::Real = 1.0e-10, order::Integer = 12, breakpoints = Float64[])
        1.0e-13 <= rtol <= 1.0e-2 ||
            throw(ArgumentError("rtol must be between 1e-13 and 1e-2; got $rtol"))
        order >= 2 || throw(ArgumentError("order must be at least 2; got $order"))
        points = sort!(collect(Float64, breakpoints))
        all(isfinite, points) || throw(ArgumentError("breakpoints must be finite"))
        return new(Float64(rtol), Int(order), points)
    end
end

# Probability levels, taken in both tails, at which the densities' quantiles cut the line. They
# go down to a tenth of the tolerance: mass beyond the last cut of a density that is narrow
# relative to its neighbours falls between the nodes of a wide piece and is lost.
function _mesh_levels(rtol::Float64)
    levels = [0.5, 0.15, 0.02]
    u = 1.0e-3
    while true
        push!(levels, u)
        u <= rtol / 10 && break
        u /= 100
    end
    return levels
end
# Limits of the refinement: halvings of one piece, pieces in total, doublings of each tail.
const _MAX_DEPTH = 40
const _MAX_PANELS = 200_000
const _MAX_TAIL_PANELS = 120
# Nodes of a piece are kept only if it holds more than this share of some density's mass.
const _DROP_SHARE = 1.0e-18

function _mesh_points!(points::Vector{Float64}, d, levels::Vector{Float64})
    for u in levels
        push!(points, quantile(d, u), cquantile(d, u))
    end
    push!(points, minimum(d), maximum(d))
    return points
end

# The parts of a mixture are resolved one by one: a narrow part with a small weight would
# otherwise fall between two quantiles of the mixture.
function _mesh_points!(points::Vector{Float64}, d::Distributions.AbstractMixtureModel,
                       levels::Vector{Float64})
    foreach(part -> _mesh_points!(points, part, levels), Distributions.components(d))
    return points
end

# A distribution moved and scaled, μ + σX: what `location_shift` makes of anything but a skew-t,
# and what Distributions makes of `d + c` and `c * d`. The points of X, mapped, so that the
# methods for mixtures and tilts apply through the wrapper. A negative σ reverses their order,
# which does not matter: the quantile levels are taken in both tails.
function _mesh_points!(points::Vector{Float64}, d::Distributions.AffineDistribution,
                       levels::Vector{Float64})
    for x in _mesh_points!(Float64[], d.ρ, levels)
        push!(points, d.μ + d.σ * x)
    end
    return points
end

# A truncated distribution: the points of the untruncated one between the bounds, the bounds,
# and its own quantiles, which are where its mass is when the bounds keep only a tail.
function _mesh_points!(points::Vector{Float64}, d::Distributions.Truncated, levels::Vector{Float64})
    lo, hi = Float64(minimum(d)), Float64(maximum(d))
    for x in _mesh_points!(Float64[], d.untruncated, levels)
        lo < x < hi && push!(points, x)
    end
    for u in levels
        push!(points, quantile(d, u), cquantile(d, u))
    end
    push!(points, lo, hi)
    return points
end

# A tilted density has jumps at its targets, and follows its baseline in between.
function _mesh_points!(points::Vector{Float64}, d::PercentileTilt, levels::Vector{Float64})
    _mesh_points!(points, d.baseline, levels)
    append!(points, d.values)
    for u in levels
        push!(points, quantile(d, u), cquantile(d, u))
    end
    return points
end

# A tilt on scores follows its baseline too; its knots hold the jumps of the scores.
function _mesh_points!(points::Vector{Float64}, d::ScoreTilt, levels::Vector{Float64})
    _mesh_points!(points, d.baseline, levels)
    append!(points, d.knots)
    for u in levels
        push!(points, quantile(d, u), cquantile(d, u))
    end
    return points
end

function _mesh(reference, components, method::Quadrature)
    levels = _mesh_levels(method.rtol)
    points = Float64[]
    _mesh_points!(points, reference, levels)
    foreach(d -> _mesh_points!(points, d, levels), components)
    append!(points, method.breakpoints)
    filter!(isfinite, points)
    unique!(sort!(points))
    length(points) >= 2 || throw(ArgumentError("the densities have no spread to integrate over"))
    return points
end

struct _QuadContext{R,C}
    reference::R
    components::C
    gx::Vector{Float64}
    gw::Vector{Float64}
    rtol::Float64
    # The reference's median and `_OVERFLOW_IQRS` times its interquartile range, computed when
    # first needed (`_overflowed`).
    overflow::Base.RefValue{NTuple{2,Float64}}
end

_QuadContext(reference, components, gx::Vector{Float64}, gw::Vector{Float64}, rtol::Float64) =
    _QuadContext(reference, components, gx, gw, rtol, Ref((NaN, NaN)))

# One piece [a, b]: nodes, weights, log densities and the integrals that steer the refinement,
#   q = (mass of p; mass of each p_j; EMR of each p_j; ∫ p_j² / p; EMR of the equal-weight mixture).
struct _Panel
    a::Float64
    b::Float64
    x::Vector{Float64}
    Δ::Vector{Float64}
    lp::Vector{Float64}
    lr::Vector{Float64}      # log p in ∫ p_j p_k / p: `lp` itself, or +Inf where it overflowed
    lq::Matrix{Float64}
    q::Vector{Float64}
    noise::Vector{Float64}   # relative rounding error of each ∫ p_j² / p, computed from logs
    near::Bool               # every density taken at its node or at a neighbouring number
end

# Log densities at the nodes, and whether each was taken at its node or at a neighbouring number.
#
# A density can be infinite at an end of its support: Beta(2, 0.6) at 1, a gamma with shape below
# one moved off 0. On a piece a few units in the last place wide the nodes round onto its ends,
# and the end is a mesh point. Moved and scaled, a density is infinite on all the numbers that
# round onto the end of the distribution it moves, which near 0 can be many, and Distributions
# returns that infinity on both sides of the moved end. At a node outside the support the density
# is 0. At a node inside, it is taken at the nearest number towards the inside at which it is
# finite. What lies within one number of the end is all that is lost, and the refinement sees it;
# what lies further is not seen, and the piece says so.
function _logdensities(d, x::Vector{Float64})
    out = similar(x)
    near = true
    for i in eachindex(x)
        l = Float64(logpdf(d, x[i]))
        if l == Inf
            l, steps = _finite_near(d, x[i])
            near &= steps <= 1
        end
        (isnan(l) || l == Inf) &&
            throw(ArgumentError("the log density of $d at $(x[i]) is $l; it must be finite or -Inf"))
        out[i] = l
    end
    return out, near
end

# The log density at y, where `logpdf` gives +Inf, and how many numbers away it was taken: -Inf
# and 0 outside the support, and otherwise the first finite value towards the inside, away from
# the nearer end (both ways, the larger, when the two ends are as far, as when neither is
# finite). +Inf if there is none.
function _finite_near(d, y::Float64)
    lo, hi = Float64(minimum(d)), Float64(maximum(d))
    lo <= y <= hi || return -Inf, 0
    below, above = y - lo, hi - y
    l, n = -Inf, 0
    if above <= below
        l, n = _first_finite(d, y, -1, lo, hi)
    end
    if below <= above
        lu, nu = _first_finite(d, y, 1, lo, hi)
        lu > l && ((l, n) = (lu, nu))
    end
    return l > -Inf ? (l, n) : (Inf, n)
end

# In a mixture, part by part: a node outside the support of one part can be inside that of
# another, where it has a density of its own.
_finite_near(d::Distributions.AbstractMixtureModel, y::Float64) =
    _finite_near_parts(Distributions.components(d), Distributions.probs(d), y)

# A mixture moved and scaled, as `location_shift` moves one: each part moved on its own and
# searched in the moved coordinates. Mapped to the unmoved mixture instead, a node just outside
# the moved end of a part rounds onto the end of that part, and the search there gives it the
# density inside, one number away, so that the piece is not even flagged.
function _finite_near(d::Distributions.AffineDistribution{<:Real,<:Distributions.ValueSupport,
                                                          <:Distributions.AbstractMixtureModel},
                      y::Float64)
    parts = [Distributions.AffineDistribution(d.μ, d.σ, part) for part in Distributions.components(d.ρ)]
    return _finite_near_parts(parts, Distributions.probs(d.ρ), y)
end

function _finite_near_parts(parts, weights, y::Float64)
    l, n = -Inf, 0
    for (part, w) in zip(parts, weights)
        w > 0 || continue
        lp, np = Float64(logpdf(part, y)), 0
        lp == Inf && ((lp, np) = _finite_near(part, y))
        lp == Inf && return Inf, np
        t = log(w) + lp
        l = l == -Inf ? t : t == -Inf ? l : max(l, t) + log1p(exp(-abs(l - t)))
        n = max(n, np)
    end
    return l, n
end

# The log density at the first number from y in direction `dir` at which it is not +Inf, and how
# many numbers away that is: the step doubled until it gets there, then the last one halved. The
# infinite numbers are a run that rounds onto one point. Outside [lo, hi] the density is 0.
function _first_finite(d, y::Float64, dir::Int, lo::Float64, hi::Float64)
    inner, n = 0, 1                       # infinite `inner` numbers away; not `n` numbers away
    l = _logpdf_within(d, y, dir, n, lo, hi)
    while l == Inf
        n == typemax(Int) && return -Inf, n
        inner, n = n, n >= 2^62 ? typemax(Int) : 2n
        l = _logpdf_within(d, y, dir, n, lo, hi)
    end
    while n - inner > 1
        m = inner + (n - inner) ÷ 2
        lm = _logpdf_within(d, y, dir, m, lo, hi)
        if lm == Inf
            inner = m
        else
            l, n = lm, m
        end
    end
    return l, n
end

function _logpdf_within(d, y::Float64, dir::Int, n::Int, lo::Float64, hi::Float64)
    z = dir > 0 ? nextfloat(y, n) : prevfloat(y, n)
    (isfinite(z) && lo <= z <= hi) || return -Inf
    l = Float64(logpdf(d, z))
    return isnan(l) ? -Inf : l
end

function _panel(ctx::_QuadContext, a::Float64, b::Float64)
    h = (b - a) / 2
    x = (a + h) .+ h .* ctx.gx
    Δ = h .* ctx.gw
    lp, near = _logdensities(ctx.reference, x)
    K = length(ctx.components)
    lq = Matrix{Float64}(undef, length(x), K)
    for (j, d) in enumerate(ctx.components)
        l, nearj = _logdensities(d, x)
        lq[:, j] = l
        near &= nearj
    end
    lr = _overflowed(ctx, lq, lp, x)
    return _Panel(a, b, x, Δ, lp, lr, lq, _tracked(Δ, lp, lr, lq), _noise(lp, lq), near)
end

# Nodes where the reference's log density has overflowed to -Inf. That of a normal, a Student-t
# or a skew-t squares the standardised outcome, which fails beyond about 1.3e154 scales (from
# 9.5e152 for a Student-t with ν = 0.005), while that of a slightly wider component is still
# finite there. The true value is not known there: about -711 for a Student-t with ν = 1 at
# 1.5e154, -1.1e308 for a normal. ∫ p_j² / p cannot be computed at such a node, and every
# component is left out of it there, not of the masses. The design is flagged unless the
# integral of each component with a finite log density there comes out infinite anyway
# (`_left_out!`): what is left out is negligible when the integral is finite (3e-93 of it for
# 1.3 t(0.8) against t(1) beyond 1.3e154), and it is lost when the integral diverges only that
# far out.
#
# A node counts when it is in `insupport(reference, x)`, more than `_OVERFLOW_IQRS`
# interquartile ranges from the reference's median, and a component's log density is finite
# there. Nearer, a log density of -Inf is a zero of the reference's own, and ∫ p_j² / p is
# infinite: in a gap between the parts of a mixture, for instance, which Distributions'
# `insupport` does not see (for a mixture of one variable it tests the interval from the lowest
# end to the highest). Returns the log density to divide by in ∫ p_j p_k / p: `lp` itself when
# no node counts, otherwise a copy with +Inf at those nodes.
function _overflowed(ctx::_QuadContext, lq::Matrix{Float64}, lp::Vector{Float64}, x::Vector{Float64})
    lr = lp
    @inbounds for i in eachindex(lp)
        lp[i] == -Inf || continue
        any(j -> lq[i, j] > -Inf, axes(lq, 2)) || continue
        insupport(ctx.reference, x[i]) || continue
        centre, far = _overflow_distance(ctx)
        abs(x[i] - centre) > far || continue
        lr === lp && (lr = copy(lp))
        lr[i] = Inf
    end
    return lr
end

# Far beyond where a log density is -Inf because its true value is below -floatmax() (that of a
# Gumbel, from about 450 interquartile ranges), and short of where squaring a standardised
# outcome overflows: 7e153 interquartile ranges for a Student-t with ν = 1, 1.3e148 for
# ν = 0.05, 1e124 for ν = 0.01, 8e93 for ν = 0.005.
const _OVERFLOW_IQRS = 1.0e50

function _overflow_distance(ctx::_QuadContext)
    if isnan(ctx.overflow[][1])
        d = ctx.reference
        iqr = Float64(quantile(d, 0.75)) - Float64(quantile(d, 0.25))
        ctx.overflow[] = (Float64(quantile(d, 0.5)), _OVERFLOW_IQRS * iqr)
    end
    return ctx.overflow[]
end

# exp(2 log p_j - log p) carries a relative error of about eps times the size of the logs, which
# far out in a thin tail exceeds any tolerance. Refinement cannot do better than that for the
# integral of p_j² / p; the masses are not affected, being zero long before the logs get large.
function _noise(lp::Vector{Float64}, lq::Matrix{Float64})
    noise = zeros(size(lq, 2))
    @inbounds for j in axes(lq, 2), i in axes(lq, 1)
        l = lq[i, j]
        isfinite(l) && isfinite(lp[i]) && (noise[j] = max(noise[j], 2 * abs(l) + abs(lp[i])))
    end
    return noise .*= 8 * eps()
end

function _tracked(Δ::Vector{Float64}, lp::Vector{Float64}, lr::Vector{Float64}, lq::Matrix{Float64})
    K = size(lq, 2)
    q = zeros(3K + 2)
    @inbounds for i in eachindex(Δ)
        p = exp(lp[i])
        q[1] += Δ[i] * p
        mix = 0.0
        for j in 1:K
            l = lq[i, j]
            l == -Inf && continue
            pj = exp(l)
            mix += pj
            q[1 + j] += Δ[i] * pj
            q[1 + K + j] += Δ[i] * _harmonic(p, pj)
            # In logs: the reference can underflow where p_j² / p is still far from negligible.
            q[1 + 2K + j] += Δ[i] * exp(2l - lr[i])
        end
        q[3K + 2] += Δ[i] * _harmonic(p, mix / K)
    end
    return q
end

mutable struct _Accumulator
    q::Vector{Float64}       # totals of the tracked integrals
    C::Matrix{Float64}       # ∫ p_j p_k / p, upper triangle
    x::Vector{Float64}
    β::Vector{Float64}
    rows::Vector{Float64}    # component masses, one node after the other
    npanels::Int
    converged::Bool
    # The integrals of `q` on which halving gave up; whether the design has converged depends on
    # what they come to (`_settle!`).
    unresolved::Vector{Bool}
    # Pairs (j, k), j ≤ k, whose ∫ p_j p_k / p was still not falling at the end of a tail, by
    # less than the tolerance (`_extend!`).
    stalled::Vector{NTuple{2,Int}}
    # The pieces themselves, kept only on request: the grid for two variables is built on them.
    panels::Union{Nothing,Vector{_Panel}}
end

_Accumulator(K::Int, keep::Bool = false) =
    _Accumulator(zeros(3K + 2), zeros(K, K), Float64[], Float64[], Float64[], 0, true,
                 fill(false, 3K + 2), NTuple{2,Int}[], keep ? _Panel[] : nothing)

function _store!(acc::_Accumulator, P::_Panel, scale::Vector{Float64})
    K = size(P.lq, 2)
    acc.npanels += 1
    P.near || (acc.converged = false)
    P.lr === P.lp || _left_out!(acc, P)
    acc.q .+= P.q
    acc.panels === nothing || push!(acc.panels, P)
    @inbounds for i in eachindex(P.x), k in 1:K
        lk = P.lq[i, k]
        lk == -Inf && continue
        for j in 1:k
            lj = P.lq[i, j]
            lj == -Inf && continue
            acc.C[j, k] += P.Δ[i] * exp(lj + lk - P.lr[i])
        end
    end
    if any(m -> P.q[m] > _DROP_SHARE * scale[m], 1:(K + 1))
        @inbounds for i in eachindex(P.x)
            push!(acc.x, P.x[i])
            push!(acc.β, P.Δ[i] * exp(P.lp[i]))
            for j in 1:K
                push!(acc.rows, P.Δ[i] * exp(P.lq[i, j]))
            end
        end
    end
    return acc
end

# The components left out of ∫ p_j² / p at a node where the reference's log density overflowed
# (`_overflowed`): those with a finite log density there. Their integrals are unresolved, which
# flags the design unless each comes out infinite anyway (`_settle!`): a Cauchy component against
# a normal reference, whose integral nothing at that node could make finite.
function _left_out!(acc::_Accumulator, P::_Panel)
    K = size(P.lq, 2)
    @inbounds for i in eachindex(P.lr), j in 1:K
        P.lr[i] == Inf && P.lq[i, j] > -Inf && (acc.unresolved[2K + 1 + j] = true)
    end
    return acc
end

function _merge!(acc::_Accumulator, sub::_Accumulator)
    acc.q .+= sub.q
    acc.C .+= sub.C
    append!(acc.x, sub.x)
    append!(acc.β, sub.β)
    append!(acc.rows, sub.rows)
    acc.npanels += sub.npanels
    acc.converged &= sub.converged
    acc.unresolved .|= sub.unresolved
    append!(acc.stalled, sub.stalled)
    acc.panels === nothing || append!(acc.panels, sub.panels)
    return acc
end

# Does one rule on the whole piece agree with the same rule on its two halves, on integral m?
@inline function _agrees(whole::_Panel, left::_Panel, right::_Panel, scale::Vector{Float64},
                         rtol::Float64, m::Int)
    @inbounds begin
        coarse = whole.q[m]
        fine = left.q[m] + right.q[m]
        (isfinite(fine) && isfinite(coarse)) || return true
        K = length(whole.noise)
        j = m - (2K + 1)
        tol = 1 <= j <= K ? max(rtol, whole.noise[j]) : rtol
        return abs(coarse - fine) <= tol * max(scale[m], abs(fine))
    end
end

function _agree(whole::_Panel, left::_Panel, right::_Panel, scale::Vector{Float64}, rtol::Float64)
    for m in eachindex(whole.q)
        _agrees(whole, left, right, scale, rtol, m) || return false
    end
    return true
end

# The integrals on which they do not agree, when halving gives up on them.
function _unresolved!(acc::_Accumulator, whole::_Panel, left::_Panel, right::_Panel,
                      scale::Vector{Float64}, rtol::Float64)
    for m in eachindex(whole.q)
        _agrees(whole, left, right, scale, rtol, m) || (acc.unresolved[m] = true)
    end
    return acc
end

_divisible(a::Float64, b::Float64) = a < a + (b - a) / 2 < b

function _refine!(acc::_Accumulator, ctx::_QuadContext, whole::_Panel, scale::Vector{Float64},
                  depth::Int)
    mid = whole.a + (whole.b - whole.a) / 2
    # No number inside: nothing finer can be had. Reached by halving, what the piece's parent
    # disagreed on has been recorded.
    whole.a < mid < whole.b || return _store!(acc, whole, scale)
    left = _panel(ctx, whole.a, mid)
    right = _panel(ctx, mid, whole.b)
    if _agree(whole, left, right, scale, ctx.rtol)
        _store!(acc, whole, scale)
    elseif depth >= _MAX_DEPTH || acc.npanels >= _MAX_PANELS
        _unresolved!(acc, whole, left, right, scale, ctx.rtol)
        _store!(acc, left, scale)
        _store!(acc, right, scale)
    else
        # A half with no number inside cannot be halved again, and what the whole and its halves
        # disagree on stays unresolved. Next to an end of the support away from 0 where the
        # density is unbounded, the unit in the last place can hold more than the tolerance.
        (_divisible(whole.a, mid) && _divisible(mid, whole.b)) ||
            _unresolved!(acc, whole, left, right, scale, ctx.rtol)
        _refine!(acc, ctx, left, scale, depth + 1)
        _refine!(acc, ctx, right, scale, depth + 1)
    end
    return acc
end

# What halving gave up on, at its depth, at adjacent numbers or when the pieces ran out: the
# design has not converged, unless it is only integrals ∫ p_j² / p that come out infinite, which
# nothing in the pieces where halving stopped would make finite. The same for the tails that
# stalled below the tolerance (`_extend!`): an ESS with weight on j and k is 0 if the integral of
# the pair, of j or of k is infinite.
function _settle!(acc::_Accumulator)
    K = size(acc.C, 1)
    for m in eachindex(acc.unresolved)
        acc.unresolved[m] || continue
        j = m - (2K + 1)
        (1 <= j <= K && acc.C[j, j] == Inf) || (acc.converged = false)
    end
    for (j, k) in acc.stalled
        Inf in (acc.C[j, k], acc.C[j, j], acc.C[k, k]) || (acc.converged = false)
    end
    return acc
end

# Masses and cross moments of a tail piece, against the totals so far.
function _negligible(sub::_Accumulator, acc::_Accumulator, rtol::Float64)
    K = size(acc.C, 1)
    all(m -> sub.q[m] <= rtol * acc.q[m], 1:(K + 1)) || return false
    @inbounds for k in 1:K, j in 1:k
        sub.C[j, k] <= rtol * acc.C[j, k] || return false
    end
    return true
end

function _nonincreasing(sub::_Accumulator, previous::_Accumulator)
    K = size(sub.C, 1)
    all(m -> sub.q[m] <= previous.q[m], 1:(K + 1)) || return false
    @inbounds for k in 1:K, j in 1:k
        sub.C[j, k] <= previous.C[j, k] || return false
    end
    return true
end

# The cross moments of a tail beyond its last two pieces, `sub` after `previous`: the geometric
# series in their ratio. The pieces of a slowly decaying tail are each below the tolerance long
# before their sum is (seven times the last for y^(-1.2)): stopping at two such pieces left the
# integrals about 11 rtol short, with `converged = true`. The tail is extended until this rest is
# below the tolerance too, and then added. Added as soon as two pieces were negligible, it
# overshot at coarse tolerances (32 rtol at 1e-3), where their ratio is not yet that of the tail.
function _rest_negligible(sub::_Accumulator, previous::_Accumulator, acc::_Accumulator, rtol::Float64)
    K = size(acc.C, 1)
    @inbounds for k in 1:K, j in 1:k
        sub.C[j, k] > 0 || continue
        ratio = sub.C[j, k] / previous.C[j, k]
        ratio < 1 - sqrt(eps()) || return false
        sub.C[j, k] * ratio / (1 - ratio) <= rtol * acc.C[j, k] || return false
    end
    return true
end

function _add_rest!(acc::_Accumulator, sub::_Accumulator, previous::_Accumulator)
    K = size(acc.C, 1)
    @inbounds for k in 1:K, j in 1:k
        sub.C[j, k] > 0 || continue
        ratio = sub.C[j, k] / previous.C[j, k]
        acc.C[j, k] += sub.C[j, k] * ratio / (1 - ratio)
    end
    return acc
end

# Extend one tail by pieces of doubling width until two in a row are negligible and shrinking,
# and what lies beyond them is negligible too (`_rest_negligible`). The masses are not
# extrapolated: they are the sums of the nodes' masses.
#
# Doubling makes the pieces of a power-law tail y^(-a) a geometric sequence with ratio 2^(1-a).
# For the cross moments ∫ p_j p_k / p the ratio can be close to one, or above it when the integral
# diverges. At the limit the rest of the sequence is summed as a geometric series when its ratio
# is below one, and set to infinity otherwise if the pieces are still not negligible (a ratio of
# one to rounding error is the logarithmic divergence at the boundary).
function _extend!(acc::_Accumulator, ctx::_QuadContext, edge::Float64, width::Float64, dir::Int)
    K = size(acc.C, 1)
    last = before = nothing
    lastnegligible = false
    for _ in 1:_MAX_TAIL_PANELS
        a, b = dir > 0 ? (edge, edge + width) : (edge - width, edge)
        (isfinite(a) && isfinite(b)) || break
        sub = _Accumulator(K, acc.panels !== nothing)
        _refine!(sub, ctx, _panel(ctx, a, b), copy(acc.q), 0)
        negligible = _negligible(sub, acc, ctx.rtol)
        settled = negligible && lastnegligible && _nonincreasing(sub, last) &&
                  _rest_negligible(sub, last, acc, ctx.rtol)
        _merge!(acc, sub)
        if settled
            _add_rest!(acc, sub, last)
            return acc
        end
        before, last, lastnegligible = last, sub, negligible
        edge = dir > 0 ? b : a
        width *= 2
    end
    (last === nothing || before === nothing) && return acc
    any(m -> last.q[m] > ctx.rtol * acc.q[m], 1:(K + 1)) && (acc.converged = false)
    @inbounds for k in 1:K, j in 1:k
        tail = last.C[j, k]
        tail > 0 || continue
        ratio = tail / before.C[j, k]
        # Also when the last piece is below the tolerance: for a ratio near one the rest is many
        # times it (14 times at y^(-1.1), which came out 8 rtol short).
        if ratio < 1 - sqrt(eps())
            acc.C[j, k] += tail * ratio / (1 - ratio)
        elseif tail > ctx.rtol * acc.C[j, k]
            acc.C[j, k] = Inf
        else
            # A tail that has stopped falling and holds less than the tolerance. Dropped, it made
            # a divergent integral finite: t(2) against t(4) at rtol = 1e-2 had an ESS of 0.067,
            # with `converged = true`. Whether the integral diverges is decided far out
            # (`_divergent_tails!`); unless that makes it infinite, or the integral of j or k
            # alone, in which case its value does not enter any ESS, the design has not
            # converged (`_settle!`).
            push!(acc.stalled, (j, k))
        end
    end
    return acc
end

# Whether ∫ p_j p_k / p diverges in the infinite tails of the reference: the integral is set to
# infinity for every pair whose integrand does not fall far out, whatever the extension found.
# The extension sees the tail out to where its pieces stop mattering, and for a component
# narrower than the reference in the body and heavier in the tails, that is before the tails
# take over: p_j² / p fell over the first pieces and the extension stopped near 15, while
# further out it rises without bound. SkewT(0, 0.5, 0, 50) against a normal reference had an
# ESS of 0.67 for 0, and a part of weight 1e-6 with a Student-t tail of index 2 against t(4)
# 0.94 for 0, both with `converged = true`.
#
# Decided from the tail indices where the type gives them for the reference and both components
# (`_tail_index`): the integrand falls like |y|^-(ν_j + ν_k - ν + 1), and diverges when
# ν_j + ν_k ≤ ν. Pair by pair: decided for the whole design, one component of unknown index
# sent every pair to the numerical test below, and TDist(2.0000001) against t(4) had an ESS of
# 0, for 1.2e-6 alone, once a normal was added. Otherwise from the logarithm of the integrand
# times the distance from the reference's median, at 1e50 and 1e100 interquartile ranges, as
# for the moments of a tilt (`_moment_end`): it must fall, and by a margin. At an index of
# exactly ν − ν_j it is level, the logarithmic divergence of t(2) against t(4), and rounding
# would decide. A tail within about 1e-6 of that edge counts as divergent, although its
# integral, about the inverse of that distance, is finite. Looked at nearer, 1e12 and 1e24 and
# then 1e4 and 1e8 interquartile ranges out, where a log density cannot be computed that far.
# The reference's log density is -Inf far out only by underflow or overflow, on an infinite
# side: that point is not used.
function _divergent_tails!(acc::_Accumulator, ctx::_QuadContext)
    K = length(ctx.components)
    reference = ctx.reference
    index = _tail_index(reference)
    indices = [_tail_index(d) for d in ctx.components]
    (maximum(reference) == Inf || minimum(reference) == -Inf) || return acc
    known(ν) = ν !== nothing && isfinite(ν)
    numerical = Tuple{Int,Int}[]
    for k in 1:K, j in 1:k
        if known(index) && known(indices[j]) && known(indices[k])
            indices[j] + indices[k] <= index && (acc.C[j, k] = Inf)
        else
            push!(numerical, (j, k))
        end
    end
    isempty(numerical) && return acc
    for dir in (-1, 1)
        (dir > 0 ? maximum(reference) == Inf : minimum(reference) == -Inf) || continue
        centre, far = _overflow_distance(ctx)
        spread = far / _OVERFLOW_IQRS
        (isfinite(spread) && spread > 0 && isfinite(centre)) || continue
        ys = [centre + dir * spread * t for t in (1.0e50, 1.0e100, 1.0e12, 1.0e24, 1.0e4, 1.0e8)]
        lp = [_far_logpdf(reference, y) for y in ys]
        lp[lp .== -Inf] .= NaN
        lq = [_far_logpdf(d, y) for y in ys, d in ctx.components]
        for (j, k) in numerical
            for m in (1, 3, 5)
                yn, yf = ys[m], ys[m + 1]
                dn, df = abs(yn - centre), abs(yf - centre)
                (isfinite(yf) && dn > 0 && df > 1.0e3 * dn) || continue
                a = lq[m, j] + lq[m, k] - lp[m] + log(dn)
                b = lq[m + 1, j] + lq[m + 1, k] - lp[m + 1] + log(df)
                (isnan(a) || isnan(b)) && continue
                (b == -Inf || b < a - 1.0e-6 * log(df / dn)) || (acc.C[j, k] = Inf)
                break
            end
        end
    end
    return acc
end

# A log density far out: -Inf or finite, NaN where it is not a number or is +Inf.
function _far_logpdf(d, y::Float64)
    isfinite(y) || return NaN
    l = Float64(logpdf(d, y))
    return l == Inf ? NaN : l
end

# Where each density has its mass: the interval between its quantiles at the smallest level of the
# mesh, for each part of a mixture separately. These are the cores from which pieces are graded.
function _cores!(cores::Vector{NTuple{2,Float64}}, d, u::Float64)
    push!(cores, (Float64(quantile(d, u)), Float64(cquantile(d, u))))
    return cores
end

function _cores!(cores::Vector{NTuple{2,Float64}}, d::Distributions.AbstractMixtureModel, u::Float64)
    foreach(part -> _cores!(cores, part, u), Distributions.components(d))
    return cores
end

function _cores!(cores::Vector{NTuple{2,Float64}}, d::Distributions.AffineDistribution, u::Float64)
    for (lo, hi) in _cores!(NTuple{2,Float64}[], d.ρ, u)
        a, b = d.μ + d.σ * lo, d.μ + d.σ * hi
        push!(cores, (min(a, b), max(a, b)))
    end
    return cores
end

# Beyond the core of a density, no piece is more than this many times as wide as its distance from
# the core plus a first step, an eighth of the core.
const _GRADE = 16

# A piece far wider than its distance from a core, a far breakpoint say, has its 12 nodes so far
# out that an integral ∫ p_j² / p that dies out near the core falls before the first of them,
# and the piece and its halves agree on zero. Such a piece is cut where the tail extension would
# cut it: at the core's edge plus steps that double, one eighth of the core first.
#
# With a `reference`, a point is placed only where its log density is above -Inf. A normal's
# squares the outcome, and beyond about 1.3e154 standard deviations it is -Inf while that of a
# slightly wider component is still finite: a node there makes ∫ p_j² / p infinite, and the
# doublings out to a far point put nodes there. Outside the reference's support that integral is
# infinite or zero whatever the cuts.
function _grade!(points::Vector{Float64}, cores::Vector{NTuple{2,Float64}}, reference = nothing)
    extra = Float64[]
    for (lo, hi) in cores
        (isfinite(lo) && isfinite(hi) && lo < hi) || continue
        step = (hi - lo) / 8
        for i in 1:(length(points) - 1)
            a, b = points[i], points[i + 1]
            c = max(a, hi)                                     # beyond the core, to the right
            if b - c > _GRADE * (c - hi + step)
                c > a && _seen(reference, c) && push!(extra, c)
                w = step
                s = hi + w
                while s < b
                    s > c && _seen(reference, s) && push!(extra, s)
                    w *= 2
                    s += w
                end
            end
            c = min(b, lo)                                     # and to the left
            if c - a > _GRADE * (lo - c + step)
                c < b && _seen(reference, c) && push!(extra, c)
                w = step
                s = lo - w
                while s > a
                    s < c && _seen(reference, s) && push!(extra, s)
                    w *= 2
                    s -= w
                end
            end
        end
    end
    isempty(extra) && return points
    append!(points, extra)
    return unique!(sort!(points))
end

_seen(::Nothing, x::Float64) = true
_seen(reference, x::Float64) = Float64(logpdf(reference, x)) > -Inf

# Width of the first piece of a tail: an eighth of the mesh, but no wider than `_grade!` allows a
# piece at the edge to be. Far points widen the mesh, and the tail on the other side would
# otherwise start with a piece as wide as they are far.
function _tail_width(points::Vector{Float64}, cores::Vector{NTuple{2,Float64}}, dir::Int)
    width = (points[end] - points[1]) / 8
    edge = dir > 0 ? points[end] : points[1]
    for (lo, hi) in cores
        (isfinite(lo) && isfinite(hi) && lo < hi) || continue
        distance = max(dir > 0 ? edge - hi : lo - edge, 0.0)
        width = min(width, _GRADE * (distance + (hi - lo) / 8))
    end
    return width
end

discretize(reference, components) = discretize(reference, components, Quadrature())

function discretize(reference::ContinuousUnivariateDistribution,
                    components::Union{AbstractVector,Tuple}, method::Quadrature)
    K = length(components)
    K >= 1 || throw(ArgumentError("at least one component is needed"))
    all(d -> d isa ContinuousUnivariateDistribution, components) ||
        throw(ArgumentError("quadrature needs continuous univariate distributions as components"))

    acc = _quadrature(reference, components, method)
    acc.converged ||
        @warn "Quadrature did not reach its tolerance; the design is returned with `converged = false`." rtol = method.rtol

    n = length(acc.x)
    order = sortperm(acc.x)
    M = permutedims(reshape(acc.rows, K, n))[order, :]
    x, β, M = _merge_equal_nodes(acc.x[order], acc.β[order], M)
    mass = acc.q[2:(K + 1)]
    return EvaluationDesign(x, β, M, mass, copy(mass), acc.q[1], acc.C, acc.converged)
end

# Nodes that are the same number are one node. They come from pieces a few units in the last
# place wide, whose nodes round onto each other: the quantile at 1/2 and the median computed
# from the upper tail differ by that much for two skew-t references in three. The rows of such
# nodes are the densities there times their weights, so they are proportional, and every measure
# of a design is a sum over rows homogeneous of degree one in each: adding the rows changes
# nothing but rounding. Merging the cut points instead could drop the end of a support where a
# density is unbounded, which other cut points can lie within a few units of.
function _merge_equal_nodes(x::Vector{Float64}, β::Vector{Float64}, M::Matrix{Float64})
    starts = [i == 1 || x[i] != x[i - 1] for i in eachindex(x)]
    all(starts) && return x, β, M
    group = cumsum(starts)
    merged, rows = zeros(group[end]), zeros(group[end], size(M, 2))
    for i in eachindex(x)
        merged[group[i]] += β[i]
        @views rows[group[i], :] .+= M[i, :]
    end
    return x[starts], merged, rows
end

# The integrals of one variable: every piece refined, both tails extended. With `keep` the
# accumulator also holds the pieces. With `clip` a breakpoint outside the range of the mesh is
# left out: for an axis of the grid, which shares its breakpoints with the other axis.
function _quadrature(reference, components, method::Quadrature; keep::Bool = false, clip::Bool = false)
    K = length(components)
    gx, gw = gauss(method.order)
    ctx = _QuadContext(reference, components, gx, gw, method.rtol)
    if clip && !isempty(method.breakpoints)
        points = _mesh(reference, components, Quadrature(; rtol = method.rtol, order = method.order))
        lo, hi = points[1], points[end]
        append!(points, filter(x -> lo < x < hi, method.breakpoints))
        unique!(sort!(points))
    else
        points = _mesh(reference, components, method)
    end
    # Pieces graded away from where each density has its mass (methodology §8.3).
    cores = NTuple{2,Float64}[]
    u = last(_mesh_levels(method.rtol))
    _cores!(cores, reference, u)
    foreach(d -> _cores!(cores, d, u), components)
    _grade!(points, cores, reference)

    # First pass for the totals that the tolerance is relative to, then the refinement.
    panels = [_panel(ctx, points[i], points[i + 1]) for i in 1:(length(points) - 1)]
    scale = zeros(3K + 2)
    foreach(P -> scale .+= P.q, panels)
    acc = _Accumulator(K, keep)
    foreach(P -> _refine!(acc, ctx, P, scale, 0), panels)

    _extend!(acc, ctx, points[1], _tail_width(points, cores, -1), -1)
    _extend!(acc, ctx, points[end], _tail_width(points, cores, +1), +1)
    _divergent_tails!(acc, ctx)

    C = acc.C
    for k in 1:K, j in 1:(k - 1)
        C[k, j] = C[j, k]
    end
    return _settle!(acc)
end
