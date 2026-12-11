# Optimal synthesis weights: docs/method/methodology.md §4.

"""
    SynthesisWeights

Result of [`synthesis_weights`](@ref).

# Fields

- `weights`: the optimal weights, in the order of the components of the design.
- `emr`, `ess`: expected misclassification rate and effective sample size of the mixture with
  these weights against the reference. `1 - ess` measures how incomplete the scenario set is.
- `epsilon`: strength of the prior; `0` for maximum likelihood.
- `modal_baseline`, `baseline`: whether no component may outweigh the baseline, and which
  component the baseline is.
- `tied`: components held at the weight of the baseline by that constraint (they would have a
  larger weight without it).
- `zero`: components with a weight of exactly zero (possible only when `epsilon == 0`).
- `multiplier`: multiplier of the constraint that the weights sum to one.
- `residual`: largest violation of the first-order conditions among the unconstrained weights.
- `iterations`, `converged`.
- `unique`: `false` when other weights do as well: when the constraints allow a step that leaves
  the mixture unchanged on the design, the components being linearly dependent there —
  duplicated scenarios, for instance. A component at zero counts: it can take weight along
  such a step. Possible with `epsilon == 0`, and with a positive `epsilon` too small for the search
  to resolve how its prior splits the weight. Linearly dependent components can still have
  unique weights, where the constraints allow no such step. A design in a precision below
  `Float64` is judged to the rounding of its masses: components dependent but for it count as
  dependent.
"""
struct SynthesisWeights{T<:AbstractFloat}
    weights::Vector{T}
    emr::T
    ess::T
    epsilon::T
    modal_baseline::Bool
    baseline::Int
    tied::BitVector
    zero::BitVector
    multiplier::T
    residual::T
    iterations::Int
    converged::Bool
    unique::Bool
end

function Base.show(io::IO, w::SynthesisWeights)
    return print(io, "SynthesisWeights(", round.(w.weights; digits = 4), ", emr = ",
                 round(w.emr; digits = 4), ", ess = ", round(w.ess; digits = 4), ")")
end

function Base.show(io::IO, ::MIME"text/plain", w::SynthesisWeights)
    K = length(w.weights)
    kind = w.epsilon == 0 ? "maximum likelihood" : "posterior mode, epsilon = $(round(w.epsilon; sigdigits = 4))"
    println(io, "SynthesisWeights for ", K, K == 1 ? " component (" : " components (", kind, ")")
    println(io, "  weights: ", round.(w.weights; digits = 4))
    println(io, "  EMR ", round(w.emr; digits = 4), ", ESS ", round(w.ess; digits = 4))
    if w.modal_baseline
        tied = findall(w.tied)
        println(io, "  baseline: component ", w.baseline, ", not outweighed by any other",
                isempty(tied) ? "" : "; tied with it: $tied")
    end
    any(w.zero) && println(io, "  at zero: ", findall(w.zero))
    w.unique || println(io, "  components are linearly dependent: the weights are not unique")
    print(io, "  ", w.converged ? "converged" : "NOT converged", " in ", w.iterations, " iterations")
    return nothing
end

# Tolerances of the active-set Newton method.
const _STEP_RTOL = 1.0e-10       # a face is solved when every Newton step is below this share of
                                 #   its weight: small weights are held to the same standard
const _BLIND_DECREMENT = 1.0e-12 # predicted gain below which the objective cannot rank two points
const _RESIDUAL_FLOOR = 1.0e-13  # first-order conditions met to rounding error
const _MAX_BLIND_STEPS = 60      # Newton steps on one face without help from the objective
const _MULTIPLIER_TOL = 1.0e-9   # a constraint is released when its multiplier is below minus this
const _ARMIJO = 1.0e-4
const _PIVOT_TOL = 1.0e-11       # smallest pivot of the scaled Hessian before it counts as
                                 #   singular, and largest eigenvalue that counts as zero
const _BOUNDARY_SHARE = 0.99     # of the way to zero, when the prior keeps the weights positive
const _SNAP_TO_ZERO = 1.0e-13    # maximum-likelihood weights below this are zero

# The smallest positive epsilon: ten thousand times the square root of the smallest normal
# number, rounded to a power of ten (1e-150 in Float64), so that weights of its order square.
_epsilon_floor(::Type{T}) where {T} = T(10)^(round(Int, log10(sqrt(floatmin(T)))) + 4)

# The same for a design solved in a higher precision than its own: the weights the prior keeps
# positive, at least epsilon / (1 + K epsilon), are rounded back to the design's type, and must
# not round to zero there. Twice the smallest positive number of that type, rounded up to a power
# of ten: 1e-44 in Float32, 1e-6 in Float16. Checked against Float64 alone, a Float32 design
# with epsilon = 1e-50 had a weight rounded to 0, not reported as such, and an epsilon of 0.
_epsilon_floor(::Type{W}, ::Type{T}) where {W,T} =
    W === T ? _epsilon_floor(W) : max(_epsilon_floor(W), exp10(W(ceil(log10(2 * Float64(nextfloat(zero(T))))))))

# Components that share one value: the baseline with those tied to it, then every other
# component that is not at zero.
function _blocks(K::Int, b::Int, modal::Bool, tied::BitVector, atzero::BitVector)
    blocks = Vector{Vector{Int}}()
    modal && push!(blocks, [b; findall(tied)])
    for j in 1:K
        (atzero[j] || (modal && (j == b || tied[j]))) && continue
        push!(blocks, [j])
    end
    return blocks
end

# Newton direction of the objective restricted to the blocks, subject to the weights summing to
# one: maximise g'd - d'Ad/2 with c'd = 0, where A is minus the Hessian. Returns the direction,
# the multiplier of the sum, and whether A was singular.
function _newton_direction(g::Vector{T}, H::Matrix{T}, blocks::Vector{Vector{Int}}) where {T}
    m = length(blocks)
    gr = [sum(j -> g[j], block) for block in blocks]
    c = T[length(block) for block in blocks]
    m == 1 && return zeros(T, 1), gr[1] / c[1], false, gr
    A = Matrix{T}(undef, m, m)
    for l in 1:m, i in 1:m
        A[i, l] = -sum(H[j, k] for j in blocks[i], k in blocks[l])
    end
    # Scale to a unit diagonal, so that singularity can be read off the pivots.
    s = [A[i, i] > 0 ? inv(sqrt(A[i, i])) : one(T) for i in 1:m]
    As = Symmetric(s .* A .* s')
    # A matrix with a non-finite entry has no factor, whatever the ridge below: the direction is
    # NaN, as OpenBLAS gives it (it reports success on a NaN pivot), and the search ends
    # unconverged instead of in a ridge loop that a stricter LAPACK would never leave.
    all(isfinite, As) || return fill(T(NaN), m), T(NaN), false, gr
    F = cholesky(As; check = false)
    singular = !issuccess(F) || minimum(abs2, diag(F.U)) < _PIVOT_TOL
    ridge = T(1.0e-8)
    while singular
        F = cholesky(Symmetric(As + ridge * I); check = false)
        issuccess(F) && break
        ridge *= 100
    end
    x = s .* (F \ (s .* gr))
    z = s .* (F \ (s .* c))
    ν = dot(c, x) / dot(c, z)
    d = x .- ν .* z
    # The steps sum to zero. The block with the largest terms is where the difference above loses
    # most to rounding, so its step is taken from the others instead: for a component of
    # negligible curvature (1e-211, far out in a tail of the reference) x and νz are both near
    # 1e86, and their difference had no correct digit, nor even the right sign.
    i = argmax(k -> c[k] * (abs(x[k]) + abs(ν * z[k])), 1:m)
    d[i] = -sum(k -> k == i ? zero(T) : c[k] * d[k], 1:m) / c[i]
    return d, ν, singular, gr
end

# The active constraint with the most negative multiplier, or 0 if all have the right sign.
function _violated(g::Vector{T}, ν::T, tied::BitVector, atzero::BitVector, barred::BitVector) where {T}
    worst, which = -T(_MULTIPLIER_TOL), 0
    for j in eachindex(g)
        barred[j] && continue
        multiplier = tied[j] ? g[j] - ν : atzero[j] ? ν - g[j] : continue
        multiplier < worst && ((worst, which) = (multiplier, j))
    end
    return which
end

# Move a component off zero by a small amount that raises the objective. The Hessian can be
# unbounded at zero (a component with heavier tails than the reference), so the Newton step from
# there is not usable. `blocks` are those of the current face, and `g`, `H` the derivatives of
# the objective at `α`.
function _nudge!(α::Vector{T}, trial::Vector{T}, β::Vector{T}, M::Matrix{T}, ε::T, j::Int, b::Int,
                 modal::Bool, blocks::Vector{Vector{Int}}, g::Vector{T}, H::Matrix{T}) where {T}
    # The gain must be measurable: where the objective bends sharply at zero, its optimum can be
    # a weight of 1e-18, which a gain within rounding error would chase for ever.
    current = _objective(β, M, α, ε)
    measurable = _measurable(current)
    δ = T(1.0e-3)
    while δ >= 1.0e-14
        trial .= (1 - δ) .* α
        trial[j] = δ
        if (!modal || trial[j] <= trial[b]) && _objective(β, M, trial, ε) > current + measurable
            α .= trial
            return true
        end
        δ /= 10
    end
    # The weight can also come from one block of the face alone. Along a near copy of component
    # j the objective is almost flat, and that move gains measurably where the one above, which
    # takes from every component, does not: without it the wrong one of two near twins could
    # stay at zero. Along such a direction the quadratic model is accurate, so a block is tried
    # only where it predicts a measurable gain, best first. Where the objective bends sharply at
    # zero the model sees no gain, and the small steps above have already looked for one.
    moves = [_transfer(g, H, α, j, b, modal, block, blocks) for block in blocks]
    for l in sortperm(first.(moves); rev = true)
        gain, δ = moves[l]
        gain > measurable || break
        block = blocks[l]
        while δ >= 1.0e-14
            trial .= α
            for k in block
                trial[k] -= δ / length(block)
            end
            trial[j] = δ
            if _objective(β, M, trial, ε) > current + measurable
                α .= trial
                return true
            end
            δ /= 10
        end
    end
    return false
end

# Smallest gain in the objective that can be told from rounding error.
_measurable(value::T) where {T} = T(1.0e-13) * (1 + abs(value))

# Moving weight from `block`, shared equally by its members, to the component j at zero, no
# further than keeps the weights non-negative and, with the modal constraint, none above the
# baseline: the gain the quadratic model predicts for the step to try first (-Inf where the move
# is not an ascent direction or the model is not finite), and that step, the model's best but at
# most half the way to the constraint, which is left to the Newton steps to reach. The gain is
# that of the step tried, not of the best one, which can be twice as far: a release predicted by
# a step that is never tried is refused.
function _transfer(g::Vector{T}, H::Matrix{T}, α::Vector{T}, j::Int, b::Int, modal::Bool,
                   block::Vector{Int}, blocks::Vector{Vector{Int}}) where {T}
    m = length(block)
    limit = m * α[block[1]]                 # the members of a block have the same weight
    if modal && b in block                  # the baseline loses δ / m: j must stay below it,
        limit = min(limit, m * α[b] / (m + 1))
        for other in blocks                 # and so must every free component
            other === block || (limit = min(limit, m * (α[b] - α[other[1]])))
        end
    elseif modal
        limit = min(limit, α[b])
    end
    slope = g[j] - sum(k -> g[k], block) / m
    curvature = -(H[j, j] - 2 * sum(k -> H[j, k], block) / m +
                  sum(H[k, i] for k in block, i in block) / m^2)
    (isfinite(slope) && isfinite(curvature) && slope > 0) || return T(-Inf), limit / 2
    δ = min(curvature > 0 ? slope / curvature : limit, limit / 2)
    return slope * δ - curvature * δ^2 / 2, δ
end

# A component at zero, not barred, whose multiplier is within the tolerance but to which moving
# weight from one block is predicted to gain measurably; 0 if there is none. Along a near copy
# of a component in the mixture the objective is so flat that a slope of 1e-10 can be worth
# moving the whole weight of the copy.
function _flat_release(α::Vector{T}, g::Vector{T}, H::Matrix{T}, value::T, atzero::BitVector,
                       barred::BitVector, blocks::Vector{Vector{Int}}, b::Int,
                       modal::Bool) where {T}
    measurable = _measurable(value)
    for j in eachindex(α)
        (atzero[j] && !barred[j]) || continue
        any(block -> first(_transfer(g, H, α, j, b, modal, block, blocks)) > measurable, blocks) &&
            return j
    end
    return 0
end

# A component tied with the baseline, not barred, whose multiplier is negative but within the
# tolerance, and without whose tie the Newton step gains measurably; 0 if there is none. Along a
# near copy the objective is so flat that a multiplier of 1e-10 can be worth moving much of the
# weight of a tied component: to its twin, itself tied with the baseline, for instance, which
# the tie prevents. The gain is predicted by the quadratic model for the step the next iteration
# takes first, and must also be found by the objective there: a tie released in vain would be
# met again at once. `dα` and `trial` are work space.
function _flat_untie(β::Vector{T}, M::Matrix{T}, ε::T, α::Vector{T}, g::Vector{T}, H::Matrix{T},
                     ν::T, tied::BitVector, atzero::BitVector, barred::BitVector, b::Int,
                     dα::Vector{T}, trial::Vector{T}) where {T}
    current = T(NaN)
    for t in eachindex(α)
        (tied[t] && !barred[t] && g[t] < ν) || continue
        isnan(current) && (current = _objective(β, M, α, ε))
        tied[t] = false
        blocks = _blocks(length(α), b, true, tied, atzero)
        d, _, _, gr = _newton_direction(g, H, blocks)
        _expand!(dα, d, blocks)
        tmax, blocking, kind = _longest_step(α, dα, ε, true, b, tied, atzero)
        tied[t] = true
        predicted = tmax * dot(gr, d) + tmax^2 * _quadratic(H, dα) / 2
        (isfinite(predicted) && predicted > _measurable(current)) || continue
        _step!(trial, α, dα, tmax, tmax, blocking, kind, b, ε)
        _objective(β, M, trial, ε) > current + _measurable(current) && return t
    end
    return 0
end

# dα' H dα over the components that move. One at zero can have an unbounded curvature (mass
# where the reference has almost none), and infinity times its zero step is NaN: the gain
# predicted for releasing a tie was then NaN, and a tie that costs 7.7e-11 in log π was kept.
function _quadratic(H::Matrix{T}, dα::Vector{T}) where {T}
    s = zero(T)
    for k in eachindex(dα), i in eachindex(dα)
        (dα[i] == 0 || dα[k] == 0) && continue
        s += dα[i] * H[i, k] * dα[k]
    end
    return s
end

# Weight from one component alone to another, where no release above finds a gain. Such a move
# can break constraints that no Newton step on the face breaks: from a component tied with the
# baseline (it falls below), to the baseline while it is tied (it rises above the components
# tied with it, which are all untied), or to a component at zero; and between two free
# components it goes along a direction that the ridge of a singular face holds back. Along a
# near copy the objective is almost flat, and such a move can gain measurably while every
# multiplier is within the tolerance: a near copy of the baseline holding weight while the
# baseline is tied, for instance. A move that would lift a component above the baseline, or the
# baseline below one tied with it, is not tried. The step is the quadratic model's best, at most
# the component's whole weight (99% of it with the prior, which keeps it positive) and at most
# half the way to the weight of the baseline, which is left to the Newton steps to reach. Moves
# are tried best first, where the model predicts a measurable gain, and one is made, halved where
# needed, only where the objective finds one. Returns whether a move was made.
function _flat_move!(α::Vector{T}, trial::Vector{T}, β::Vector{T}, M::Matrix{T}, ε::T,
                     g::Vector{T}, H::Matrix{T}, value::T, modal::Bool, b::Int, tied::BitVector,
                     atzero::BitVector) where {T}
    measurable = _measurable(value)
    K = length(α)
    basetied = modal && any(tied)
    moves = Tuple{T,Int,Int,T}[]           # gain, from, to, step
    for k in 1:K, j in 1:K
        (k == j || atzero[k] || α[k] <= 0) && continue
        modal && (tied[j] || (k == b && basetied)) && continue
        slope = g[j] - g[k]
        curvature = -(H[j, j] - 2 * H[j, k] + H[k, k])
        (isfinite(slope) && isfinite(curvature) && slope > 0) || continue
        limit = T(Inf)                      # to the weight of the baseline
        if modal && j != b
            limit = k == b ? (α[b] - α[j]) / 2 : α[b] - α[j]
        end
        if modal && k == b
            for i in 1:K
                (i == b || i == j || atzero[i]) || (limit = min(limit, α[b] - α[i]))
            end
        end
        δ = min(curvature > 0 ? slope / curvature : T(Inf),
                ε > 0 ? T(_BOUNDARY_SHARE) * α[k] : α[k], limit / 2)
        δ > 0 || continue
        gain = slope * δ - curvature * δ^2 / 2
        gain > measurable && push!(moves, (gain, k, j, δ))
    end
    isempty(moves) && return false
    current = _objective(β, M, α, ε)
    for (_, k, j, δ) in sort!(moves; rev = true)
        slope = g[j] - g[k]
        curvature = -(H[j, j] - 2 * H[j, k] + H[k, k])
        while slope * δ - curvature * δ^2 / 2 > measurable
            trial .= α
            trial[j] += δ
            trial[k] = δ == α[k] ? zero(T) : α[k] - δ
            if _objective(β, M, trial, ε) > current + _measurable(current)
                α .= trial
                atzero[k] = trial[k] == 0
                atzero[j] = false
                tied[k] = false
                j == b && fill!(tied, false)
                return true
            end
            δ /= 2
        end
    end
    return false
end

# The direction of each block, given to each of its members.
function _expand!(dα::Vector{T}, d::Vector{T}, blocks::Vector{Vector{Int}}) where {T}
    fill!(dα, zero(T))
    for (i, block) in enumerate(blocks), j in block
        dα[j] = d[i]
    end
    return dα
end

# Longest step along dα, at most 1, before a weight reaches zero or the weight of the baseline:
# its length, the component that meets that constraint (0 if none) and which one it is. With the
# prior, which keeps the weights positive, a step covers at most 99% of the way to zero.
function _longest_step(α::Vector{T}, dα::Vector{T}, ε::T, modal::Bool, b::Int, tied::BitVector,
                       atzero::BitVector) where {T}
    tmax, tpositive, blocking, kind = one(T), T(Inf), 0, :none
    for j in eachindex(α)
        atzero[j] && continue
        ingroup = modal && (j == b || tied[j])
        if dα[j] < 0
            t = -α[j] / dα[j]
            if ε > 0
                tpositive = min(tpositive, t)
            elseif !ingroup && t < tmax
                tmax, blocking, kind = t, j, :zero
            end
        end
        if modal && !ingroup && dα[j] > dα[b]
            t = (α[b] - α[j]) / (dα[j] - dα[b])
            t < tmax && ((tmax, blocking, kind) = (t, j, :tie))
        end
    end
    if T(_BOUNDARY_SHARE) * tpositive < tmax
        tmax, blocking, kind = T(_BOUNDARY_SHARE) * tpositive, 0, :none
    end
    return tmax, blocking, kind
end

# The point a step of length t along dα reaches, with the constraint met exactly when the step is
# the longest one.
function _step!(trial::Vector{T}, α::Vector{T}, dα::Vector{T}, t::T, tmax::T, blocking::Int,
                kind::Symbol, b::Int, ε::T) where {T}
    trial .= α .+ t .* dα
    if t == tmax && blocking != 0
        trial[blocking] = kind === :zero ? zero(T) : trial[b]
    end
    ε > 0 || (trial .= max.(trial, zero(T)))
    return trial
end

# Active-set Newton method for (4.2)–(4.3). The objective is concave and the constraints are
# linear, so the faces of the feasible set are searched one at a time: Newton steps on the
# current face until it is solved, with a constraint added when a step runs into it, then the
# constraint with the wrong multiplier sign, if any, released.
function _solve_weights(β::Vector{T}, M::Matrix{T}, ε::T, modal::Bool, b::Int, maxiter::Int) where {T}
    K = size(M, 2)
    modal = modal && K > 1
    α = fill(one(T) / K, K)
    if modal            # strictly inside: the baseline ahead of the others
        fill!(α, one(T) / (K + 1))
        α[b] = 2 * one(T) / (K + 1)
    end
    tied, atzero, barred = falses(K), falses(K), falses(K)
    g, H = zeros(T, K), zeros(T, K, K)
    dα, trial = zeros(T, K), zeros(T, K)
    ν, residual = T(NaN), T(Inf)
    solved = false
    blindsteps = 0
    iterations = 0

    while iterations < maxiter
        iterations += 1
        π = _emr_derivatives!(g, H, β, M, α)
        π > 0 || throw(ArgumentError("no component overlaps with the reference: the EMR is zero"))
        _objective_derivatives!(g, H, π, α, ε)
        blocks = _blocks(K, b, modal, tied, atzero)
        d, ν, _, gr = _newton_direction(g, H, blocks)
        _expand!(dα, d, blocks)
        residual = maximum(i -> abs(gr[i] / length(blocks[i]) - ν), eachindex(blocks))
        decrement = dot(gr, d)
        # Close to the optimum the objective is too flat to rank two points, so Newton steps are
        # taken without a line search until they are negligible. With a very small epsilon the
        # weights it keeps off zero are still far from their optimum at that stage; the cap is
        # for a Hessian so ill-conditioned that the steps never settle.
        smallstep = all(j -> abs(dα[j]) <= _STEP_RTOL * α[j], 1:K)
        blind = decrement <= _BLIND_DECREMENT
        blindsteps = blind ? blindsteps + 1 : 0
        facesolved = smallstep ||
                     (blind && (residual <= _RESIDUAL_FLOOR || blindsteps > _MAX_BLIND_STEPS))

        if !facesolved
            tmax, blocking, kind = _longest_step(α, dα, ε, modal, b, tied, atzero)
            current = blind ? zero(T) : _objective(β, M, α, ε)
            t, accepted = tmax, false
            for _ in 1:60
                _step!(trial, α, dα, t, tmax, blocking, kind, b, ε)
                # A step too short for its gain to be measured is taken on trust: it is along an
                # ascent direction, and is usually the last stretch to a constraint.
                if blind || t * decrement <= _BLIND_DECREMENT ||
                   _objective(β, M, trial, ε) >= current + _ARMIJO * t * decrement
                    accepted = true
                    break
                end
                t /= 2
            end

            if accepted
                α .= trial ./ sum(trial)
                if t == tmax && blocking != 0
                    kind === :zero ? (atzero[blocking] = true) : (tied[blocking] = true)
                    blindsteps = 0
                    # A constraint met without moving was released in vain: leave it in place.
                    t == 0 && (barred[blocking] = true)
                end
                # Other weights can reach zero in the same step (a near copy of the one that
                # blocks it): they are at zero too. Left free there, a component with mass where
                # the reference underflows has an unbounded curvature, and the Newton direction
                # was NaN from then on (converged = false, residual NaN).
                for j in eachindex(α)
                    if α[j] == 0 && !atzero[j] && !(modal && (j == b || tied[j]))
                        atzero[j] = true
                        blindsteps = 0
                    end
                end
                t > 0 && fill!(barred, false)
                continue
            end
        end

        # The face is solved (or no step improves on it): check the multipliers.
        release = _violated(g, ν, tied, atzero, barred)
        if release == 0           # a multiplier within the tolerance can still hide a gain
            release = _flat_release(α, g, H, log(π), atzero, barred, blocks, b, modal)
        end
        if release == 0 && modal  # and so can a tie,
            release = _flat_untie(β, M, ε, α, g, H, ν, tied, atzero, barred, b, dα, trial)
        end
        if release == 0 &&        # or a move from one component to another
           _flat_move!(α, trial, β, M, ε, g, H, log(π), modal, b, tied, atzero)
            blindsteps = 0
            continue
        end
        if release == 0
            solved = true
            break
        end
        if tied[release]
            tied[release] = false
            blindsteps = 0
        elseif _nudge!(α, trial, β, M, ε, release, b, modal, blocks, g, H)
            atzero[release] = false
            blindsteps = 0
        else
            # Nothing has moved, so the face stays solved as it was: were the count of steps
            # without help from the objective started again, the next such step would lift the
            # bar, and the same release would be refused again sixty steps later, for ever.
            barred[release] = true
        end
    end

    # A weight whose optimum is zero with a zero multiplier is approached from inside and never
    # reached: finish the job, so that zeros are exact.
    if ε == 0 && any(j -> !atzero[j] && α[j] <= _SNAP_TO_ZERO, 1:K)
        for j in 1:K
            α[j] <= _SNAP_TO_ZERO && ((α[j], atzero[j]) = (zero(T), true))
        end
        α ./= sum(α)
    end

    return (; α, tied, atzero, ν, residual, iterations, solved)
end

# Whether the weights are the only optimum: no step from them that keeps to the constraints
# leaves the objective unchanged to second order. Such a step leaves alone every weight that
# the first-order conditions hold at a constraint with a positive multiplier. It moves the free
# weights, the baseline with the components tied to it by such a multiplier, and, where the
# multiplier is zero, a component at zero (up only) or one tied with the baseline (not above
# it). Its direction is in the null space of the Hessian on those components, among the steps
# that sum to zero, and must take the signs allowed. The null space of the final face alone,
# without the components at zero, called a continuum of maximum-likelihood optima unique:
# mixtures of two uniforms with weights 0.1, 0.2 and 0.9 on the first, against a reference with
# 0.11, gave [0.9, 0.1, 0] where [0.9875, 0, 0.0125] does as well, as does every point between.
#
# `u` is the rounding unit of the design's masses. Rounding them moves a multiplier by about u
# and a curvature by about u², and makes dependent components independent by as much, so the
# tolerances are at least 16u and (16u)². With those of the search alone, the mixtures above
# rounded to Float32 had a multiplier of 3.3e-8 at zero, and in Float16 one of 3.3e-5 with a
# curvature of 7.6e-8 along the segment of optima: both were called unique.
function _unique_weights(β::Vector{T}, M::Matrix{T}, α::Vector{T}, ε::T, modal::Bool, b::Int,
                         tied::BitVector, atzero::BitVector, u::Float64) where {T}
    K = length(α)
    K == 1 && return true
    g, H = zeros(T, K), zeros(T, K, K)
    π = _emr_derivatives!(g, H, β, M, α)
    _objective_derivatives!(g, H, π, α, ε)
    _, ν, _, _ = _newton_direction(g, H, _blocks(K, b, modal, tied, atzero))
    slack = 16u
    tol = T(max(_MULTIPLIER_TOL, slack)) * max(1, abs(ν))
    # The coordinates of a step, each a set of components that move together, and the sign it
    # may take: 0 either, 1 up only, -1 not above the baseline (the first coordinate). A
    # component at zero whose curvature is not finite cannot move.
    coords, signs = Vector{Vector{Int}}(), Int[]
    if modal
        push!(coords, [b; [t for t in findall(tied) if g[t] - ν > tol]])
        push!(signs, 0)
    end
    for j in 1:K
        modal && j == b && continue
        allowed = atzero[j] ? (ν - g[j] <= tol && all(isfinite, view(H, :, j)) ? 1 : nothing) :
                  modal && tied[j] ? (g[j] - ν <= tol ? -1 : nothing) : 0
        allowed === nothing && continue
        push!(coords, [j])
        push!(signs, allowed)
    end
    m = length(coords)
    m == 1 && return true
    # The Hessian on the coordinates, scaled to a unit diagonal as in `_newton_direction`, on the
    # steps that sum to zero (an orthonormal basis Z of them in the scaled coordinates). In
    # Float64, whatever the type of the design: the tolerances are those of Float64, and the
    # eigenvalues and null spaces of LinearAlgebra need a floating-point type of LAPACK. Where it
    # is not finite, the search has not converged, and this test decides nothing.
    A = Float64[-sum(H[j, k] for j in coords[r], k in coords[c]) for r in 1:m, c in 1:m]
    all(isfinite, A) || return true
    s = [A[i, i] > 0 ? inv(sqrt(A[i, i])) : 1.0 for i in 1:m]
    Z = nullspace(reshape(s .* Float64[length(c) for c in coords], 1, m))
    F = eigen(Symmetric(Z' * (s .* A .* s') * Z))
    null = findall(<=(max(_PIVOT_TOL, slack^2)), F.values)
    isempty(null) && return true
    N = Z * F.vectors[:, null]                          # orthonormal, in the scaled coordinates
    # The sign constraints as rows: a step x of the null space, N x, must have G x ≥ 0.
    rows = Vector{Float64}[]
    for (r, allowed) in enumerate(signs)
        allowed == 1 && push!(rows, N[r, :])
        if allowed == -1
            row = s[1] .* N[1, :] .- s[r] .* N[r, :]
            push!(rows, row ./ max(s[1], s[r]))
        end
    end
    isempty(rows) && return false
    return !_has_direction(permutedims(reduce(hcat, rows)))
end

# Whether some x ≠ 0 has G x ≥ 0, each row to within rounding: a step of unit size, measured by
# its largest coordinate, with G x ≥ -tol (the rows have norms of at most 2). If G has a null
# vector, it does. Otherwise, for each coordinate and sign, whether x_i ≥ 1 (or x_i ≤ -1) can be
# had with G x ≥ -tol: a least-distance problem, solved by nonnegative least squares, 2k of them
# for k columns. Tried one by one, the edges of the cone were binomial(q, k - 1), and beyond 10⁵
# of them the answer was yes without looking: ten pairs of copies at zero (21 components, 167,960
# edges) were called not unique, where the baseline alone reproduces the reference and every
# other component takes mass from the same node.
function _has_direction(G::Matrix{Float64})
    q, k = size(G)
    tol = sqrt(eps(Float64))
    rank(G; atol = tol) < k && return true
    A = [G; zeros(1, k)]
    h = [fill(-tol, q); 1.0]
    for i in 1:k, σ in (1.0, -1.0)
        A[q + 1, :] .= 0.0
        A[q + 1, i] = σ
        _consistent(A, h) && return true
    end
    return false
end

# Whether A x ≥ h has a solution, by least distance programming (Lawson and Hanson, *Solving Least
# Squares Problems*, 1974, ch. 23): with u ≥ 0 the nonnegative least-squares solution of
# [A'; h'] u = e, e the last unit vector, and r = [A'; h'] u - e, there is none if r = 0, and
# otherwise x = -r[1:k] / r[end] is the one of least norm. The candidate is checked against the
# system, so that rounding cannot make a solution of one that is not. A search that did not
# finish counts as a solution, the cautious answer here: the weights are then called not unique.
function _consistent(A::Matrix{Float64}, h::Vector{Float64})
    k = size(A, 2)
    E = [permutedims(A); permutedims(h)]
    e = zeros(k + 1)
    e[end] = 1
    u, finished = _nnls(E, e)
    finished || return true
    r = E * u - e
    r[end] < 0 || return false
    x = r[1:k] ./ -r[end]
    return all(A * x .>= h .- 1.0e-10 * max(1, norm(x, Inf)))
end

# The u ≥ 0 that minimises ‖E u - f‖, by the active-set method of Lawson and Hanson (1974,
# ch. 23), and whether it finished within 3n steps for n columns.
function _nnls(E::Matrix{Float64}, f::Vector{Float64})
    n = size(E, 2)
    u, passive = zeros(n), falses(n)
    tol = 10 * eps() * maximum(size(E)) * max(1, maximum(abs, E))
    for _ in 1:(3n)
        w = E' * (f - E * u)
        t = 0
        for j in 1:n
            !passive[j] && w[j] > tol && (t == 0 || w[j] > w[t]) && (t = j)
        end
        t == 0 && return u, true
        passive[t] = true
        while true
            z = zeros(n)
            z[passive] = E[:, passive] \ f
            if all(j -> !passive[j] || z[j] > 0, 1:n)
                u = z
                break
            end
            # Back along the way from u to z, to where the first weight reaches zero (at once for
            # a weight that is zero already, where the ratio would be 0 / 0).
            α, q = findmin(j -> !passive[j] || z[j] > 0 ? Inf : u[j] == 0 ? 0.0 : u[j] / (u[j] - z[j]), 1:n)
            u .+= α .* (z .- u)
            u[q] = 0.0
            for j in 1:n
                passive[j] && u[j] <= tol && ((passive[j], u[j]) = (false, 0.0))
            end
        end
    end
    return u, false
end

"""
    synthesis_weights(design; epsilon = default_epsilon(design), modal_baseline = true,
                      baseline = 1, maxiter = 1000)

Weights `α` on the components of `design` that make their mixture as concordant as possible with
the reference: the maximiser of

    log π(α) + epsilon * Σ_j log α_j      subject to   α_j ≥ 0,   Σ_j α_j = 1,

where `π(α)` is the expected misclassification rate of the mixture ([`emr`](@ref)). Returns a
[`SynthesisWeights`](@ref).

# Keywords

- `epsilon`: strength of the Dirichlet prior that keeps every weight positive. The default,
  `0.005 / K` for `K` components, gives the posterior mode of the paper. `epsilon = 0` gives the
  maximum-likelihood weights, which are typically zero for several components. A positive value
  below `1e-150` is refused: the weights it keeps positive are of its order, and their squares
  would underflow.
- `modal_baseline`: require that no component outweighs the baseline, `α_baseline ≥ α_j`.
- `baseline`: index of the baseline among the components.
- `maxiter`: limit on the number of Newton steps.

A design in a precision below `Float64` (`Float32`) is solved in `Float64`, and the weights
rounded back to its type.

The problem is concave, so the solution is the global optimum; it is unique unless the result has
`unique == false`. With `epsilon = 0`, how the weight is split between two nearly identical
components is known only as far as the objective can tell them apart (for two normals 10⁻⁶
apart, not at all); [`redundant`](@ref) lists such pairs. With `epsilon = 0` and the modal
constraint, near copies of two components (10⁻³ to 4×10⁻² apart in L1 in the cases found) can
also stop the search short of the optimum, by up to about 3×10⁻⁸ in `log π`, with
`converged` and `unique` true; the posterior mode with a tiny `epsilon` (10⁻¹⁵) is then higher,
and is the way to check (a prior that weak may not split the weight of near copies, and the
result then says that its weights are not unique: its EMR is what counts). The default, the
posterior mode, is not affected. The weights measure how concordant each component is with the
reference relative to the others; they are not probabilities of the scenarios.

# Examples

```julia
design = discretize(reference, [baseline, scenario1, scenario2])
mode = synthesis_weights(design)                    # posterior mode
mle  = synthesis_weights(design; epsilon = 0)       # maximum likelihood
mode.weights, mode.emr, 1 - mode.ess
```
"""
function synthesis_weights(design::EvaluationDesign{T}; epsilon::Real = default_epsilon(design),
                           modal_baseline::Bool = true, baseline::Integer = 1,
                           maxiter::Integer = 1000) where {T}
    K = _ncomponents(design)
    (isfinite(epsilon) && epsilon >= 0) ||
        throw(ArgumentError("epsilon must be finite and non-negative; got $epsilon"))
    1 <= baseline <= K || throw(ArgumentError("baseline must be between 1 and $K; got $baseline"))
    maxiter >= 1 || throw(ArgumentError("maxiter must be positive; got $maxiter"))

    # The tests of the search are set for double precision, below what a Float32 can resolve: a
    # design in a lower precision is solved in Float64, and the weights rounded back.
    W = eps(T) > eps(Float64) ? Float64 : T
    # The weights the prior keeps off zero are of the order of epsilon, and the curvature it adds
    # is epsilon / α²: below about 1e-161 in Float64 α² underflows, the Hessian is -Inf and the
    # search ended with NaN and wrong weights. No such epsilon means anything; zero is the
    # maximum likelihood.
    floor = _epsilon_floor(W, T)
    epsilon == 0 || epsilon >= floor ||
        throw(ArgumentError("epsilon must be 0 or at least $floor: below that the weights it " *
                            "keeps positive are too small to square in $W" *
                            (W === T ? "" : " or to be told from zero in $T") * ". Use " *
                            "epsilon = 0 for the maximum-likelihood weights; got $epsilon"))
    β, M = W === T ? (design.β, design.M) : (Vector{W}(design.β), Matrix{W}(design.M))
    s = _solve_weights(β, M, W(epsilon), modal_baseline, Int(baseline), Int(maxiter))
    converged = s.solved && s.residual <= 1.0e-8 * max(1, abs(s.ν))
    converged ||
        @warn "The weight search did not converge." iterations = s.iterations residual = s.residual
    unique = _unique_weights(β, M, s.α, W(epsilon), modal_baseline && K > 1, Int(baseline), s.tied, s.atzero,
                             Float64(eps(T)) / 2)
    unique ||
        @warn "The components are linearly dependent on this design (duplicated scenarios?): the weights are not unique."
    α = Vector{T}(s.α)
    return SynthesisWeights(α, _emr(design.β, design.M, α), _ess(design.mass, design.C, α),
                            T(epsilon), modal_baseline, Int(baseline), s.tied, s.atzero, T(s.ν),
                            T(s.residual), s.iterations, converged, unique)
end
