# The Bayesian vector autoregression of Giannone, Lenza and Primiceri (2015), with the
# hyperparameters of its priors estimated: docs/method/bvar.md, cited below as "bvar §n".
# Written from the formulas there; no code of the authors' package is adapted.

const _BVAR_BOUNDS = (lambda = (1.0e-4, 5.0), mu = (1.0e-4, 50.0), delta = (1.0e-4, 50.0), alpha = (0.1, 5.0))
# The coarse grid from which the search for the mode also starts: bvar §7.2.
const _BVAR_SCAN = (lambda = (0.001, 0.01, 0.05, 0.2, 1.0), mu = (0.03, 0.3, 3.0, 30.0), delta = (0.03, 0.3, 3.0, 30.0))

# The gamma density with a given mode and standard deviation: bvar (6.2).
function _gamma_from_mode(mode, sd)
    r = mode^2 / sd^2
    shape = (2 + r + sqrt((4 + r) * r)) / 2
    return Distributions.Gamma(shape, sqrt(sd^2 / shape))
end

const _BVAR_HYPERPRIORS = (lambda = _gamma_from_mode(0.2, 0.4), mu = _gamma_from_mode(1.0, 1.0),
                           delta = _gamma_from_mode(1.0, 1.0),
                           psi = Distributions.InverseGamma(0.02^2, 0.02^2))

# The data of a model and the choices that define its prior. `Y` and `X` are the sample after
# the first `lags` observations, which are kept in `initial`.
struct _BVARModel
    Y::Matrix{Float64}
    X::Matrix{Float64}
    initial::Matrix{Float64}
    lags::Int
    ybar::Vector{Float64}                  # average of the initial observations
    prior_mean::Matrix{Float64}            # b of bvar (4.2)
    ar_variance::Vector{Float64}           # residual variances of first-order autoregressions
    constant_variance::Float64
    sum_of_coefficients::Bool
    single_unit_root::Bool
    estimate_psi::Bool
    estimate_alpha::Bool
    hyperpriors::Bool
    stationary::Vector{Int}
end

_nvariables(m::_BVARModel) = size(m.Y, 2)
_dof(m::_BVARModel) = _nvariables(m) + 2

# Regressors of a vector autoregression with a constant: the row of period t is
# (1, y_{t-1}', …, y_{t-p}'), for t = p + 1, …, size(data, 1).
function _lagged(data::AbstractMatrix, p::Integer)
    total, n = size(data)
    X = ones(total - p, 1 + n * p)
    for s in 1:p, j in 1:n, t in 1:(total - p)
        X[t, 1 + (s - 1) * n + j] = data[p + t - s, j]
    end
    return X
end

# Residual variance of y_t = a + ρ y_{t-1} + e_t, with the degrees-of-freedom correction.
function _ar1_variance(y::AbstractVector)
    T = length(y)
    Z = hcat(ones(T - 1), y[1:(T - 1)])
    e = y[2:T] - Z * (Z \ y[2:T])
    return dot(e, e) / (T - 3)
end

function _bvar_model(data::AbstractMatrix{<:Real}; lags::Integer, sum_of_coefficients::Bool, single_unit_root::Bool,
                     estimate_psi::Bool, estimate_alpha::Bool, hyperpriors::Bool, stationary,
                     constant_variance::Real)
    total, n = size(data)
    n >= 1 || throw(ArgumentError("the data have no variables: give each variable as a column"))
    lags >= 1 || throw(ArgumentError("`lags` must be at least 1"))
    all(isfinite, data) || throw(ArgumentError("the data have missing or infinite values"))
    total - lags >= 4 ||
        throw(ArgumentError("$total observations are too few for $lags lags: at least $(lags + 4) are needed"))
    stationary isa Real && (stationary = [stationary])
    all(x -> x isa Real && isinteger(x), stationary) ||
        throw(ArgumentError("`stationary` must hold positions of variables, as whole numbers; got $stationary"))
    stationary = sort!(Int[x for x in stationary])
    all(in(1:n), stationary) && allunique(stationary) ||
        throw(ArgumentError("`stationary` must hold distinct positions of variables, between 1 and $n"))
    (isfinite(constant_variance) && constant_variance > 0) ||
        throw(ArgumentError("`constant_variance` must be positive and finite; got $constant_variance"))
    data = Matrix{Float64}(data)
    Y = data[(lags + 1):end, :]
    b = zeros(1 + n * lags, n)
    for i in 1:n
        b[1 + i, i] = i in stationary ? 0.0 : 1.0
    end
    variances = [_ar1_variance(view(Y, :, i)) for i in 1:n]
    for i in 1:n
        spread = maximum(view(Y, :, i)) - minimum(view(Y, :, i))
        spread > 0 && variances[i] > (1.0e-10 * spread)^2 ||
            throw(ArgumentError("variable $i is constant, or an exact function of its own lag"))
    end
    return _BVARModel(Y, _lagged(data, lags), data[1:lags, :], lags, vec(sum(data[1:lags, :]; dims = 1)) ./ lags,
                      b, variances, Float64(constant_variance), sum_of_coefficients, single_unit_root,
                      estimate_psi, estimate_alpha, hyperpriors, stationary)
end

# ---------------------------------------------------------------------------------------------
# Hyperparameters: the estimated ones as a vector, in the order λ, ψ, δ, μ, α
# ---------------------------------------------------------------------------------------------

function _free(m::_BVARModel)
    names = [:lambda]
    m.estimate_psi && append!(names, fill(:psi, _nvariables(m)))
    m.single_unit_root && push!(names, :delta)
    m.sum_of_coefficients && push!(names, :mu)
    m.estimate_alpha && push!(names, :alpha)
    return names
end

function _bounds(m::_BVARModel)
    lower, upper = Float64[], Float64[]
    seen = 0
    for name in _free(m)
        if name === :psi
            seen += 1
            push!(lower, m.ar_variance[seen] / 100)
            push!(upper, m.ar_variance[seen] * 100)
        else
            push!(lower, first(_BVAR_BOUNDS[name]))
            push!(upper, last(_BVAR_BOUNDS[name]))
        end
    end
    return lower, upper
end

function _start(m::_BVARModel)
    start = Float64[]
    seen = 0
    for name in _free(m)
        if name === :psi
            seen += 1
            push!(start, m.ar_variance[seen])
        else
            push!(start, name === :lambda ? 0.2 : name === :alpha ? 2.0 : 1.0)
        end
    end
    return start
end

# All hyperparameters, with those that are not estimated at their fixed values. `mu` and `delta`
# are `Inf` when their prior is off.
function _hyperparameters(m::_BVARModel, γ::AbstractVector)
    n = _nvariables(m)
    i = 1
    lambda = γ[i]
    psi = m.estimate_psi ? collect(Float64, γ[(i + 1):(i + n)]) : (_dof(m) - n - 1) .* m.ar_variance
    m.estimate_psi && (i += n)
    delta = m.single_unit_root ? γ[i += 1] : Inf
    mu = m.sum_of_coefficients ? γ[i += 1] : Inf
    alpha = m.estimate_alpha ? γ[i += 1] : 2.0
    return (; lambda = Float64(lambda), mu = Float64(mu), delta = Float64(delta), psi, alpha = Float64(alpha))
end

# ---------------------------------------------------------------------------------------------
# The conjugate model given the hyperparameters: bvar §4, §5 and §7.1
# ---------------------------------------------------------------------------------------------

# Prior variances of the coefficients of one equation, up to the residual variance: bvar (4.2).
function _omega(m::_BVARModel, h)
    n, p = _nvariables(m), m.lags
    ω = Vector{Float64}(undef, 1 + n * p)
    ω[1] = m.constant_variance
    for s in 1:p, j in 1:n
        ω[1 + (s - 1) * n + j] = (_dof(m) - n - 1) * h.lambda^2 / (s^h.alpha * h.psi[j])
    end
    return ω
end

# The artificial observations of the sum-of-coefficients and single-unit-root priors:
# bvar (4.3) and (4.4).
function _artificial(m::_BVARModel, h)
    n, p = _nvariables(m), m.lags
    rows = (m.sum_of_coefficients ? n : 0) + (m.single_unit_root ? 1 : 0)
    Yd, Xd = zeros(rows, n), zeros(rows, 1 + n * p)
    r = 0
    if m.single_unit_root
        r += 1
        Xd[r, 1] = 1 / h.delta
        for j in 1:n
            Yd[r, j] = m.ybar[j] / h.delta
            for s in 1:p
                Xd[r, 1 + (s - 1) * n + j] = m.ybar[j] / h.delta
            end
        end
    end
    if m.sum_of_coefficients
        for j in 1:n
            Yd[r + j, j] = j in m.stationary ? 0.0 : m.ybar[j] / h.mu
            for s in 1:p
                Xd[r + j, 1 + (s - 1) * n + j] = m.ybar[j] / h.mu
            end
        end
    end
    return Yd, Xd
end

# A sample (Y, X) under the prior (4.1): posterior mean of the coefficients, the matrix S of
# (5.1), the triangular factor R with R'R = X'X + Ω⁻¹, and the logarithm of (5.3). The prior
# enters as further rows of the sample, (7.1), so that X'X is never formed.
function _conjugate(Y::AbstractMatrix, X::AbstractMatrix, b::AbstractMatrix, ω::AbstractVector,
                    ψ::AbstractVector, d::Integer)
    T, n = size(Y)
    k = length(ω)
    Xs, Ys = Matrix{Float64}(undef, T + k, k), Matrix{Float64}(undef, T + k, n)
    Xs[1:T, :] .= X
    Ys[1:T, :] .= Y
    fill!(view(Xs, (T + 1):(T + k), :), 0.0)
    for i in 1:k
        w = 1 / sqrt(ω[i])
        Xs[T + i, i] = w
        for j in 1:n
            Ys[T + i, j] = w * b[i, j]
        end
    end
    F = qr(Xs)
    B = F \ Ys
    E = Ys - Xs * B
    S = Symmetric(E' * E)
    R = UpperTriangular(Matrix(F.R))
    logdet_precision = 2 * sum(log ∘ abs, diag(R))
    # √ψ_i √ψ_j rather than √(ψ_i ψ_j): the product underflows to 0 for ψ below 1e-162 (data in
    # units of 1e-81), and S ./ 0 is infinite.
    root = sqrt.(ψ)
    scaled = Symmetric(I + S ./ (root * root'))
    logdet_scale = sum(log, ψ) + logdet(cholesky(scaled))
    logm = -n * T * log(π) / 2 + sum(loggamma((T + d - j) / 2) - loggamma((d - j) / 2) for j in 0:(n - 1)) -
           n * sum(log, ω) / 2 + d * sum(log, ψ) / 2 - n * logdet_precision / 2 - (T + d) * logdet_scale / 2
    return (; B, S, R, logm)
end

# Everything that depends on the hyperparameters: the posterior of bvar (5.2) and the logarithm
# of the marginal likelihood (5.4).
function _posterior(m::_BVARModel, h)
    ω = _omega(m, h)
    Yd, Xd = _artificial(m, h)
    d = _dof(m)
    full = _conjugate(vcat(m.Y, Yd), vcat(m.X, Xd), m.prior_mean, ω, h.psi, d)
    normalising = isempty(Yd) ? 0.0 : _conjugate(Yd, Xd, m.prior_mean, ω, h.psi, d).logm
    scale = Symmetric(Matrix(full.S) + Diagonal(h.psi))
    return (; coefficients = full.B, scale, R = full.R, dof = size(m.Y, 1) + size(Yd, 1) + d,
            logml = full.logm - normalising)
end

function _log_hyperprior(m::_BVARModel, h)
    m.hyperpriors || return 0.0
    n = _nvariables(m)
    total = Distributions.logpdf(_BVAR_HYPERPRIORS.lambda, h.lambda)
    m.sum_of_coefficients && (total += Distributions.logpdf(_BVAR_HYPERPRIORS.mu, h.mu))
    m.single_unit_root && (total += Distributions.logpdf(_BVAR_HYPERPRIORS.delta, h.delta))
    if m.estimate_psi
        total += sum(x -> Distributions.logpdf(_BVAR_HYPERPRIORS.psi, x / (_dof(m) - n - 1)), h.psi)
    end
    return total
end

_inside(γ, lower, upper) = all(lower[i] <= γ[i] <= upper[i] for i in eachindex(γ))

# Logarithm of the posterior density of the estimated hyperparameters, up to a constant:
# bvar (6.1). `-Inf` outside the bounds.
function _log_posterior(m::_BVARModel, γ::AbstractVector, lower, upper)
    _inside(γ, lower, upper) || return -Inf, nothing
    h = _hyperparameters(m, γ)
    posterior = _posterior(m, h)
    return posterior.logml + _log_hyperprior(m, h), posterior
end

# ---------------------------------------------------------------------------------------------
# The mode: bvar §7.2
# ---------------------------------------------------------------------------------------------

function _central_gradient(f, x; step = 1.0e-4)
    g = similar(x)
    for i in eachindex(x)
        h = step * max(1.0, abs(x[i]))
        xi = x[i]
        x[i] = xi + h
        up = f(x)
        x[i] = xi - h
        down = f(x)
        x[i] = xi
        g[i] = (up - down) / (2h)
    end
    return g
end

# Minimum of a smooth function by BFGS with a backtracking line search and gradients by central
# differences. Returns the point, the value, whether it converged and the iterations taken.
# Two of its rules are not optional; see rules 1 and 2 of bvar §7.2 and the test "the search for
# the mode where it used to fail".
# 1. The first inverse Hessian is the identity divided by the largest component of the gradient.
#    Before the first update it is replaced by the scaling of Nocedal and Wright (2006, (6.20)),
#    and no coordinate moves by more than `maxstep` in one iteration. Without this the first step
#    is minus the gradient, which is in the thousands for a large model. That step took a logit
#    to where the objective is flat and lower than at the start, and the search stopped there
#    reporting convergence. Each coordinate is clipped on its own. Scaling the whole direction
#    down to its longest coordinate stalled the search: a coordinate running to a bound took
#    the whole step at every iteration, and the others moved by a thousandth.
# 2. A step is taken only if it lowers the value. Near the minimum the Armijo term is smaller
#    than the rounding error of the value, and a step that changed nothing was taken a thousand
#    times.
function _bfgs(f, x0::Vector{Float64}; gtol = 1.0e-5, maxiter = 1000, maxstep = 1.0)
    x = copy(x0)
    fx = f(x)
    isfinite(fx) || throw(ArgumentError("the objective is not finite at the starting point"))
    g = _central_gradient(f, x)
    n = length(x)
    initial(g) = Matrix{Float64}(I, n, n) ./ max(1.0, norm(g, Inf))
    H = initial(g)
    rescaled = false
    for iteration in 1:maxiter
        norm(g, Inf) <= gtol && return x, fx, true, iteration - 1
        direction = -(H * g)
        slope = dot(direction, g)
        if slope >= 0                                  # not a descent direction: start again
            H, rescaled = initial(g), false
            direction = -(H * g)
            slope = dot(direction, g)
        end
        if norm(direction, Inf) > maxstep
            clipped = clamp.(direction, -maxstep, maxstep)
            if dot(clipped, g) < 0
                direction = clipped
            else                                       # clipping lost descent: scale instead
                direction .*= maxstep / norm(direction, Inf)
            end
            slope = dot(direction, g)
        end
        step, xnew, fnew = 1.0, x, fx
        accepted = false
        for _ in 1:60
            xnew = x + step * direction
            fnew = f(xnew)
            if isfinite(fnew) && fnew < fx && fnew <= fx + 1.0e-4 * step * slope
                accepted = true
                break
            end
            step /= 2
        end
        # No lower value along the direction: the differences of the objective are at the level
        # of its rounding error. Converged if the gradient is small all the same.
        accepted || return x, fx, norm(g, Inf) <= 100 * gtol, iteration
        gnew = _central_gradient(f, xnew)
        s, y = xnew - x, gnew - g
        sy = dot(s, y)
        if sy > 1.0e-12 * norm(s) * norm(y)
            if !rescaled
                H = Matrix{Float64}(I, n, n) .* (sy / dot(y, y))
                rescaled = true
            end
            ρ = 1 / sy
            V = I - ρ * s * y'
            H = V * H * V' + ρ * s * s'
        end
        x, fx, g = xnew, fnew, gnew
    end
    return x, fx, false, maxiter
end

# Further starting points for the search: the highest points of the grid `_BVAR_SCAN` over λ, μ
# and δ, the other hyperparameters at their starting values, each at least two steps of the grid
# from the others in some coordinate. bvar §7.2.
function _scan_starts(m::_BVARModel, lower, upper; count = 3)
    names = _free(m)
    base = _start(m)
    axes = [haskey(_BVAR_SCAN, name) ? collect(_BVAR_SCAN[name]) : [base[i]] for (i, name) in enumerate(names)]
    points = Tuple{Float64,Vector{Int},Vector{Float64}}[]
    for index in Iterators.product((eachindex(a) for a in axes)...)
        γ = [axes[i][index[i]] for i in eachindex(axes)]
        value = first(_log_posterior(m, γ, lower, upper))
        isfinite(value) && push!(points, (value, collect(index), γ))
    end
    sort!(points; by = first, rev = true)
    chosen = Tuple{Vector{Int},Vector{Float64}}[]
    for (_, index, γ) in points
        all(c -> maximum(abs.(first(c) .- index)) >= 2, chosen) && push!(chosen, (index, γ))
        length(chosen) == count && break
    end
    return last.(chosen)
end

# A hyperparameter whose posterior still rises toward a bound of its range has its mode on the
# bound. The search, in logits, stops short of it: where the gradient in the logit, about the
# distance to the bound times the slope of `f`, is below its tolerance, 1e-5 to 1e-10 of the
# range inside. One within `near` of its range of a bound is moved onto it if `f` is as high
# there as where the search stopped, and still rising up to it: no lower on the bound than
# `rise` of the range inside. Without the second condition a peak inside was moved too: the
# search can stop more than twice as far from the bound as such a peak. bvar §7.2.
function _onto_bounds!(f, γ::Vector{Float64}, lower, upper; near = 1.0e-3, rise = 1.0e-6)
    value = f(γ)
    for i in eachindex(γ)
        width = upper[i] - lower[i]
        onlower = γ[i] - lower[i] <= upper[i] - γ[i]
        bound = onlower ? lower[i] : upper[i]
        abs(γ[i] - bound) < near * width || continue
        held = γ[i]
        γ[i] = onlower ? bound + rise * width : bound - rise * width
        inside = f(γ)
        γ[i] = bound
        moved = f(γ)
        if moved >= value && moved >= inside
            value = moved
        else
            γ[i] = held
        end
    end
    return γ
end

# -1 for a hyperparameter on its lower bound, 1 on its upper one, 0 inside: on a bound means
# within `tolerance` of the range of it.
_bound_side(γ, lower, upper; tolerance = 1.0e-6) =
    [γ[i] - lower[i] < tolerance * (upper[i] - lower[i]) ? -1 :
     upper[i] - γ[i] < tolerance * (upper[i] - lower[i]) ? 1 : 0 for i in eachindex(γ)]

# Hessian of minus `f` at `γ` by central differences, with steps of 1e-3 of each hyperparameter
# that stay inside the bounds. No step is below 1e-6, or 1e-6 of the range where the range is
# shorter than 1: a floor of 1e-6 alone was a quarter of the range of ψ for data in units of
# 1e-5. In a coordinate on a bound (`side` not 0) the differences are one-sided: centred one
# step inside, they reach the bound and no further. The posterior also falls from the bound with
# a slope g, and the diagonal entry is no less than g²: its width there is the smaller of 1/g
# and 1/√h, and the proposal of the sampler follows the narrower. bvar §7.2.
function _curvature(f, γ::Vector{Float64}, lower, upper, side)
    least = 1.0e-6 .* min.(1.0, upper .- lower)
    steps = [side[i] == 0 ? min(max(1.0e-3 * abs(γ[i]), least[i]), (γ[i] - lower[i]) / 2, (upper[i] - γ[i]) / 2) :
             min(max(1.0e-3 * abs(γ[i]), least[i]), (upper[i] - lower[i]) / 4) for i in eachindex(γ)]
    H = -_central_hessian(f, γ .- side .* steps, steps, lower, upper)
    any(!=(0), side) || return H
    top = f(γ)
    for i in eachindex(γ)
        side[i] == 0 && continue
        z = copy(γ)
        z[i] = γ[i] - side[i] * steps[i]
        near = f(z)
        z[i] = γ[i] - 2 * side[i] * steps[i]
        far = f(z)
        slope = (3top - 4near + far) / (2steps[i])  # the fall inward, a one-sided difference of order 2
        slope > 0 && (H[i, i] = max(H[i, i], slope^2))
    end
    return H
end

# The warning of `fit_bvar` when hyperparameters are on a bound: which ones, ψ with the position
# of its variable.
function _on_bounds_message(m::_BVARModel, γ, side)
    seen = 0
    on = String[]
    for (i, name) in enumerate(_free(m))
        name === :psi && (seen += 1)
        side[i] == 0 && continue
        label = name === :psi ? "psi[$seen]" : string(name)
        push!(on, string(label, " = ", round(γ[i]; sigdigits = 6), side[i] < 0 ? " (lower bound)" : " (upper bound)"))
    end
    return "fit_bvar: the mode of the hyperparameters is on a bound of their range: " * join(on, ", ") *
           ". The posterior rises up to the bound, so the range, not the data, sets the mode there; " *
           "the curvature in it is one-sided (see BVARFit)."
end

# Hessian by central differences, each coordinate with a step proportional to `steps`. A point
# of the differences is kept inside [lower, upper]: centred one step inside a bound, the step
# back can round past it, (lower + h) - h being the number just below `lower`, where the
# posterior is -Inf. The curvature had then NaN in a row and a column and Inf on the diagonal,
# and the sampler failed with "matrix contains Infs or NaNs" (two of 2,000 simulated pairs of
# series with ψ on its lower bound). Away from a bound the steps are at most half the distance
# to it, and nothing changes. The differences are divided by one step at a time: the square of a
# step underflowed for data in units of 1e-78 (ψ near 1e-156), and overflowed in units of 1e80,
# where a curvature of 1e-321 in ψ came out 0.
function _central_hessian(f, x::Vector{Float64}, steps::Vector{Float64}, lower, upper)
    n = length(x)
    H = Matrix{Float64}(undef, n, n)
    fx = f(x)
    function shifted(i, a, j, b)
        z = copy(x)
        z[i] = clamp(z[i] + a, lower[i], upper[i])
        z[j] = clamp(z[j] + b, lower[j], upper[j])
        return f(z)
    end
    for i in 1:n
        H[i, i] = (shifted(i, steps[i], i, 0.0) - 2fx + shifted(i, -steps[i], i, 0.0)) / steps[i] / steps[i]
        for j in (i + 1):n
            H[i, j] = H[j, i] = (shifted(i, steps[i], j, steps[j]) - shifted(i, steps[i], j, -steps[j]) -
                                 shifted(i, -steps[i], j, steps[j]) + shifted(i, -steps[i], j, -steps[j])) /
                                (4 * steps[i]) / steps[j]
        end
    end
    return H
end

"""
    BVARFit

A Bayesian vector autoregression with the hyperparameters of its priors at their posterior
mode, as returned by [`fit_bvar`](@ref).

- `hyperparameters`: `(lambda, mu, delta, psi, alpha)` at the mode — the overall tightness of the
  Minnesota prior, the tightness of the sum-of-coefficients and of the single-unit-root priors
  (`Inf` for one that is off), the scale of the prior on the residual covariance and the decay
  of the prior variance with the lag;
- `coefficients`: posterior mean of the coefficients given those hyperparameters, one column an
  equation; its rows are the constant, then the coefficients on the first lag of every
  variable, on the second, and so on;
- `covariance`: posterior mode of the residual covariance matrix;
- `logposterior`: logarithm of the posterior density of the hyperparameters at the mode, up to
  a constant, and `logml` the logarithm of the marginal likelihood there;
- `names`: the estimated hyperparameters, in the order of `mode`, of `curvature` and of the
  chain of [`bvar_draws`](@ref);
- `curvature`: Hessian of minus `logposterior` at the mode, by finite differences (on a bound,
  see below); `Inf` where it exceeds the largest floating-point number, as it can in `psi` for
  data in units far below 1;
- `converged`, `iterations`: of the search that found the mode.

A hyperparameter whose posterior rises up to a bound of its range has its mode on the bound:
its entry of `mode` is the bound itself. The range, not the data, then sets it, and
[`fit_bvar`](@ref) says so with a warning that names it. The search does converge there, so
`converged` stays `true`. The curvature in such a hyperparameter is by one-sided differences,
taken inward from the bound, and its diagonal entry is no less than the square of the slope
with which the posterior falls from the bound. Where that square is the larger, the posterior
near the bound is about an exponential, of width one over the slope. Either way the curvature
describes the posterior less well than at an interior mode, where the posterior is nearly
normal. [`bvar_draws`](@ref) takes the shape of its proposal from it: the chain is valid, but
it can mix slowly or hardly move. [`bvar_draws`](@ref) says how to see that and what to do.
"""
struct BVARFit
    model::_BVARModel
    hyperparameters::NamedTuple{(:lambda, :mu, :delta, :psi, :alpha),
                                Tuple{Float64,Float64,Float64,Vector{Float64},Float64}}
    coefficients::Matrix{Float64}
    covariance::Matrix{Float64}
    logposterior::Float64
    logml::Float64
    names::Vector{Symbol}
    mode::Vector{Float64}
    curvature::Matrix{Float64}
    converged::Bool
    iterations::Int
end

function Base.show(io::IO, fit::BVARFit)
    m = fit.model
    h = fit.hyperparameters
    print(io, "BVARFit(", _nvariables(m), " variables, ", m.lags, " lags, ", size(m.Y, 1),
          " observations; lambda = ", round(h.lambda; sigdigits = 4))
    m.sum_of_coefficients && print(io, ", mu = ", round(h.mu; sigdigits = 4))
    m.single_unit_root && print(io, ", delta = ", round(h.delta; sigdigits = 4))
    m.estimate_alpha && print(io, ", alpha = ", round(h.alpha; sigdigits = 4))
    print(io, fit.converged ? ")" : "; not converged)")
    return nothing
end

"""
    fit_bvar(data; lags, sum_of_coefficients = true, single_unit_root = true,
             estimate_psi = true, estimate_alpha = false, hyperpriors = true,
             stationary = Int[], constant_variance = 1e7)

The Bayesian vector autoregression of Giannone, Lenza and Primiceri (2015) on `data`, a matrix
with one row a period and one column a variable, already transformed (logarithms, levels).

The prior is the Minnesota prior — each variable a random walk, with coefficients shrunk the
harder the more distant the lag — with, if asked, the sum-of-coefficients and the
single-unit-root priors. How tight each is, is not set by hand: it is a hyperparameter with a
prior of its own, and `fit_bvar` finds the mode of their posterior, which the closed form of
the marginal likelihood makes cheap. The result is a [`BVARFit`](@ref); [`bvar_draws`](@ref)
then samples the hyperparameters and the coefficients, and [`bvar_forecast`](@ref) simulates
the model forward.

- `lags`: the number of lags; the first `lags` rows of `data` are initial conditions.
- `sum_of_coefficients`, `single_unit_root`: which of the two priors are on.
- `estimate_psi`: whether the scale of the prior on the residual covariance is estimated, or
  set to the residual variances of first-order autoregressions. With data in percent rather
  than in the units the authors' prior for it assumes, `false` is the safer choice.
- `estimate_alpha`: whether the decay with the lag is estimated, or set to 2.
- `hyperpriors`: whether the hyperparameters have the authors' priors, or flat ones.
- `stationary`: positions of the variables with a prior mean of 0, not 1, on their own first
  lag.
- `constant_variance`: prior variance of the constants.

Each hyperparameter has a range. If its posterior rises up to an end of it, the mode is on that
end and `fit_bvar` warns; see [`BVARFit`](@ref).

The run behind *Risks and Uncertainty in Monetary Policy* is
`fit_bvar(data; lags = 5, single_unit_root = false, estimate_psi = false)`.
"""
function fit_bvar(data::AbstractMatrix{<:Real}; lags::Integer, sum_of_coefficients::Bool = true,
                  single_unit_root::Bool = true, estimate_psi::Bool = true, estimate_alpha::Bool = false,
                  hyperpriors::Bool = true, stationary = Int[], constant_variance::Real = 1.0e7)
    m = _bvar_model(data; lags, sum_of_coefficients, single_unit_root, estimate_psi, estimate_alpha,
                    hyperpriors, stationary, constant_variance)
    lower, upper = _bounds(m)
    # The search is over θ = log((γ - lower) / (upper - γ)), which is unconstrained: bvar §7.2.
    natural(θ) = lower .+ (upper .- lower) ./ (1 .+ exp.(-θ))
    objective(θ) = -first(_log_posterior(m, natural(θ), lower, upper))
    logit(γ) = log.((γ .- lower) ./ (upper .- γ))
    # From the usual starting values and from the highest points of a coarse grid: the posterior
    # can have more than one mode (bvar §7.2). The first search is kept unless another ends
    # higher, or as high and converged where the first did not.
    θ, lowest, converged, iterations = _bfgs(objective, logit(_start(m)))
    for start in _scan_starts(m, lower, upper)
        candidate = _bfgs(objective, logit(start))
        if candidate[2] < lowest - 1.0e-6 || (candidate[2] <= lowest + 1.0e-6 && candidate[3] && !converged)
            θ, lowest, converged, iterations = candidate
        end
    end
    logposterior(γ) = first(_log_posterior(m, γ, lower, upper))
    γ = _onto_bounds!(logposterior, natural(θ), lower, upper)
    value, posterior = _log_posterior(m, γ, lower, upper)
    side = _bound_side(γ, lower, upper)
    curvature = _curvature(logposterior, γ, lower, upper, side)
    any(!=(0), side) && @warn _on_bounds_message(m, γ, side)
    n = _nvariables(m)
    return BVARFit(m, _hyperparameters(m, γ), posterior.coefficients,
                   Matrix(posterior.scale) ./ (posterior.dof + n + 1), value, posterior.logml, _free(m), γ,
                   curvature, converged, iterations)
end

# ---------------------------------------------------------------------------------------------
# The sampler: bvar §7.3
# ---------------------------------------------------------------------------------------------

# Covariance of the random-walk proposal: the inverse of the curvature at the mode, made
# positive definite through its eigenvalues, with no standard deviation above a quarter of the
# range of its hyperparameter (bvar §7.3). The eigenvalues are those of the curvature divided by
# the square roots of its diagonal, so that neither their rounding nor their floor depends on the
# units of the hyperparameters. Taken as they come, a curvature of 1e25 in ψ, for data in units
# of 1e-5, left those of λ, δ and μ, 1 to 1e3, below the rounding error of the decomposition.
#
# Returned as the covariance in those units, `scaled`, and the units: the covariance itself is
# scaled ./ (unit .* unit'), and a step of the chain is L z ./ unit, L the Cholesky factor of
# `scaled`. Formed in the units of the hyperparameters, the covariance overflowed for data in
# units of 1e80, where ψ is near 1e160 and its variance near 1e320, and so did the squares of
# the units and of the widest steps; the sampler then failed with "matrix contains Infs or NaNs".
# A curvature beyond the largest number, Inf in `fit.curvature`, is taken as that number. On
# random walks in units of 1e-45 it comes from the slope of the prior of ψ at its bound, and the
# posterior is then narrower than the spacing of the numbers at ψ, which stays on its bound in
# the chain; in units of 1e-78, without the hyperpriors, from the second difference itself, and
# the proposal is then wider in ψ than the posterior.
function _proposal(fit::BVARFit)
    lower, upper = _bounds(fit.model)
    widest = (upper .- lower) ./ 4
    H = clamp.(fit.curvature, -floatmax(Float64), floatmax(Float64))
    unit = max.(sqrt.(abs.(diag(H))), inv.(widest))
    decomposition = eigen(Symmetric((H ./ unit) ./ unit'))
    values = abs.(decomposition.values)
    floor = maximum(values) * 1.0e-10
    scaled = decomposition.vectors * Diagonal(1 ./ max.(values, floor)) * decomposition.vectors'
    for i in axes(scaled, 1)
        limit = widest[i] * unit[i]                     # the widest step in units of unit[i]
        if sqrt(scaled[i, i]) > limit
            shrink = limit / sqrt(scaled[i, i])
            scaled[i, :] .*= shrink
            scaled[:, i] .*= shrink
        end
    end
    return Symmetric(scaled), unit
end

# The covariance of the proposal in the units of the hyperparameters, where it is a number.
function _proposal_covariance(fit::BVARFit)
    scaled, unit = _proposal(fit)
    return Symmetric((Matrix(scaled) ./ unit) ./ unit')
end

# One draw of (B, Σ) from bvar (5.2), into `B` and `Σ`.
function _draw_coefficients!(B, Σ, rng::AbstractRNG, posterior, wishart)
    Σ .= rand(rng, wishart)
    L = cholesky(Symmetric(Σ)).L
    Z = randn(rng, size(B))
    B .= posterior.coefficients .+ (posterior.R \ Z) * L'
    return nothing
end

function _check_sampling(draws::Integer, burnin::Integer, scale::Real)
    draws >= 1 || throw(ArgumentError("the number of draws must be positive; got $draws"))
    burnin >= 0 || throw(ArgumentError("`burnin` cannot be negative; got $burnin"))
    (isfinite(scale) && scale > 0) || throw(ArgumentError("`scale` must be positive and finite; got $scale"))
    return nothing
end

# `γ` with each coordinate outside [lower, upper] reflected at the bounds it crosses, as often as
# it takes to land inside; coordinates inside are left as they are. The reflection is computed
# from a rounded width, and lower + width can round past `upper`: the result is clamped.
function _reflect_into!(γ::Vector{Float64}, lower, upper)
    for i in eachindex(γ)
        lower[i] <= γ[i] <= upper[i] && continue
        width = upper[i] - lower[i]
        r = mod(γ[i] - lower[i], 2width)
        γ[i] = clamp(lower[i] + (r <= width ? r : 2width - r), lower[i], upper[i])
    end
    return γ
end

# Runs the sampler and calls `visit(m, B, Σ, γ)` on each of the `draws` retained iterations.
# Returns the acceptance rate over them.
function _sample(visit, rng::AbstractRNG, fit::BVARFit, draws::Integer, burnin::Integer, scale::Real)
    _check_sampling(draws, burnin, scale)
    m = fit.model
    lower, upper = _bounds(m)
    # The step of a random-walk Metropolis algorithm that is efficient on a normal target:
    # 2.38 / √q standard deviations of the target, for q parameters (bvar §7.3).
    efficient = 2.38 / sqrt(length(fit.mode))
    scaled, unit = _proposal(fit)
    factor = cholesky(Symmetric((scale * efficient)^2 .* Matrix(scaled))).L
    draw() = (factor * randn(rng, length(fit.mode))) ./ unit
    wishart(posterior) = Distributions.InverseWishart(posterior.dof, Matrix(posterior.scale))
    # The start: a draw of the proposal around the mode, reflected at the bounds it crosses
    # (bvar §7.3). Drawn again until it fell inside, as the reference code does, it needed about
    # 2^k draws for k hyperparameters on a bound, each of which a draw moves inward with
    # probability one half: with sixteen, a thousand draws found no start, at any `scale`. The
    # mode itself, inside by construction, is the start if the posterior is not finite there.
    γ = _reflect_into!(fit.mode + draw(), lower, upper)
    value, posterior = _log_posterior(m, γ, lower, upper)
    if !isfinite(value)
        γ = copy(fit.mode)
        value, posterior = _log_posterior(m, γ, lower, upper)
    end
    distribution = wishart(posterior)
    n, k = _nvariables(m), size(m.X, 2)
    B, Σ = Matrix{Float64}(undef, k, n), Matrix{Float64}(undef, n, n)
    accepted = 0
    for iteration in 1:(burnin + draws)
        candidate = γ + draw()
        new_value, new_posterior = _log_posterior(m, candidate, lower, upper)
        if log(rand(rng)) < new_value - value
            γ, value, posterior = candidate, new_value, new_posterior
            distribution = wishart(posterior)
            iteration > burnin && (accepted += 1)
        end
        if iteration > burnin
            _draw_coefficients!(B, Σ, rng, posterior, distribution)
            visit(iteration - burnin, B, Σ, γ)
        end
    end
    return accepted / draws
end

"""
    BVARDraws

Draws from the posterior of a Bayesian vector autoregression, as returned by
[`bvar_draws`](@ref): `coefficients` (coefficients × equations × draws, the rows as in
[`BVARFit`](@ref)), `covariances` (variables × variables × draws), `hyperparameters` (draws ×
estimated hyperparameters, in the order of `fit.names`), and `acceptance`, the share of
proposals of the sampler that were accepted.
"""
struct BVARDraws
    fit::BVARFit
    coefficients::Array{Float64,3}
    covariances::Array{Float64,3}
    hyperparameters::Matrix{Float64}
    acceptance::Float64
end

function Base.show(io::IO, d::BVARDraws)
    print(io, "BVARDraws(", size(d.hyperparameters, 1), " draws, acceptance ",
          round(d.acceptance; digits = 2), ")")
    return nothing
end

"""
    bvar_draws(fit, draws; burnin = draws ÷ 4, scale = 1, rng = Random.default_rng())

`draws` draws from the posterior of the vector autoregression `fit`: the hyperparameters by a
random-walk Metropolis algorithm around their mode, and for each of them the coefficients and
the residual covariance matrix from their closed-form posterior. The first `burnin` iterations
are discarded.

The proposal has the shape of the posterior at the mode, from `fit.curvature`, and a step of
`2.38 / √q` of its standard deviations, `q` being the number of estimated hyperparameters;
`scale` multiplies that step. No standard deviation is taken larger than a quarter of the range
of its hyperparameter, a little less than that of a posterior flat on the whole range (0.29 of
it). This binds where the posterior is nearly flat, as it can be next to a bound of the range
([`BVARFit`](@ref)), and for `alpha` at most interior modes when it is estimated: its prior is
flat and its posterior wide.

Lower `scale` if the acceptance rate, `acceptance` in the result, is far below a quarter, and
raise it if it is far above a half. With a hyperparameter on a bound ([`fit_bvar`](@ref) warns
of it), proposals beyond the bound are rejected, and a rate between a tenth and a quarter is to
be expected: a lower `scale` raises it, but does not make every hyperparameter mix better. With
several on their bounds a proposal must stay inside all of them, and the rate falls with each:
with sixteen `psi` on their bounds the chain accepted about 1% of its proposals at `scale = 1`,
and could stay at its start for thousands of draws; at `scale = 0.3` it accepted a quarter, and
mixed badly all the same.

A chain that hardly moves shows in `hyperparameters`: the same values for hundreds of draws,
or steps far smaller than the spread of the chain. If it accepts almost nothing, lower `scale`,
by ten at a time, until it accepts about a quarter; if it accepts almost everything, raise it.
If [`fit_bvar`](@ref) warned of `psi` or `alpha` on a bound, fixing it (`estimate_psi = false`,
`estimate_alpha = false`) takes the bound out of the chain. `psi` reaches its bound when the
data are in units far from those its prior assumes, and data in other units are the other
remedy.

The result, a [`BVARDraws`](@ref), holds every coefficient of every draw: for a large model
that is much memory (a gigabyte for 34 variables, 5 lags and 20,000 draws). To simulate
forecasts without keeping them, call [`bvar_forecast`](@ref) on `fit`.
"""
function bvar_draws(fit::BVARFit, draws::Integer; burnin::Integer = draws ÷ 4, scale::Real = 1,
                    rng::AbstractRNG = default_rng())
    _check_sampling(draws, burnin, scale)            # before the arrays for the draws are made
    m = fit.model
    n, k = _nvariables(m), size(m.X, 2)
    coefficients = Array{Float64,3}(undef, k, n, draws)
    covariances = Array{Float64,3}(undef, n, n, draws)
    chain = Matrix{Float64}(undef, draws, length(fit.mode))
    acceptance = _sample(rng, fit, draws, burnin, scale) do i, B, Σ, γ
        coefficients[:, :, i] .= B
        covariances[:, :, i] .= Σ
        chain[i, :] .= γ
    end
    return BVARDraws(fit, coefficients, covariances, chain, acceptance)
end

# ---------------------------------------------------------------------------------------------
# Predictive simulation: bvar §8
# ---------------------------------------------------------------------------------------------

# The regressors of the first period after the sample: (1, y_T', …, y_{T-p+1}').
function _last_regressors(m::_BVARModel)
    n, p = _nvariables(m), m.lags
    history = vcat(m.initial, m.Y)
    total = size(history, 1)
    state = ones(1 + n * p)
    for s in 1:p, j in 1:n
        state[1 + (s - 1) * n + j] = history[total + 1 - s, j]
    end
    return state
end

# One path of `horizon` periods after the sample, into `path` (horizon × variables). `start`
# holds the regressors of the first period; `state` is working space of the same length.
function _simulate!(path::AbstractMatrix, state::Vector{Float64}, start::Vector{Float64}, rng::AbstractRNG,
                    B::AbstractMatrix, Σ::AbstractMatrix; shocks::Bool = true)
    n = size(B, 2)
    p = (length(start) - 1) ÷ n
    state .= start
    L = shocks ? cholesky(Symmetric(Σ)).L : nothing
    for h in axes(path, 1)
        y = B' * state
        shocks && (y .+= L * randn(rng, n))
        path[h, :] .= y
        for s in p:-1:2, j in 1:n
            state[1 + (s - 1) * n + j] = state[1 + (s - 2) * n + j]
        end
        state[2:(n + 1)] .= y
    end
    return path
end

# ---------------------------------------------------------------------------------------------
# Conditional forecasts: bvar §10
# ---------------------------------------------------------------------------------------------

# A restriction on one linear combination of the path: `future` holds its weights on the periods
# after the sample (horizon × variables), `known` the part that lies in the sample.
struct _Restriction
    future::Matrix{Float64}
    known::Float64
end

function _restriction(m::_BVARModel, horizon::Integer, weights::AbstractMatrix{<:Real})
    n = _nvariables(m)
    size(weights, 2) == n ||
        throw(DimensionMismatch("the weights of the condition have $(size(weights, 2)) columns for $n variables"))
    past = size(weights, 1) - horizon
    past >= 0 || throw(DimensionMismatch("the weights of the condition need at least $horizon rows, one a period " *
                                         "of the forecast; rows before those are the last observations"))
    all(isfinite, weights) || throw(ArgumentError("the weights of the condition must be finite"))
    history = vcat(m.initial, m.Y)
    total = size(history, 1)
    past <= total || throw(DimensionMismatch("the weights of the condition reach $past periods back and the " *
                                             "data have $total"))
    future = Matrix{Float64}(weights[(past + 1):end, :])
    any(!iszero, future) || throw(ArgumentError("the condition has no weight on the periods of the forecast"))
    known = 0.0
    for j in 1:n, i in 1:past
        known += weights[i, j] * history[total - past + i, j]
    end
    return _Restriction(future, known)
end

# For coefficients B and residual covariance Σ: the variance of the combination with weights W
# over the future shocks, and into `gain` (horizon × variables) the covariance of the path with
# it divided by that variance, (10.2). `adjoint` is working space of the same size.
function _gain!(gain::AbstractMatrix, adjoint::Matrix{Float64}, B::AbstractMatrix, Σ::AbstractMatrix,
                W::Matrix{Float64})
    horizon, n = size(W)
    p = (size(B, 1) - 1) ÷ n
    block(s) = view(B, (2 + (s - 1) * n):(1 + s * n), :)            # A_s', as it multiplies a column
    # What a shock of period h does to the combination: its weight there, and what it does
    # through the later periods.
    for h in horizon:-1:1
        row = W[h, :]
        for s in 1:min(p, horizon - h)
            row .+= block(s) * view(adjoint, h + s, :)
        end
        adjoint[h, :] .= row
    end
    variance = 0.0
    for h in 1:horizon
        impact = Σ * view(adjoint, h, :)
        variance += dot(view(adjoint, h, :), impact)
        for s in 1:min(p, h - 1)
            impact .+= block(s)' * view(gain, h - s, :)
        end
        gain[h, :] .= impact
    end
    gain ./= variance
    return variance
end

# What a condition can aim at; refused before any draw is taken.
_check_target(target::Real, ::Integer) =
    isfinite(target) || throw(ArgumentError("the target of the condition must be finite"))
function _check_target(target::AbstractVector{<:Real}, count::Integer)
    length(target) == count ||
        throw(DimensionMismatch("the condition gives $(length(target)) values for $count draws"))
    all(isfinite, target) || throw(ArgumentError("the targets of the condition must be finite"))
    return true
end
_check_target(::ContinuousUnivariateDistribution, ::Integer) = true
_check_target(target, ::Integer) =
    throw(ArgumentError("the target of a condition is a number, a vector with one number a draw, or a " *
                        "continuous univariate distribution; got a $(typeof(target))"))

# The value each draw is given, from what the combination is on its unconditional path.
_targets(target::Real, combination::Vector{Float64}) = fill(Float64(target), length(combination))
_targets(target::AbstractVector{<:Real}, ::Vector{Float64}) = collect(Float64, target)
# A distribution: each draw goes to the quantile at its rank among the draws, (10.3).
function _targets(target::ContinuousUnivariateDistribution, combination::Vector{Float64})
    count = length(combination)
    rank = invperm(sortperm(combination))
    return [Distributions.quantile(target, (rank[i] - 0.5) / count) for i in 1:count]
end

# Simulates through `each_draw`, which calls its argument with (i, B, Σ) for every draw, and
# imposes the condition, if there is one.
function _forecast(each_draw, m::_BVARModel, horizon::Integer, count::Integer, rng::AbstractRNG, condition)
    horizon >= 1 || throw(ArgumentError("`horizon` must be at least 1"))
    n = _nvariables(m)
    paths = Array{Float64,3}(undef, horizon, n, count)
    start = _last_regressors(m)
    state = similar(start)
    if condition === nothing
        extra = each_draw() do i, B, Σ
            _simulate!(view(paths, :, :, i), state, start, rng, B, Σ)
        end
        return paths, extra
    end
    condition isa Pair || throw(ArgumentError("`condition` is a pair, weights => target"))
    weights, target = condition
    weights isa AbstractMatrix{<:Real} ||
        throw(ArgumentError("the weights of the condition are a matrix, periods × variables"))
    restriction = _restriction(m, horizon, weights)
    _check_target(target, count)
    gains = Array{Float64,3}(undef, horizon, n, count)
    adjoint = Matrix{Float64}(undef, horizon, n)
    combination = Vector{Float64}(undef, count)
    extra = each_draw() do i, B, Σ
        path = _simulate!(view(paths, :, :, i), state, start, rng, B, Σ)
        combination[i] = restriction.known + dot(restriction.future, path)
        variance = _gain!(view(gains, :, :, i), adjoint, B, Σ, restriction.future)
        variance > 0 || throw(ArgumentError("the condition does not depend on the future of the model"))
    end
    values = _targets(target, combination)
    for i in 1:count
        view(paths, :, :, i) .+= view(gains, :, :, i) .* (values[i] - combination[i])
    end
    return paths, extra
end

"""
    bvar_forecast(draws::BVARDraws, horizon; condition = nothing, rng = Random.default_rng())
    bvar_forecast(fit::BVARFit, horizon; draws = 20_000, burnin = draws ÷ 4, scale = 1,
                  condition = nothing, rng = ...)

Draws from the joint predictive distribution of a Bayesian vector autoregression over the
`horizon` periods after the sample: an array periods × variables × draws. Each draw iterates
the model forward from the last observations with its own coefficients, residual covariance
and shocks, so that the paths carry the uncertainty about all three and about the
hyperparameters.

The second form runs the sampler of [`bvar_draws`](@ref) and simulates as it goes, without
keeping the coefficients; `acceptance` of the sampler is the second element of what it returns,
`(paths, acceptance)`.

# Conditional forecasts

`condition = weights => target` restricts one linear combination of the path. `weights` is a
matrix with one column a variable and at least `horizon` rows: the last `horizon` rows are the
periods of the forecast, and any rows before them the last observations of the sample, so that a
combination can reach back (growth over a year that has already begun). `target` is

- a number: every draw has the combination equal to it, and is a draw from the predictive
  distribution given that;
- a vector with one number a draw;
- a continuous univariate distribution: the combination is made to follow it. Each draw is given
  the quantile of the distribution at the rank its unconditional value has among the draws, so
  the order of the draws, and with it what the model says about the other variables, is kept.

The coefficients are those of the posterior given the sample alone: the condition moves the
shocks, not what was learnt from the data.

```julia
# growth of variable 1 over the next four periods equal to 2
weights = zeros(5, 3); weights[1, 1] = -1; weights[5, 1] = 1     # y(T+4) - y(T)
paths = bvar_forecast(draws, 4; condition = weights => 2.0)
```
"""
function bvar_forecast(d::BVARDraws, horizon::Integer; condition = nothing, rng::AbstractRNG = default_rng())
    count = size(d.hyperparameters, 1)
    paths, _ = _forecast(d.fit.model, horizon, count, rng, condition) do visit
        for i in 1:count
            visit(i, view(d.coefficients, :, :, i), d.covariances[:, :, i])
        end
    end
    return paths
end

function bvar_forecast(fit::BVARFit, horizon::Integer; draws::Integer = 20_000, burnin::Integer = draws ÷ 4,
                       scale::Real = 1, condition = nothing, rng::AbstractRNG = default_rng())
    _check_sampling(draws, burnin, scale)
    return _forecast(fit.model, horizon, draws, rng, condition) do visit
        _sample(rng, fit, draws, burnin, scale) do i, B, Σ, γ
            visit(i, B, Σ)
        end
    end
end
