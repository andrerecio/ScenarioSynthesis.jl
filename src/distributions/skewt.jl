# Azzalini–Capitanio skew-t distribution. Specification: docs/method/methodology.md §5.1.

"""
    SkewT(ξ, ω, α, ν)
    SkewT(ξ, ω, α)          # ν = Inf, the skew-normal

Skew-t distribution of Azzalini and Capitanio (2003) with location `ξ`, scale `ω > 0`, shape
(skewness) `α` and degrees of freedom `ν > 0`. Its density is

    f(y) = (2/ω) t_ν(z) T_{ν+1}(α z √((ν+1)/(ν+z²))),    z = (y − ξ)/ω,

with `t_ν` and `T_ν` the Student-t density and distribution function. `α = 0` gives the Student-t
and `ν = Inf` the skew-normal `(2/ω) ϕ(z) Φ(αz)`. The paper's tables report the parameters in this
order as (lc, sc, sk, df).

`SkewT` is a `ContinuousUnivariateDistribution`: `pdf`, `logpdf`, `cdf`, `ccdf`, `logcdf`,
`logccdf`, `quantile`, `cquantile`, `rand`, `mean`, `var`, `skewness` and `kurtosis` (excess) are
available, as are `params`, `location`, `scale`, `shape` and `dof`. Moments that do not exist for
the given `ν` are returned as `NaN` (or `Inf` for a divergent variance or kurtosis), as for `TDist`.

Location and scale changes return a `SkewT`: `d + c`, `c * d` (a negative `c` flips the sign of
`α`), `-d`, `d / c`.

The parameters may be of any floating-point type; integers become `Float64`. Each function of
the outcome (`pdf`, `cdf`, `quantile`, …) gives a number of the type of the parameters widened
to that of its argument, as for `Normal`, when that wider type is `Float32` or `Float64`.
Otherwise (`BigFloat` parameters, or a `BigFloat` or `Rational{BigInt}` point) it gives one of
the type of the parameters: `Float64` parameters give at a `BigFloat` point a `Float64`,
computed from `(x − ξ)/ω` rounded to `Float64`, and at a `BigFloat` probability the quantile of
the rounded probability.

A `SkewT{Float32}` gives at a `Float64` point exactly what the same parameters give as
`Float64`. A tilt of it, and a synthesis by quadrature that uses it, are therefore those of the
`Float64` parameters; its draws are `Float32`. At a `Float32` point it gives a `Float32`.
There `z = (x − ξ)/ω` is computed in `Float32`, and the distribution function and the
quantiles are then computed in `Float64` and rounded once, so `logcdf` and `logccdf` stay
finite where the probability is below the smallest `Float32`. With `ξ = 0` and `ω = 1`, where
`z` is the point itself, the distribution function and the quantiles are the `Float64` values
rounded. Otherwise the rounding of `z` costs digits in the tails, as for `Normal{Float32}`.
Measured against the `Float64` values of the same parameters, for
`|α| ≤ 30` and `ν` in {1, 1.5, 3.4, 10, 50, ∞}, with `ξ = 0.4` and `ω = 1.3`: probabilities
within `3.3e-6` in relative terms where above `1e-10` and `1.3e-5` down to `1e-38`, quantiles
within `1.4e-7 ω (1 + |z|)`. The density is computed in `Float32`, to `5e-5` in relative terms
for `|α| ≤ 10` and `4e-4` for `|α|` of 20 and 30; `logpdf` loses digits where the density is
below about `1e-38`, and below about `1e-45` it can be `-Inf` though its logarithm is
representable. A quantile beyond `floatmax(Float32)`, about `3.4e38`, is `∓Inf`.

`BigFloat` parameters work in part: `pdf`, `logpdf`, `cdf`, `ccdf`, `logcdf`, `logccdf`, the
moments and `rand` work, and with `ν = Inf` every function of the distribution (`quantile`, …).
For a finite `ν`, `quantile` and `cquantile` need the Student-t quantile function of StatsFuns,
which exists only for `Float32` and `Float64` from StatsFuns 2 on, and throw a `MethodError`
there (StatsFuns 1 computes it in `Float64` through Rmath, and the quantile is then found in
`BigFloat`). The distribution function is
computed to a relative tolerance of `1e-13` in `BigFloat` as in `Float64`: `BigFloat` brings no
extra accuracy. `tilt` throws a `MethodError` for a `BigFloat` skew-t, and so does `synthesize`
with one as the baseline when a scenario is a tilt or the backstop is on (the backstop is a
tilt). A skew-normal in `BigFloat` can be shifted (`location_shift`), and be the baseline of a
synthesis with shifted scenarios and no backstop, the reference, or a scenario.

# Examples
```julia
d = SkewT(2.7, 2.2, -0.5, 3.4)   # NY Fed reference, December 2007, as published
cdf(d, 0.0)                      # probability of negative growth
quantile.(d, [0.10, 0.50, 0.90])
```
"""
struct SkewT{T<:Real} <: ContinuousUnivariateDistribution
    ξ::T
    ω::T
    α::T
    ν::T
    function SkewT{T}(ξ, ω, α, ν; check_args::Bool = true) where {T<:Real}
        if check_args
            isfinite(ξ) || throw(DomainError(ξ, "the location ξ must be finite"))
            (ω > 0 && isfinite(ω)) ||
                throw(DomainError(ω, "the scale ω must be positive and finite"))
            isfinite(α) || throw(DomainError(α, "the shape α must be finite"))
            ν > 0 || throw(DomainError(ν, "the degrees of freedom ν must be positive"))
        end
        return new{T}(ξ, ω, α, ν)
    end
end

function SkewT(ξ::Real, ω::Real, α::Real, ν::Real; check_args::Bool = true)
    T = float(promote_type(typeof(ξ), typeof(ω), typeof(α), typeof(ν)))
    return SkewT{T}(T(ξ), T(ω), T(α), T(ν); check_args)
end
# ν = Inf in the type of the other parameters: a Float64 Inf would promote Float32 ones.
function SkewT(ξ::Real, ω::Real, α::Real; check_args::Bool = true)
    T = float(promote_type(typeof(ξ), typeof(ω), typeof(α)))
    return SkewT(ξ, ω, α, T(Inf); check_args)
end

# ---------------------------------------------------------------------------------------------
# Parameters and support
# ---------------------------------------------------------------------------------------------

params(d::SkewT) = (d.ξ, d.ω, d.α, d.ν)
partype(::SkewT{T}) where {T} = T

# How it is constructed, `SkewT(ξ, ω, α, ν)`, as Distributions prints its own from 0.25.133;
# before, `SkewT{Float64}(ξ=…, ω=…, α=…, ν=…)`. The displays of a fit, a synthesis and a copula
# embed it, and the README shows them.
function Base.show(io::IO, d::SkewT)
    print(io, "SkewT(")
    for (i, p) in enumerate(params(d))
        i > 1 && print(io, ", ")
        show(io, p)
    end
    return print(io, ")")
end

location(d::SkewT) = d.ξ
scale(d::SkewT) = d.ω
shape(d::SkewT) = d.α
dof(d::SkewT) = d.ν

Base.minimum(::SkewT{T}) where {T} = T(-Inf)
Base.maximum(::SkewT{T}) where {T} = T(Inf)
insupport(::SkewT, x::Real) = !isnan(x)

# Location and scale changes stay in the family.
Base.:+(d::SkewT, c::Real) = SkewT(d.ξ + c, d.ω, d.α, d.ν)
Base.:+(c::Real, d::SkewT) = d + c
Base.:-(d::SkewT, c::Real) = d + (-c)
function Base.:*(c::Real, d::SkewT)
    iszero(c) && throw(ArgumentError("a SkewT cannot be scaled by zero"))
    return c > 0 ? SkewT(c * d.ξ, c * d.ω, d.α, d.ν) : SkewT(c * d.ξ, -c * d.ω, -d.α, d.ν)
end
Base.:*(d::SkewT, c::Real) = c * d
Base.:/(d::SkewT, c::Real) = inv(c) * d
Base.:-(d::SkewT) = -1 * d

# ---------------------------------------------------------------------------------------------
# Standardised distribution (ξ = 0, ω = 1)
# ---------------------------------------------------------------------------------------------

_zscore(d::SkewT, x::Real) = (x - d.ξ) / d.ω

# A function of the outcome is computed in the type of the parameters widened to that of its
# argument, as `Normal` does, but only to `Float32` or `Float64`: a `SkewT{Float32}` at a
# `Float64` point gives a `Float64`, the value of the distribution with these parameters to the
# accuracy of `Float64`. Any other widening (`Float64` parameters at a `BigFloat` or
# `Rational{BigInt}` point) would reach the Student-t functions of StatsFuns, which have methods
# for those two types only, and buy no accuracy: there the parameter type is kept, and the
# standardised point (or the probability) is rounded to it, as before the widening. For
# `Float64` parameters and a `Float64` or integer argument every conversion below is the
# identity.
function _evaltype(::SkewT{T}, x::Real) where {T}
    S = float(promote_type(T, typeof(x)))
    return S <: Union{Float32,Float64} ? S : T
end

# The standardised outcome and the shape parameters, in that type.
function _standardised(d::SkewT, x::Real)
    S = _evaltype(d, x)
    return S(_zscore(d, x)), S(d.α), S(d.ν)
end

# log(1 - exp(x)) for x ≤ 0, accurate at both ends.
_log1mexp(x) = x > -0.6931471805599453 ? log(-expm1(x)) : log1p(-exp(x))

# Argument of the Student-t c.d.f. in the density: α z √((ν+1)/(ν+z²)), written so that it does
# not break down when z² overflows (the limit is ±α√(ν+1)), nor when ν / z² does. Inside √ν it
# is α z √((1 + 1/ν)/(1 + z²/ν)): written as beyond, ν / z² overflowed for |z| < √(ν / floatmax),
# the argument was 0, and with ν = 1e308 the density at z = 0.5 was about half what it is (α = 5).
function _tilt_argument(z, α, ν)
    iszero(z) && return zero(z)
    abs(z) <= sqrt(ν) && return α * z * sqrt((1 + inv(ν)) / (1 + z^2 / ν))
    return α * sign(z) * sqrt((ν + 1) / (1 + ν / z^2))
end

# The Student-t c.d.f. of StatsFuns has relative error of about eps·s²/ν at argument s. Here
# |s| ≤ |α|√(ν+1), so the density is accurate to about eps·α² in relative terms: 1e-13 or better
# for |α| ≤ 30. Where its logarithm is below about -700 it underflows to -Inf (ν = 10⁴, α = 50 at
# z = -1), and the lower tail of the Student-t with α = 0 is taken instead, which does not.
function _std_logpdf(z::T, α::T, ν::T) where {T<:Real}
    isnan(z) && return T(NaN)
    isinf(z) && return T(-Inf)
    _normal_limit(z, α, ν) && return T(logtwo) + normlogpdf(z) + normlogcdf(α * z)
    return T(logtwo) + _tdist_logpdf(ν, z) + _tdist_logcdf(ν + 1, _tilt_argument(z, α, ν))
end

# Whether the skew-t at z is the skew-normal to the last digit: 1/ν, z²/ν and (αz)²/ν are all
# below the rounding error, and with them the relative differences of the logarithms of the
# densities and of the distribution functions. For ν near the largest number the Student-t
# functions of StatsFuns lose digits, 1e-9 of the log density at ν = 1.8e308, and the terms of
# the lower tail below overflowed (`_loglower_tail`).
_normal_limit(z::T, α::T, ν::T) where {T<:Real} = isinf(ν) || ν * eps(T) > max(one(T), z^2, (α * z)^2)

# The Student-t log c.d.f.: that of StatsFuns, which has methods for Float32 and Float64 only and
# is near its underflow below about -600; there, and for other types, `_student_logcdf`.
function _tdist_logcdf(n::T, s::T) where {T<:Real}
    if T <: Union{Float32,Float64}
        l = tdistlogcdf(n, s)
        l > _LOGT_FLOOR && return l
    end
    return _STUDENT_LOGCDF[](n, s)::T
end

const _LOGT_FLOOR = -600

# log T_n(s), as the skew-t with α = 0 computes its distribution function (`_loglower`), but near
# 0 from the Student-t density itself rather than from the skew-t's, which would call back here.
# In Float32 in Float64, as the skew-t's own (`_std_logcdf`).
function _student_logcdf(n::T, s::T) where {T<:Real}
    T === Float32 && return Float32(_student_logcdf(Float64(n), Float64(s)))
    z = -abs(s)
    rtol = max(T(1.0e-13), 100 * eps(T))
    if iszero(z)
        l = log(one(T) / 2)
    elseif -z <= _NEAR_LOCATION
        I, _ = quadgk(t -> exp(_tdist_logpdf(n, t)), z, zero(T); rtol)
        l = log(one(T) / 2 - I)
    else
        l = _loglower_tail(z, zero(T), n, rtol)
    end
    return s > 0 ? _log1mexp(l) : l
end

# `_student_logcdf` integrates (QuadGK), and inference stops where a quadrature is reachable from
# inside another: with it reachable from the density, every QuadGK integral of a skew-t density
# (a tilt, a moment, the distribution function near the location) had its return type inferred
# as `Any`. The density calls it through this, which inference does not follow; it is rarely
# reached.
const _STUDENT_LOGCDF = Ref{Any}(_student_logcdf)

# The Student-t log density. That of StatsFuns subtracts log Γ((ν+1)/2) from log Γ(ν/2) and loses
# a digit for every factor of ten in ν beyond about 10⁵: the density integrated to 1.18 at
# ν = 10¹⁴, and at 10¹⁵ its value at 0 was e². The ratio is a beta function, whose logarithm
# SpecialFunctions computes without the difference. log(1 + z²/ν) as in `_loglower`, also where
# z²/ν overflows.
function _tdist_logpdf(ν::T, z::T) where {T<:Real}
    logfactor = isfinite(z^2 / ν) ? log1p(z^2 / ν) : 2 * log(abs(z)) - log(ν)
    return -logbeta(ν / 2, one(T) / 2) - log(ν) / 2 - (ν + 1) / 2 * logfactor
end

# P(Z ≤ 0) = 1/2 − atan(α)/π, without cancellation for large positive α. In the type of α: a
# literal 1 / 2 would make it a Float64 for a Float32 α.
_mass_below_location(α) = α > 0 ? atan(inv(α)) / π : one(α) / 2 - atan(α) / π

"""
    _loglower(z, α, ν)

`log P(Z ≤ z)` for the standardised skew-t and `z ≤ 0`, from the one-dimensional representation
(methodology eq. 5.4) with `u = cot φ`:

    P(Z ≤ z) = (1 + z²/ν)^(-ν/2) · (1/π) ∫_α^∞ (1 + c u²)^(-ν/2) / (1 + u²) du,    c = z²/(ν + z²),

which for `ν = Inf` reads `exp(-z²/2) · (1/π) ∫_α^∞ exp(-(z²/2) u²) / (1 + u²) du`. The integrand
is largest at `u* = max(α, 0)`. It is divided by its value there, which is kept in logs with the
leading factor, and integrated in `s = (u − u*)/σ`, `σ` the scale on which it falls off at `u*`:
both tails keep full relative accuracy, up to the rounding of the logarithm itself. Integrated
in `φ` as it stands, the integrand underflowed in the lower tail of a skewed distribution
(`log P(Z ≤ -8)` for `α = 5`, `-842`, was `-Inf`), and a peak narrower than the first nodes was
missed (`-1.1e6` at `z = -1500` for `α = -2`, also `-Inf`).

Within `1e-5 / (1 + |α|)` of the location, `P(Z ≤ 0)` less the integral of the density from `z` to
0 (`_loglower_near`).
"""
function _loglower(z::T, α::T, ν::T) where {T<:Real}
    isnan(z) && return T(NaN)
    z == -Inf && return T(-Inf)
    F0 = _mass_below_location(α)
    iszero(z) && return log(F0)
    rtol = max(T(1.0e-13), 100 * eps(T))
    -z * (1 + abs(α)) <= _NEAR_LOCATION && return _loglower_near(z, α, ν, F0, rtol)
    return _loglower_tail(z, α, ν, rtol)
end

# The integral above, for z < 0 away from the location.
function _loglower_tail(z::T, α::T, ν::T, rtol::T) where {T<:Real}
    us = max(α, zero(T))
    b = 1 / (1 + us^2)
    # In the normal limit the terms of the normal (`_normal_limit`). Taken as they are,
    # c = 1 / (1 + ν/z²) was 0 where ν / z² overflows, and the integral lost its normal factor:
    # with ν = 1e308, P(Z ≤ -0.5) came out 0.055 for 2.7e-4 (α = 5).
    if _normal_limit(z, α, ν)
        k = z^2 / 2
        isfinite(k) || return T(-Inf)
        σ = min(inv(sqrt(2k + 2b)), us > 0 ? inv(2us * (k + b)) : T(Inf))
        J = _lower_integral(_NormalTail(k, us, σ, b), α, σ, rtol)
        return -k * (1 + us^2) - log1p(us^2) + log(σ * J / T(π))
    end
    h = ν / 2
    c = 1 / (1 + ν / z^2)
    a = c / (1 + c * us^2)
    σ = min(inv(sqrt(2h * a + 2b)), us > 0 ? inv(2us * (h * a + b)) : T(Inf))
    J = _lower_integral(_StudentTail(h, us, σ, a, b), α, σ, rtol)
    # log(1 + z²/ν), also when z²/ν overflows (for ν < 1 before z² does).
    logfactor = isfinite(z^2 / ν) ? log1p(z^2 / ν) : 2 * log(abs(z)) - log(ν)
    return -h * (logfactor + log1p(c * us^2)) - log1p(us^2) + log(σ * J / T(π))
end

# Within this of the location, in units of 1/(1 + |α|), the integral above misses the change of
# its integrand near u = 1/√c and gives P(Z ≤ 0): the distribution function was flat for
# |z| ≲ 5e-8, and quantiles near P(Z ≤ 0) converged to the edge of the flat stretch (2.05e-8 for
# 2.7e-10).
const _NEAR_LOCATION = 1.0e-5

# Near the location: P(Z ≤ 0) less the integral of the density, smooth there, from z to 0. For
# |z| (1 + |α|) ≤ 1e-5 that integral is at most a few times 1e-5 of P(Z ≤ 0), so the difference
# loses nothing.
function _loglower_near(z::T, α::T, ν::T, F0::T, rtol::T) where {T<:Real}
    I, _ = quadgk(t -> exp(_std_logpdf(t, α, ν)), z, zero(T); rtol)
    return log(F0 - I)
end

# The integrands, divided by their value at u*, as functions of s; t = u² − u*², formed as a
# product so that it is exact near s = 0. Callable structs: a closure over variables assigned in
# two branches of one function is boxed, which made every evaluation allocate.
struct _StudentTail{T}
    h::T
    us::T
    σ::T
    a::T              # c / (1 + c u*²)
    b::T              # 1 / (1 + u*²)
end
@inline function (f::_StudentTail)(s)
    t = f.σ * s * (2 * f.us + f.σ * s)
    return exp(-f.h * log1p(f.a * t) - log1p(f.b * t))
end

struct _NormalTail{T}
    k::T
    us::T
    σ::T
    b::T
end
@inline function (f::_NormalTail)(s)
    t = f.σ * s * (2 * f.us + f.σ * s)
    return exp(-f.k * t - log1p(f.b * t))
end

# ∫ over s from (α − u*)/σ to ∞. For α < 0 the integrand is largest at s = 0, inside: the part
# below it gets breakpoints at a geometric spread, so that a long interval does not leave every
# first node where the integrand has died out.
function _lower_integral(f, α::T, σ::T, rtol::T) where {T<:Real}
    J, _ = quadgk(f, zero(T), T(Inf); rtol)
    α < 0 || return J
    lo = α / σ
    J2, _ = lo < -64 ? quadgk(f, lo, T(-64), T(-16), T(-4), T(-1), zero(T); rtol) :
            lo < -4 ? quadgk(f, lo, T(-4), T(-1), zero(T); rtol) : quadgk(f, lo, zero(T); rtol)
    return J + J2
end

# The upper tail follows from the reflection P(Z > z; α) = P(Z ≤ −z; −α).
_std_logcdf(z, α, ν) = z <= 0 ? _loglower(z, α, ν) : _log1mexp(_loglower(-z, -α, ν))
_std_cdf(z, α, ν) = z <= 0 ? exp(_loglower(z, α, ν)) : -expm1(_loglower(-z, -α, ν))

# In Float32 the tolerance above is 100 eps(Float32), 1.2e-5, and QuadGK can stop after its
# first 15 nodes with an error estimate a hundred times too small: near the location of a
# skew-normal with α = 3 the probability came out 7e-3 off in relative terms. In Float32 the
# integrand also underflows in the far tails. Both functions are therefore computed in Float64,
# as for Float64 parameters, and rounded once.
function _std_logcdf(z::Float32, α::Float32, ν::Float32)
    return Float32(_std_logcdf(Float64(z), Float64(α), Float64(ν)))
end
function _std_cdf(z::Float32, α::Float32, ν::Float32)
    return Float32(_std_cdf(Float64(z), Float64(α), Float64(ν)))
end

"""
    _std_quantile(p, α, ν)

Solve `P(Z ≤ x) = p` for the standardised skew-t, `0 < p < 1`; meant for `p ≤ 1/2`, the upper half
being reached by reflection. Newton's method on `log P(Z ≤ x) − log p`, safeguarded by bisection
inside the bracket given by the two limiting half-t distributions (`α → ∓∞`):
`T_ν⁻¹(p/2) ≤ x ≤ T_ν⁻¹((1+p)/2)`.
"""
function _std_quantile(p::T, α::T, ν::T) where {T<:Real}
    lo = T(tdistinvcdf(ν, p / 2))
    hi = T(tdistinvcdf(ν, (1 + p) / 2))
    # The library quantile can overflow where the root does not: in Float64 p/2 underflows to 0
    # for the smallest p (and in Float32, solved in Float64 below, T₁⁻¹(5e-21) is -Inf where the
    # root for α = 3, ν = 1 is -1.6e18). Neither Newton's method nor bisection can start from
    # -Inf, and bisection from the largest finite number needs more halvings than it is given:
    # the bracket is widened from its finite end instead, geometrically.
    isfinite(lo) || return _widen_and_solve(log(p), α, ν, hi - 1, hi)
    return _solve_quantile(log(p), α, ν, lo, hi)
end

# In Float32, as the distribution function: solved in Float64 and rounded. Solved in Float32,
# the quantile had the errors of the Float32 distribution function, and a Newton step to a root
# on the end of the bracket (α = -30, where the skew-t tail is that of the half-t) fell outside
# it by rounding: bisection then stopped 1.2e-5 (1 + |z|) short of the root (ν = 3.4,
# p = 0.0015).
function _std_quantile(p::Float32, α::Float32, ν::Float32)
    return Float32(_std_quantile(Float64(p), Float64(α), Float64(ν)))
end

# Solve log P(Z ≤ x) = logp given a finite bracket [lo, hi] that is expected, but not required,
# to contain the root. A root beyond the largest finite number of T gives ∓Inf.
function _solve_quantile(logp::T, α::T, ν::T, lo::T, hi::T) where {T<:Real}
    # The starting point is in T, as `_newton_bisect` requires: not a literal 1 / 2.
    x, residual = _newton_bisect(logp, α, ν, lo, hi, lo + (hi - lo) * (one(T) / 2 + atan(α) / π))
    abs(residual) <= sqrt(eps(T)) && return x
    # The iteration stalled at an end of the bracket, so the root lies outside it: the Student-t
    # quantiles that define the bracket are library values and can be inaccurate at extreme
    # probabilities.
    return _widen_and_solve(logp, α, ν, lo, hi)
end

# Widen a finite bracket until it provably contains the root, then solve in it. The ends stop at
# the largest finite number: bisection cannot start from an infinite one.
function _widen_and_solve(logp::T, α::T, ν::T, lo::T, hi::T) where {T<:Real}
    top = floatmax(T)
    w = 1 + abs(hi - lo)
    while _std_logcdf(lo, α, ν) > logp
        lo == -top && return -T(Inf)
        lo = max(lo - w, -top)
        w *= 2
    end
    while _std_logcdf(hi, α, ν) < logp
        hi == top && return T(Inf)
        hi = min(hi + w, top)
        w *= 2
    end
    return first(_newton_bisect(logp, α, ν, lo, hi, _midpoint(lo, hi)))
end

# (lo + hi) / 2, also when the sum overflows: two ends near the largest finite number.
_midpoint(lo, hi) = (m = (lo + hi) / 2; isfinite(m) ? m : lo / 2 + hi / 2)

# Newton's method on log F(x) − log p inside [lo, hi], falling back to bisection whenever a step
# leaves the bracket. Returns the solution and the last residual evaluated.
function _newton_bisect(logp::T, α::T, ν::T, lo::T, hi::T, x::T) where {T<:Real}
    tol = max(T(1.0e-13), 100 * eps(T))
    g = T(Inf)
    for _ in 1:200
        logF = _std_logcdf(x, α, ν)
        g = logF - logp
        iszero(g) && return x, g
        g > 0 ? (hi = x) : (lo = x)
        xnew = x - g * exp(logF - _std_logpdf(x, α, ν))
        (lo < xnew < hi) || (xnew = _midpoint(lo, hi))
        converged = abs(xnew - x) <= tol * (1 + abs(x))
        x = xnew
        converged && break
    end
    return x, g
end

# ---------------------------------------------------------------------------------------------
# Distributions.jl interface
# ---------------------------------------------------------------------------------------------

function logpdf(d::SkewT, x::Real)
    z, α, ν = _standardised(d, x)
    return _std_logpdf(z, α, ν) - log(oftype(z, d.ω))
end
pdf(d::SkewT, x::Real) = exp(logpdf(d, x))

# The upper tail of the standardised variable at z is the lower tail of its reflection at −z.
_reflected((z, α, ν)) = (-z, -α, ν)

cdf(d::SkewT, x::Real) = _std_cdf(_standardised(d, x)...)
ccdf(d::SkewT, x::Real) = _std_cdf(_reflected(_standardised(d, x))...)
logcdf(d::SkewT, x::Real) = _std_logcdf(_standardised(d, x)...)
logccdf(d::SkewT, x::Real) = _std_logcdf(_reflected(_standardised(d, x))...)

function _check_probability(p::Real)
    (0 <= p <= 1) || throw(DomainError(p, "a probability must lie in [0, 1]"))
    return nothing
end

# Quantiles too are computed in the type of the parameters widened to that of the probability.
# The probability of the nearer tail, p or 1 - p, is formed in the type of p and then converted,
# and one that converts to 0 has the quantile ±Inf. Tested before the conversion, a BigFloat
# probability of 1e-400, 0 in Float64, went on with a log probability of -Inf, and the search
# ended at ∓1.3e154, the edge of the normal's distribution function.
function quantile(d::SkewT, p::Real)
    _check_probability(p)
    S = _evaltype(d, p)
    α, ν = S(d.α), S(d.ν)
    if p <= 1 / 2
        q = S(p)
        iszero(q) && return S(-Inf)
        z = _std_quantile(q, α, ν)
    else
        q = S(1 - p)
        iszero(q) && return S(Inf)
        z = -_std_quantile(q, -α, ν)
    end
    return d.ξ + d.ω * z
end

function cquantile(d::SkewT, p::Real)
    _check_probability(p)
    S = _evaltype(d, p)
    α, ν = S(d.α), S(d.ν)
    if p <= 1 / 2
        q = S(p)
        iszero(q) && return S(Inf)
        z = -_std_quantile(q, -α, ν)
    else
        q = S(1 - p)
        iszero(q) && return S(-Inf)
        z = _std_quantile(q, α, ν)
    end
    return d.ξ + d.ω * z
end

# Stochastic representation (methodology eq. 5.2): Z = δ|U₀| + √(1−δ²) U₁ with δ = α/√(1+α²),
# divided by √(χ²_ν/ν) for finite ν.
function Base.rand(rng::AbstractRNG, d::SkewT{T}) where {T}
    r = hypot(one(T), d.α)
    z = (d.α * abs(randn(rng, T)) + randn(rng, T)) / r
    if isfinite(d.ν)
        z /= sqrt(T(rand(rng, Chisq(d.ν))) / d.ν)
    end
    return d.ξ + d.ω * z
end

# ---------------------------------------------------------------------------------------------
# Moments (methodology eq. 5.5)
# ---------------------------------------------------------------------------------------------

_delta(α) = α / hypot(one(α), α)

# E|T_ν|-type constant b_ν = √(ν/π) Γ((ν−1)/2)/Γ(ν/2) = √ν B((ν−1)/2, 1/2)/π; √(2/π) in the
# normal limit. As a beta function: the difference of the two log-gamma values lost a digit for
# every factor of ten in ν beyond about 10⁵, and at ν = 10¹⁵ the variance was negative.
function _bnu(ν::T) where {T<:Real}
    isinf(ν) && return sqrt(2 / T(π))
    return sqrt(ν) * exp(logbeta((ν - 1) / 2, one(T) / 2)) / T(π)
end

# ν/(ν − k), equal to one in the normal limit.
_dofratio(ν, k) = isinf(ν) ? one(ν) : ν / (ν - k)

# Mean and variance of the standardised variable.
_std_mean(α, ν) = _delta(α) * _bnu(ν)
_std_var(α, ν) = _dofratio(ν, 2) - _std_mean(α, ν)^2

function mean(d::SkewT{T}) where {T}
    d.ν > 1 || return T(NaN)
    return d.ξ + d.ω * _std_mean(d.α, d.ν)
end

function var(d::SkewT{T}) where {T}
    d.ν > 2 && return d.ω^2 * _std_var(d.α, d.ν)
    return d.ν > 1 ? T(Inf) : T(NaN)
end

function skewness(d::SkewT{T}) where {T}
    α, ν = d.α, d.ν
    ν > 3 || return T(NaN)
    δ = _delta(α)
    μ = _std_mean(α, ν)
    κ3 = μ * ((3 - δ^2) * _dofratio(ν, 3) - 3 * _dofratio(ν, 2) + 2 * μ^2)
    return κ3 / _std_var(α, ν)^(3 // 2)
end

# Excess kurtosis.
function kurtosis(d::SkewT{T}) where {T}
    α, ν = d.α, d.ν
    ν > 4 || return ν > 2 ? T(Inf) : T(NaN)
    δ = _delta(α)
    μ = _std_mean(α, ν)
    κ2 = _std_var(α, ν)
    # As a product of two ratios: ν² and (ν - 2)(ν - 4) overflow from √floatmax on (1.3e154 in
    # Float64, 1.8e19 in Float32), and their quotient was NaN.
    fourth = 3 * _dofratio(ν, 2) * _dofratio(ν, 4)
    κ4 = fourth - 4 * μ^2 * (3 - δ^2) * _dofratio(ν, 3) + 6 * μ^2 * _dofratio(ν, 2) - 3 * μ^4 -
         3 * κ2^2
    return κ4 / κ2^2
end
