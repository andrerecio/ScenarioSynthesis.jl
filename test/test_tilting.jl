#! format: off
# Entropic tilting on percentiles, scenarios and the backstop: docs/method/methodology.md §6–§7.

@testsnippet TiltingSetup begin
    using Distributions
    using QuadGK

    # December 2007: baseline from the closed form (5.7), scenario medians unrounded.
    BASELINE = SkewT(1.3, 1.2 / quantile(TDist(50), 0.85), 0.0, 50.0)
    MEDIANS = [0.95, -0.35, 1.70, 1.90, 1.20, 1.55]

    within(a, b, tol) = size(a) == size(b) && all(abs.(a .- b) .<= tol)
end

@testitem "Tilting: percentiles in the upper tail of a mixture" tags = [:tilting] setup = [TiltingSetup] begin
    m = MixtureModel([Normal(), Normal(1, 1)])
    tail(x) = (ccdf(Normal(), x) + ccdf(Normal(1, 1), x)) / 2
    # Subtracting the mixture CDF from one gave a density of mass 0.967 at 9
    # and ruled out a tilt at 12 altogether.
    for x in (9.0, 12.0)
        d = tilt(m, 0.5 => x)
        @test d.mass[2] ≈ tail(x) rtol = 1e-13
        @test quadgk(y -> pdf(d, y), -Inf, 0.0, x, Inf; rtol = 1e-11)[1] ≈ 1 rtol = 1e-10
        expected = 0.5 * tail(x + 0.01) / tail(x)
        @test ccdf(d, x + 0.01) ≈ expected rtol = 1e-12
        @test cdf(d, x + 0.01) ≈ 1 - expected rtol = 1e-12
        @test logccdf(d, x + 0.01) ≈ log(expected) atol = 1e-12
        @test logcdf(d, x + 0.01) ≈ log1p(-expected) atol = 1e-12
        @test tail(quantile(d, 0.75)) ≈ tail(x) / 2 rtol = 1e-12
        @test tail(cquantile(d, 0.25)) ≈ tail(x) / 2 rtol = 1e-12
        @test quantile(d, 1.0) == cquantile(d, 0.0) == Inf
    end
    # A finite interval between two targets, and the same tail after a shift or reflection.
    shifted = tilt(m + 1, [0.25, 0.75] => [13.0, 13.1])
    @test shifted.mass[2] ≈ tail(12.0) - tail(12.1) rtol = 1e-12
    @test cdf(shifted, quantile(shifted, 0.5)) ≈ 0.5 atol = 1e-12
    reflected = tilt(-1 * m, 0.5 => -12.0)
    @test cdf(reflected, quantile(reflected, 0.25)) ≈ 0.25 atol = 1e-12
end

@testitem "Tilting: percentiles in the tails of a truncated and of a Student-t baseline" tags = [:tilting] setup = [TiltingSetup] begin
    # The upper tail of a truncated distribution came as a difference of two c.d.f.s near 1: a
    # normal truncated at 0 and tilted to a median of 8 had a mass of 0.967, and 9 was refused.
    for (lower, upper, m) in ((0.0, nothing, 8.0), (0.0, nothing, 12.0), (0.0, 10.0, 9.0), (8.0, nothing, 9.0), (8.0, 9.0, 8.5))
        d = tilt(truncated(Normal(); lower, upper), 0.5 => m)
        beyond = upper === nothing ? 0.0 : ccdf(Normal(), upper)
        exact = 0.5 * (ccdf(Normal(), m + 0.05) - beyond) / (ccdf(Normal(), m) - beyond)
        @test ccdf(d, m + 0.05) ≈ exact rtol = 1e-12
        @test cdf(d, m + 0.05) ≈ 1 - exact rtol = 1e-12
        @test logccdf(d, m + 0.05) ≈ log(exact) atol = 1e-12
        @test quadgk(y -> pdf(d, y), lower, (lower + m) / 2, m, m + 1, something(upper, Inf); rtol = 1e-11)[1] ≈ 1 rtol = 1e-9
        for u in (0.01, 0.3, 0.6, 0.99)
            @test cdf(d, quantile(d, u)) ≈ u rtol = 1e-11
            @test ccdf(d, cquantile(d, u)) ≈ u rtol = 1e-11
        end
        @test quantile(d, 0.0) == lower && quantile(d, 1.0) == something(upper, Inf)
    end
    low = tilt(truncated(Normal(); upper = 0.0), 0.5 => -12.0)
    @test cdf(low, -12.05) ≈ 0.5 * cdf(Normal(), -12.05) / cdf(Normal(), -12.0) rtol = 1e-12

    # The tails of a Student-t from StatsFuns are lost far out, 0 for TDist(1) at 1e8. Exact: the
    # upper tail of a Cauchy is atan(1/y)/π.
    far = tilt(TDist(1.0), 0.5 => 1e8)
    @test ccdf(far, 3e8) ≈ 0.5 * atan(1 / 3e8) / atan(1 / 1e8) rtol = 1e-12
    @test far.scale ≈ tilt(SkewT(0.0, 1.0, 0.0, 1.0), 0.5 => 1e8).scale rtol = 1e-14
    @test tilt(2.0 * TDist(3.0) + 1.0, 0.5 => 2e7).scale ≈ tilt(SkewT(1.0, 2.0, 0.0, 3.0), 0.5 => 2e7).scale rtol = 1e-12
end

@testitem "Tilting: the tilted distribution" tags = [:tilting] setup = [TiltingSetup] begin
    d = tilt(BASELINE, 0.5 => -0.35)
    @test d isa PercentileTilt{SkewT{Float64}}
    @test d isa ContinuousUnivariateDistribution
    @test d.baseline === BASELINE && d.probs == [0.5] && d.values == [-0.35]

    # The target is hit, exactly.
    @test median(d) == -0.35
    @test cdf(d, -0.35) ≈ 0.5 atol = 1e-14
    # The density is the baseline's, rescaled on either side: by 0.5 / F0(m) and 0.5 / (1 - F0(m)).
    F0 = cdf(BASELINE, -0.35)
    @test d.scale ≈ [0.5 / F0, 0.5 / (1 - F0)] rtol = 1e-13
    for y in (-6.0, -1.0, -0.35)
        @test pdf(d, y) ≈ pdf(BASELINE, y) * 0.5 / F0 rtol = 1e-13
        @test logpdf(d, y) ≈ log(pdf(d, y)) rtol = 1e-13
    end
    for y in (-0.349, 0.0, 1.3, 7.0)
        @test pdf(d, y) ≈ pdf(BASELINE, y) * 0.5 / (1 - F0) rtol = 1e-13
    end
    @test pdf(d, -0.35) / pdf(d, nextfloat(-0.35)) ≈ (1 - F0) / F0 rtol = 1e-9        # the jump
    @test quadgk(y -> pdf(d, y), -Inf, -0.35, Inf; rtol = 1e-12)[1] ≈ 1 rtol = 1e-10

    # Three percentiles.
    probs, values = [0.15, 0.5, 0.85], [-1.6, -0.35, 0.9]
    d3 = tilt(BASELINE, probs => values)
    @test quantile.(d3, probs) == values
    @test cdf.(d3, values) ≈ probs atol = 1e-14
    @test sum(d3.target) ≈ 1 && sum(d3.mass) ≈ 1
    @test d3.scale ≈ d3.target ./ d3.mass
    @test quadgk(y -> pdf(d3, y), -Inf, values..., Inf; rtol = 1e-12)[1] ≈ 1 rtol = 1e-10

    # Distribution function, its complement and the quantile function agree with each other and
    # with the integral of the density, in every interval and far in both tails.
    for dist in (d, d3), y in (-30.0, -3.0, -1.6, -1.0, -0.35, 0.0, 0.9, 1.3, 4.0, 40.0)
        @test cdf(dist, y) + ccdf(dist, y) ≈ 1 atol = 1e-14
        lower = quadgk(v -> pdf(dist, v), -Inf, filter(<(y), dist.values)..., y; rtol = 1e-12)[1]
        @test cdf(dist, y) ≈ lower rtol = 1e-9
        @test exp(logcdf(dist, y)) ≈ cdf(dist, y) rtol = 1e-12
        @test exp(logccdf(dist, y)) ≈ ccdf(dist, y) rtol = 1e-12
    end
    # Further out the probabilities underflow and their logarithms must not: the grid of two
    # variables takes its normal scores from them (methodology §12.4). In an outer interval the
    # tilt is the baseline times a constant; and the slope of log F is the density over F.
    normal = tilt(Normal(), probs => values)
    @test cdf(normal, -40.0) == 0 && ccdf(normal, 40.0) == 0
    @test logcdf(normal, -40.0) ≈ log(normal.scale[1]) + logcdf(Normal(), -40.0) rtol = 1e-13
    @test logccdf(normal, 40.0) ≈ log(normal.scale[end]) + logccdf(Normal(), 40.0) rtol = 1e-13
    for y in (-40.0, -60.0)
        slope = (logcdf(normal, y + 1e-4) - logcdf(normal, y - 1e-4)) / 2e-4
        @test slope ≈ exp(logpdf(normal, y) - logcdf(normal, y)) rtol = 1e-6
    end
    @test cdf(d3, -1e9) == 0 && ccdf(d3, 1e9) == 0
    @test logcdf(d3, -1e9) ≈ log(d3.scale[1]) + logcdf(BASELINE, -1e9) rtol = 1e-13
    @test logccdf(d3, 1e9) ≈ log(d3.scale[end]) + logccdf(BASELINE, 1e9) rtol = 1e-13
    @test logcdf(d3, 1e9) == 0 && logccdf(d3, -1e9) == 0
    for dist in (d, d3), u in (1e-12, 1e-6, 0.01, 0.15, 0.3, 0.5, 0.6, 0.85, 0.99, 1 - 1e-9)
        @test cdf(dist, quantile(dist, u)) ≈ u rtol = 1e-10
        @test ccdf(dist, cquantile(dist, min(u, 1 - u))) ≈ min(u, 1 - u) rtol = 1e-10
    end
    @test cquantile(d3, 1e-12) ≈ cquantile(BASELINE, 1e-12 / d3.scale[end]) rtol = 1e-12
    @test issorted(quantile.(d3, 0.01:0.01:0.99))
    @test (quantile(d, 0), quantile(d, 1)) == (-Inf, Inf)
    @test (cdf(d, -Inf), cdf(d, Inf), ccdf(d, -Inf), ccdf(d, Inf)) == (0.0, 1.0, 1.0, 0.0)
    @test pdf(d, Inf) == 0 && isnan(pdf(d, NaN)) && isnan(cdf(d, NaN)) && isnan(ccdf(d, NaN))
    @test_throws DomainError quantile(d, 1.5)
    @test_throws DomainError cquantile(d, -0.1)

    @test (minimum(d), maximum(d)) == (-Inf, Inf) && insupport(d, 0.0) && partype(d) == Float64
    @test sprint(show, d3) == "PercentileTilt($BASELINE; P15 = -1.6, P50 = -0.35, P85 = 0.9)"
    @test occursin("P2.5 = -3.0", sprint(show, tilt(BASELINE, 0.025 => -3.0)))
end

@testitem "Tilting: quantiles next to a target far in the tail" tags = [:tilting] setup = [TiltingSetup] begin
    # In an inner interval the quantile inverted the baseline probability below the point,
    # counted from the lower edge. Next to an upper target far in the tail that sum rounds to 1:
    # just below 0.85 the tilt to 0 and 12 had its quantile Inf, and up to 0.04 short of the right
    # value before that. Past a lower edge in the upper half of the baseline, the probability
    # above the point came from a difference that lost its digits: 1.6e-3 off for 8 and 12.
    # The exact quantile: the baseline probability above the point is that above the upper
    # target plus (P85 - u) / 0.70 of the interval's, below it that below the lower target plus
    # (u - P15) / 0.70 of it; in BigFloat, then inverted.
    standard = Normal(big(0.0), big(1.0))
    function exact(lo, hi, u)
        mass = ccdf(standard, big(lo)) - ccdf(standard, big(hi))
        share = mass / (big(0.85) - big(0.15))
        above = ccdf(standard, big(hi)) + (big(0.85) - big(u)) * share
        below = cdf(standard, big(lo)) + (big(u) - big(0.15)) * share
        return above < below ? cquantile(Normal(), Float64(above)) : quantile(Normal(), Float64(below))
    end
    for (lo, hi, us) in ((0.0, 12.0, [prevfloat(0.85, k) for k in 2000:-1:1]),
                         (8.0, 12.0, [prevfloat(0.85, k) for k in 2000:-1:1]),
                         (-12.0, 0.0, [nextfloat(0.15, k) for k in 1:2000]))
        d = tilt(Normal(), [0.15, 0.85] => [lo, hi])
        qs = quantile.(d, us)
        @test all(y -> lo <= y <= hi, qs)
        @test issorted(qs)
        @test all(isapprox(qs[i], exact(lo, hi, us[i]); rtol = 1e-12) for i in eachindex(us))
        # From the upper tail: the probability above the point is 1 - u, exactly. Computed as the
        # quantile at 1 - u, rounded, the last digits of u were lost next to the target.
        cs = cquantile.(d, 1 .- us)
        @test all(y -> lo <= y <= hi, cs)
        @test all(isapprox(cs[i], exact(lo, hi, 1 - big(1 - us[i])); rtol = 1e-12) for i in eachindex(us))
    end
    # The upper tail probabilities next to the target at 0.85: 1 - 0.85 is nextfloat(0.15).
    d = tilt(Normal(), [0.15, 0.85] => [0.0, 12.0])
    us = [nextfloat(0.15, k) for k in 1:2000]
    cs = cquantile.(d, us)
    @test cs[1] == 12.0 && issorted(cs; rev = true) && all(y -> 0 <= y <= 12, cs)
    @test all(isapprox(cs[i], exact(0.0, 12.0, 1 - big(us[i])); rtol = 1e-12) for i in eachindex(us))

    # The outer intervals, next to a target far in the opposite tail. Counted from the end of the
    # line, the probability rounded to 1: just above 0.15 the tilt to -12 had its quantile -Inf,
    # four floats above it 0.02 off, and its mirror and the quantile from the upper tail lost the
    # same digits. Exact: the tilt is the baseline times p / Φ(v) below the target and
    # (1 - p) / (1 - Φ(v)) above it.
    function exact_one(p, v, t)                 # the point the tilt has probability t below
        p, t = big(p), big(t)
        F, G = cdf(standard, big(v)), ccdf(standard, big(v))
        below, above = t <= p ? (t * F / p, (p - t + t * G) / p) :
                       ((t - p + (1 - t) * F) / (1 - p), (1 - t) * G / (1 - p))
        return above < below ? cquantile(Normal(), Float64(above)) : quantile(Normal(), Float64(below))
    end
    low, high = tilt(Normal(), 0.15 => -12.0), tilt(Normal(), 0.85 => 12.0)
    above15, below85 = [nextfloat(0.15, k) for k in 1:2000], [prevfloat(0.85, k) for k in 2000:-1:1]
    for (d, p, v, us, upper) in ((low, 0.15, -12.0, above15, false), (high, 0.85, 12.0, below85, false),
                                 (low, 0.15, -12.0, below85, true), (high, 0.85, 12.0, above15, true))
        qs = upper ? cquantile.(d, us) : quantile.(d, us)
        @test all(isfinite, qs)
        @test issorted(qs; rev = upper)
        @test all(isapprox(qs[i], exact_one(p, v, upper ? 1 - big(us[i]) : us[i]); rtol = 1e-12) for i in eachindex(us))
    end
    # 1 - 0.85 is nextfloat(0.15) exactly; 1 - 0.15 is no Float64, and 0.85 is below it.
    @test quantile(low, 0.15) == -12.0 && cquantile(low, 0.85) > -12.0
    @test quantile(high, 0.85) == cquantile(high, nextfloat(0.15)) == 12.0
    @test quantile(low, 0.0) == cquantile(low, 1.0) == -Inf && quantile(low, 1.0) == cquantile(low, 0.0) == Inf
end

@testitem "Tilting: the distribution function next to a target far in the tail" tags = [:tilting] setup = [TiltingSetup] begin
    # Above the last target the probability below the point was 1 less the tail above it, and
    # below the first the probability above it 1 less the tail below, also where that tail is
    # nearly 1: next to a target at 1e-12 the distribution function fell by 2.2e-5 of itself from
    # the target to the next number, next to one at 1e-20 it fell to 0, and its logarithm to
    # -Inf; mirrored, next to a target at prevfloat(1), the tail above the target was 0. Below that
    # target, the probability below the point, the baseline's times a constant, rounded to 1. Exact:
    # p Φ(y) / Φ(v) below the target v, and p + (1 - p) (Φ(y) - Φ(v)) / (1 - Φ(v)) above it.
    # Close to a target off the median, the mass of the baseline between the two is a difference
    # of two values of Φ, good to 1e-16 of Φ and no better: 1e-7 of the mass at 1e-9 from 0, a
    # third of it at the number next to -3. There the functions are only required to be monotone.
    standard = Normal(big(0.0), big(1.0))
    function exact(p, v, y)
        p, F, Fy = big(p), cdf(standard, big(v)), cdf(standard, big(y))
        below = y <= v ? p * Fy / F : p + (1 - p) * (Fy - F) / (1 - F)
        return below, 1 - below
    end
    for (p, v) in ((1e-12, 0.0), (1e-20, 0.0), (1e-20, -3.0), (prevfloat(1.0), 0.7), (1 - 1e-14, 2.0))
        d = tilt(Normal(), p => v)
        ys = [v - 1, v - 1e-3, v, v + 1e-3, v + 0.5, v + 1, v + 3]
        iszero(v) && append!(ys, [-1e-300, prevfloat(v), nextfloat(v), 1e-300])
        around = sort!([ys; prevfloat(v, 2); prevfloat(v); nextfloat(v); nextfloat(v, 2)])
        @test issorted(cdf.(d, around)) && issorted(ccdf.(d, around); rev = true)
        @test issorted(logcdf.(d, around)) && issorted(logccdf.(d, around); rev = true)
        for y in ys
            below, above = exact(p, v, y)
            @test cdf(d, y) ≈ below rtol = 1e-12
            @test ccdf(d, y) ≈ above rtol = 1e-12
            @test logcdf(d, y) ≈ log(below) rtol = 1e-12
            @test logccdf(d, y) ≈ log(above) rtol = 1e-12
        end
    end
end

@testitem "Tilting: effective sample size of the tilt" tags = [:tilting] setup = [TiltingSetup] begin
    # Closed form (6.7); for a median alone 4 F0 (1 - F0).
    for m in MEDIANS
        d = tilt(BASELINE, 0.5 => m)
        F0 = cdf(BASELINE, m)
        @test tilting_ess(d) ≈ 4 * F0 * (1 - F0) rtol = 1e-13
        @test tilting_ess(d) ≈ ess(BASELINE, d) rtol = 1e-9          # it is an ordinary ESS
        @test 0 < tilting_ess(d) <= 1
    end

    # The ET% columns of the paper: Table 4 (medians) and Table 6 (three percentiles, the band
    # of the baseline around each median). Published values carry Monte Carlo noise of about 0.1.
    one = [100 * tilting_ess(tilt(BASELINE, 0.5 => m)) for m in MEDIANS]
    @test within(one, [94.3, 28.7, 92.6, 84.3, 99.5, 97.1], 0.15)
    three = [100 * tilting_ess(scenario_density(BASELINE, Scenario("s"; median = m, band = (0.15, 0.85)))) for m in MEDIANS]
    @test within(three, [92.3, 20.0, 90.1, 79.3, 99.4, 96.0], 0.15)

    # Tilting to percentiles the baseline already has changes nothing.
    probs = [0.15, 0.5, 0.85]
    same = tilt(BASELINE, probs => quantile.(BASELINE, probs))
    @test tilting_ess(same) ≈ 1 atol = 1e-12
    @test same.scale ≈ ones(4) atol = 1e-12
    @test pdf(same, 0.7) ≈ pdf(BASELINE, 0.7) rtol = 1e-12
    @test emr(BASELINE, same) ≈ 0.5 atol = 1e-9

    # A target deep in the tail of the baseline: tiny effective sample size, still exact.
    skewed = SkewT(1.2, 1.9, 2.1, 50.0)                              # December 2018 baseline
    far = tilt(skewed, 0.5 => -0.7)
    @test 100 * tilting_ess(far) ≈ 0.6 atol = 0.05                    # Tables 4 and 5: 0.6
    @test median(far) == -0.7
    @test cdf(far, -0.7) ≈ 0.5 atol = 1e-14
    @test tilting_ess(far) ≈ ess(skewed, far) rtol = 1e-8
    @test quadgk(y -> pdf(far, y), -Inf, -0.7, 1.2, Inf; rtol = 1e-12)[1] ≈ 1 rtol = 1e-9
end

@testitem "Tilting: other baselines, sampling, arguments" tags = [:tilting] setup = [TiltingSetup] begin
    using StableRNGs

    # The tilt minimises the Kullback–Leibler divergence from the baseline among densities with
    # the target median: here against the location shift that has the same median.
    baseline = Normal(1.0, 2.0)
    d = tilt(baseline, 0.5 => 2.5)
    kl(g) = quadgk(y -> pdf(g, y) * (logpdf(g, y) - logpdf(baseline, y)), -Inf, 2.5, Inf; rtol = 1e-10)[1]
    @test 0 < kl(d) < kl(Normal(2.5, 2.0))
    F0 = cdf(baseline, 2.5)
    @test kl(d) ≈ 0.5 * log(0.5 / F0) + 0.5 * log(0.5 / (1 - F0)) rtol = 1e-8

    # A baseline with bounded support, a mixture as baseline, and a tilt of a tilt.
    u = tilt(Uniform(0, 1), [0.25, 0.5] => [0.1, 0.6])
    @test (minimum(u), maximum(u)) == (0.0, 1.0)
    @test pdf(u, 0.05) ≈ 2.5 && pdf(u, 0.3) ≈ 0.5 && pdf(u, 0.8) ≈ 1.25 && pdf(u, 1.2) == 0
    @test quantile(u, 0.75) ≈ 0.8
    mix = MixtureModel([Normal(-2, 1), Normal(3, 0.5)], [0.4, 0.6])
    @test median(tilt(mix, 0.5 => 0.0)) == 0.0
    nested = tilt(d, [0.1, 0.9] => [-2.0, 5.0])
    @test quantile.(nested, [0.1, 0.9]) == [-2.0, 5.0]
    @test quadgk(y -> pdf(nested, y), -Inf, -2.0, 2.5, 5.0, Inf; rtol = 1e-12)[1] ≈ 1 rtol = 1e-10

    # Quadrature places its cuts at the jumps, including those of a tilt inside a tilt.
    overlap(y) = (a = pdf(baseline, y); b = pdf(nested, y); a + b > 0 ? a * b / (a + b) : 0.0)
    @test emr(baseline, nested) ≈ quadgk(overlap, -Inf, -2.0, 2.5, 5.0, Inf; rtol = 1e-12)[1] atol = 1e-9
    @test captured_mass(discretize(baseline, (d, nested, u))) ≈ ones(3) atol = 1e-9

    # Draws have the target percentiles.
    rng = StableRNG(42)
    d3 = tilt(BASELINE, [0.15, 0.5, 0.85] => [-1.6, -0.35, 0.9])
    x = rand(rng, d3, 40_000)
    for (p, v) in zip(d3.probs, d3.values)
        @test mean(x .<= v) ≈ p atol = 4 * sqrt(p * (1 - p) / length(x))
    end

    # Arguments.
    @test tilt(BASELINE, 0.5 => 1).values == [1.0]
    @test tilt(BASELINE, (0.2, 0.7) => (0, 2)).probs == [0.2, 0.7]
    @test_throws ArgumentError tilt(BASELINE, [0.5, 0.2] => [0.0, 1.0])            # probabilities not increasing
    @test_throws ArgumentError tilt(BASELINE, [0.2, 0.5] => [1.0, 0.0])            # values not increasing
    @test_throws ArgumentError tilt(BASELINE, [0.2, 0.5] => [1.0, 1.0])
    @test_throws ArgumentError tilt(BASELINE, 0.0 => 1.0)
    @test_throws ArgumentError tilt(BASELINE, 1.0 => 1.0)
    @test_throws ArgumentError tilt(BASELINE, 0.5 => Inf)
    @test_throws ArgumentError tilt(BASELINE, Float64[] => Float64[])
    @test_throws DimensionMismatch tilt(BASELINE, [0.2, 0.5] => [1.0])
    @test_throws ArgumentError tilt(Uniform(0, 1), 0.5 => 2.0)                     # no baseline mass above 2

    # A number on one side and a vector on the other is one percentile. `collect` made the number
    # a 0-dimensional array, which passed the length checks and failed inside, with a MethodError.
    for pair in ([0.5] => 1.0, 0.5 => [1.0], (0.5,) => 1.0)
        @test median(tilt(BASELINE, pair)) == 1.0
        @test Scenario("x"; percentiles = pair).spec.values == [1.0]
    end
    @test Scenario("x"; percentiles = 0.5 => 1.0).spec.probs == [0.5]

    # A mass that is positive but too small to scale: 2.9e-316 above 38 standard deviations of a
    # normal. The scale was Inf, and the density, the distribution function and the draws with it.
    @test_throws "too small to scale" tilt(Normal(), 0.5 => 38.0)
    @test_throws ArgumentError tilt(Normal(), 0.5 => 38.5)                         # a mass of 0
end

@testitem "Tilting and synthesis with Float32 parameters" tags = [:tilting, :synthesis, :shift] setup = [TiltingSetup] begin
    # A skew-t with Float32 parameters is evaluated in Float64 at Float64 points, so its tilts, and
    # a synthesis with it as reference or baseline, are exactly those of the same parameters as
    # Float64. Each of these failed: the masses of the tilt came out as Float32, which the
    # PercentileTilt rejected, and the quantiles, which the shift and the evaluator need, threw.
    to64(d) = SkewT(Float64.(params(d))...)
    reference = SkewT(2.7f0, 2.2f0, -0.5f0, 3.4f0)
    for baseline in (SkewT(1.3f0, 1.146f0, 0.0f0, 50.0f0), SkewT(1.2f0, 1.9f0, 2.1f0, 50.0f0))
        t = tilt(baseline, [0.15, 0.5, 0.85] => [0.5, 1.5, 3.0])
        t64 = tilt(to64(baseline), [0.15, 0.5, 0.85] => [0.5, 1.5, 3.0])
        @test t isa PercentileTilt{SkewT{Float32}}
        @test t.mass == t64.mass
        @test t.scale == t64.scale
        @test quantile.(t, t.probs) == t.values
        @test within(cdf.(t, t.values), t.probs, 1e-14)
        @test tilting_ess(tilt(baseline, 0.5 => -0.35)) ==
              tilting_ess(tilt(to64(baseline), 0.5 => -0.35))

        scenarios = [Scenario("Recession"; median = -0.7), Scenario("Boom"; median = 2.0),
                     Scenario("Banded"; median = 1.5, band = (0.15, 0.85))]
        r = synthesize(reference, baseline, scenarios)
        r64 = synthesize(to64(reference), to64(baseline), scenarios)
        @test r.mode.weights == r64.mode.weights
        @test r.mle.weights == r64.mle.weights
        @test r.tilting_ess == r64.tilting_ess
        @test r.design.converged

        shifts = [Scenario("Recession"; median = -0.7, method = :shift),
                  Scenario("Boom"; median = 2.0, method = :shift)]
        s = synthesize(reference, baseline, shifts; backstop = false)
        s64 = synthesize(to64(reference), to64(baseline), shifts; backstop = false)
        @test s.mode.weights == s64.mode.weights
    end
end

@testitem "Scenarios and the backstop" tags = [:tilting] setup = [TiltingSetup] begin
    # A point forecast taken as the median.
    s = Scenario("Credit crunch"; median = -0.35)
    @test s.name == "Credit crunch"
    d = scenario_density(BASELINE, s)
    @test d isa PercentileTilt && d.probs == [0.5] && d.values == [-0.35]
    @test sprint(show, s) == "Scenario(\"Credit crunch\", P50 = -0.35)"

    # With the band of the baseline around it, (6.5): P15 = m - 1.2, P85 = m + 1.2 here.
    banded = Scenario("Credit crunch"; median = -0.35, band = (0.15, 0.85))
    d3 = scenario_density(BASELINE, banded)
    @test d3.probs == [0.15, 0.5, 0.85]
    @test d3.values ≈ [-1.55, -0.35, 0.85] atol = 1e-10
    @test occursin("band = (0.15, 0.85)", sprint(show, banded))
    # An asymmetric baseline lends an asymmetric band.
    skewed = SkewT(1.2, 1.9, 2.1, 50.0)
    q = quantile.(skewed, [0.15, 0.5, 0.85])
    @test scenario_density(skewed, Scenario("s"; median = 0.0, band = (0.15, 0.85))).values ≈ [q[1] - q[2], 0.0, q[3] - q[2]]

    # Percentiles of its own, or a density of its own.
    own = Scenario("Recession"; percentiles = [0.15, 0.5, 0.85] => [-1.6, -0.35, 0.9])
    @test scenario_density(BASELINE, own).values == [-1.6, -0.35, 0.9]
    full = Scenario("Model B", Normal(1.2, 1.5))
    @test scenario_density(BASELINE, full) === Normal(1.2, 1.5)
    @test occursin("Normal", sprint(show, full))

    @test_throws ArgumentError Scenario("x")
    @test_throws ArgumentError Scenario("x"; median = NaN)
    @test_throws ArgumentError Scenario("x"; band = (0.15, 0.85))
    @test_throws ArgumentError Scenario("x"; median = 1.0, percentiles = [0.5] => [1.0])
    @test_throws ArgumentError Scenario("x"; percentiles = [0.5, 1.0])
    @test_throws DimensionMismatch Scenario("x"; percentiles = [0.2, 0.5] => [1.0])
    @test_throws ArgumentError Scenario("x"; median = 1.0, band = (0.6, 0.85))
    @test_throws ArgumentError Scenario("x"; median = 1.0, band = (0.15, 1.0))
    # Percentiles that no tilt of any baseline can have are refused with the scenario, as the
    # tilt refuses them. Only their number was checked, and [0.5, 0.5] => [1.0, 2.0] made a
    # scenario, refused when its density was built.
    @test_throws "strictly increasing" Scenario("x"; percentiles = [0.5, 0.2] => [0.0, 1.0])
    @test_throws "strictly increasing" Scenario("x"; percentiles = [0.5, 0.5] => [1.0, 2.0])
    @test_throws "strictly between 0 and 1" Scenario("x"; percentiles = [0.0, 0.5] => [1.0, 2.0])
    @test_throws "must be finite" Scenario("x"; percentiles = [0.5] => [Inf])
    @test_throws "at least one percentile" Scenario("x"; percentiles = Float64[] => Float64[])

    # Backstop (7.1): lowest P15, median of the medians, highest P85 of the alternatives.
    scenarios = [Scenario("S$j"; median = m) for (j, m) in enumerate(MEDIANS)]
    b = backstop(BASELINE, scenarios)
    @test b isa PercentileTilt && b.baseline === BASELINE && b.probs == [0.15, 0.5, 0.85]
    densities = [scenario_density(BASELINE, s) for s in scenarios]
    @test b.values[1] == minimum(quantile.(densities, 0.15)) == quantile(densities[2], 0.15)
    @test b.values[2] == 1.375                                       # between 1.20 and 1.55
    @test b.values[3] == maximum(quantile.(densities, 0.85)) == quantile(densities[4], 0.85)
    @test within(b.values, [-1.04, 1.375, 2.85], 0.006)              # methodology §10.5
    @test 100 * tilting_ess(b) ≈ 56.4 atol = 0.15                     # Table 4
    # More dispersed than every scenario.
    @test all(quantile(b, 0.15) <= quantile(dj, 0.15) && quantile(b, 0.85) >= quantile(dj, 0.85) for dj in densities)
    # Densities instead of scenarios, an odd number of them, other percentiles.
    @test backstop(BASELINE, densities).values == b.values
    @test backstop(BASELINE, densities[1:5]).values[2] == sort(MEDIANS[1:5])[3]
    wide = backstop(BASELINE, scenarios; probs = (0.05, 0.5, 0.95))
    @test wide.probs == [0.05, 0.5, 0.95] && wide.values[1] < b.values[1] && wide.values[3] > b.values[3]
    # With the three-percentile scenarios of Table 6.
    banded = [Scenario("S$j"; median = m, band = (0.15, 0.85)) for (j, m) in enumerate(MEDIANS)]
    b6 = backstop(BASELINE, banded)
    @test within(b6.values, [-1.55, 1.375, 3.10], 1e-9)
    @test 100 * tilting_ess(b6) ≈ 27.7 atol = 0.5                     # Table 6

    @test_throws ArgumentError backstop(BASELINE, Scenario[])
    @test_throws ArgumentError backstop(BASELINE, [1.0, 2.0])
end
