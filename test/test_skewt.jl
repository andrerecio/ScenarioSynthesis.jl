#! format: off
# Skew-t distribution: docs/method/methodology.md §5.1.

@testsnippet SkewTSetup begin
    using Distributions
    using QuadGK

    # A spread of shapes and tail weights, including the fitted densities of the paper (Table 3),
    # heavy tails (ν ≤ 1.5), strong skewness and the skew-normal limit.
    CASES = [(0.0, 3.0), (-0.5, 3.4), (-0.3, 3.0), (2.1, 50.0), (0.5, 50.0), (3.0, 5.0),
               (-8.0, 5.2), (30.0, 1.0), (-30.0, 1.5), (1.0, Inf), (-4.0, Inf)]
    POINTS = [-25.0, -6.0, -2.0, -0.5, 0.0, 0.3, 1.7, 5.0, 30.0]
end

@testitem "SkewT: construction and parameters" tags = [:skewt] setup = [SkewTSetup] begin
    d = SkewT(2.7, 2.2, -0.5, 3.4)
    @test d isa ContinuousUnivariateDistribution
    @test params(d) == (2.7, 2.2, -0.5, 3.4)
    @test (location(d), scale(d), shape(d), dof(d)) == (2.7, 2.2, -0.5, 3.4)
    @test partype(d) == Float64
    @test (minimum(d), maximum(d)) == (-Inf, Inf)
    @test insupport(d, 1.0e10) && !insupport(d, NaN)

    # Integers and mixed types are promoted to floats; three arguments give the skew-normal.
    @test SkewT(1, 2, 3, 5) === SkewT(1.0, 2.0, 3.0, 5.0)
    @test SkewT(1, 2.0f0, 3, 5) isa SkewT{Float32}
    @test SkewT(1, 2, 3) === SkewT(1.0, 2.0, 3.0, Inf)

    @test_throws DomainError SkewT(0, 0, 0, 5)
    @test_throws DomainError SkewT(0, -1, 0, 5)
    @test_throws DomainError SkewT(0, Inf, 0, 5)
    @test_throws DomainError SkewT(0, 1, 0, 0)
    @test_throws DomainError SkewT(0, 1, 0, NaN)
    @test_throws DomainError SkewT(0, 1, Inf, 5)
    @test_throws DomainError SkewT(NaN, 1, 0, 5)
    @test SkewT(0, -1, 0, 5; check_args = false).ω == -1

    # Its own display, whatever the version of Distributions (which changed its own in 0.25.133).
    @test sprint(show, SkewT(1.0, 2.0, -0.5, 3.0)) == "SkewT(1.0, 2.0, -0.5, 3.0)"
    @test sprint(show, SkewT(1.0f0, 2.0f0, 0.0f0, 5.0f0)) == "SkewT(1.0f0, 2.0f0, 0.0f0, 5.0f0)"
    @test sprint(show, SkewT(1 / 3, 2.0, 0.0, 5.0); context = :compact => true) == "SkewT(0.333333, 2.0, 0.0, 5.0)"
end

@testitem "SkewT: density" tags = [:skewt] setup = [SkewTSetup] begin
    # Definition (methodology eq. 5.1), written out independently.
    for (α, ν) in CASES, z in POINTS
        isinf(ν) && continue
        ref = 2 * pdf(TDist(ν), z) * cdf(TDist(ν + 1), α * z * sqrt((ν + 1) / (ν + z^2)))
        @test pdf(SkewT(0, 1, α, ν), z) ≈ ref rtol = 1e-12
    end
    # α = 0 is the Student-t, ν = Inf the skew-normal 2ϕ(z)Φ(αz).
    for z in POINTS
        @test pdf(SkewT(0, 1, 0, 7.3), z) ≈ pdf(TDist(7.3), z) rtol = 1e-13
        @test pdf(SkewT(0, 1, 0), z) ≈ pdf(Normal(), z) rtol = 1e-13
        @test pdf(SkewT(0, 1, -4), z) ≈ 2 * pdf(Normal(), z) * cdf(Normal(), -4z) rtol = 1e-12
    end
    # Location and scale, and consistency of the log density.
    d = SkewT(2.7, 2.2, -0.5, 3.4)
    for x in (-9.0, 0.0, 2.7, 11.0)
        @test pdf(d, x) ≈ pdf(SkewT(0, 1, -0.5, 3.4), (x - 2.7) / 2.2) / 2.2 rtol = 1e-13
        @test logpdf(d, x) ≈ log(pdf(d, x)) rtol = 1e-13
    end
    # Integrates to one.
    for (α, ν) in CASES
        shaped = SkewT(0.4, 1.3, α, ν)
        @test quadgk(x -> pdf(shaped, x), -Inf, 0.4, Inf; rtol = 1e-11)[1] ≈ 1 rtol = 1e-8
    end
    # Edges.
    @test pdf(d, Inf) == 0 && pdf(d, -Inf) == 0
    @test logpdf(d, Inf) == -Inf
    @test isnan(pdf(d, NaN))
    @test isfinite(logpdf(SkewT(0, 1, 2, 50), -1.0e150))

    # Large ν, towards the skew-normal: the Student-t density of StatsFuns subtracts two log-gamma
    # values and lost a digit for every factor of ten in ν beyond about 1e5 (at 1e15 the density
    # at 0 was e²; at 1e14 it integrated to 1.18). The difference from ν = Inf is below 15/ν here.
    for ν in (1e6, 1e10, 1e14, 1e15), z in (-2.0, 0.0, 1.5)
        @test pdf(SkewT(0, 1, 1, ν), z) ≈ pdf(SkewT(0, 1, 1), z) rtol = 20 / ν + 1e-13
    end
    @test quadgk(x -> pdf(SkewT(0, 1, 1, 1e14), x), -Inf, 0, Inf; rtol = 1e-11)[1] ≈ 1 rtol = 1e-9
    # Far on the light side of a large shape the Student-t c.d.f. in the density underflowed with
    # ν = 1e4 (it was -Inf from 1e4 to 1e6 at α = 50, z = -1): it agrees with the distribution
    # function, a different integral.
    for (α, ν, z) in ((50.0, 1e4, -1.0), (50.0, 1e6, -1.0), (5.0, 40.0, -30.0))
        heavy = SkewT(0, 1, α, ν)
        L = logcdf(heavy, z)
        @test isfinite(logpdf(heavy, z)) && isfinite(L)
        @test quadgk(x -> exp(logpdf(heavy, x) - L), -Inf, 1.01z, z; rtol = 1e-12)[1] ≈ 1 rtol = 1e-9
    end
end

@testitem "SkewT: distribution function" tags = [:skewt] setup = [SkewTSetup] begin
    # Against quadrature of the density, in both tails.
    for (α, ν) in CASES, z in POINTS
        d = SkewT(0, 1, α, ν)
        lower = quadgk(x -> pdf(d, x), -Inf, z; rtol = 1e-12)[1]
        upper = quadgk(x -> pdf(d, x), z, Inf; rtol = 1e-12)[1]
        @test cdf(d, z) ≈ lower rtol = 1e-8
        @test ccdf(d, z) ≈ upper rtol = 1e-8
    end

    # Closed forms.
    for z in -8:0.7:8
        @test cdf(SkewT(0, 1, 0, 7.3), z) ≈ cdf(TDist(7.3), z) atol = 1e-14       # Student-t
        @test cdf(SkewT(0, 1, 0), z) ≈ cdf(Normal(), z) atol = 1e-14              # normal
        @test cdf(SkewT(0, 1, 1), z) ≈ cdf(Normal(), z)^2 atol = 1e-14            # max of two normals
    end
    # Skew-Cauchy (ν = 1): F(x) = atan(x)/π + acos(λ/√((1+λ²)(1+x²)))/π.
    skewcauchy(x, λ) = atan(x) / π + acos(λ / sqrt((1 + λ^2) * (1 + x^2))) / π
    for λ in (-3.0, 0.4, 2.0), x in -20:1.3:20
        @test cdf(SkewT(0, 1, λ, 1), x) ≈ skewcauchy(x, λ) atol = 1e-14
    end

    for (α, ν) in CASES
        d = SkewT(0.4, 1.3, α, ν)
        # Mass below the location: 1/2 − atan(α)/π.
        @test cdf(d, 0.4) ≈ 1 / 2 - atan(α) / π atol = 1e-15
        # Reflection: F(x; α) = 1 − F(−x; −α), i.e. −X has shape −α.
        r = SkewT(-0.4, 1.3, -α, ν)
        for x in (-7.0, -0.2, 0.4, 3.1, 40.0)
            @test cdf(d, x) ≈ ccdf(r, -x) rtol = 1e-14
            @test cdf(d, x) + ccdf(d, x) ≈ 1 atol = 1e-13
            # log(F) through whichever of F and 1 − F is the small one.
            logF = cdf(d, x) <= 0.5 ? log(cdf(d, x)) : log1p(-ccdf(d, x))
            logS = ccdf(d, x) <= 0.5 ? log(ccdf(d, x)) : log1p(-cdf(d, x))
            # Where the probability underflows (the light tail of α = -4, ν = Inf at 40) its
            # logarithm is still finite, below that of the smallest number; tested further down.
            isfinite(logF) ? (@test logcdf(d, x) ≈ logF rtol = 1e-11) : (@test -Inf < logcdf(d, x) < log(floatmin()))
            isfinite(logS) ? (@test logccdf(d, x) ≈ logS rtol = 1e-11) : (@test -Inf < logccdf(d, x) < log(floatmin()))
        end
        # Monotone.
        xs = range(-30, 30; length = 61)
        @test issorted(cdf.(d, xs))
        @test (cdf(d, -Inf), cdf(d, Inf), ccdf(d, -Inf), ccdf(d, Inf)) == (0, 1, 1, 0)
    end

    # Far tails stay positive and finite in logs, and match the power-law tail of the Student-t:
    # for a skew-t the lower tail is 2 T_{ν+1}(−α√(ν+1)) times the Student-t tail, asymptotically.
    d = SkewT(0, 1, 2, 50)
    @test isfinite(logcdf(d, -60.0)) && logcdf(d, -60.0) < -100
    @test isfinite(logccdf(d, 60.0)) && logccdf(d, 60.0) < -100
    @test cdf(d, -1.0e200) == 0
    # (The Student-t c.d.f. of StatsFuns loses relative accuracy this far out, about eps·z²/ν, so
    # the exact t₃ tail is written out: 1/2 + (atan(x) + x/(1+x²))/π with x = z/√3, expanded.)
    ν, α = 3.0, -0.5
    for z in (-1.0e4, -1.0e6)
        t3tail = 2 * sqrt(3) / (π * abs(z)^3) * (1 - 18 / (5 * z^2))
        @test cdf(SkewT(0, 1, 0, ν), z) ≈ t3tail rtol = 1e-10
        ratio = cdf(SkewT(0, 1, α, ν), z) / cdf(SkewT(0, 1, 0, ν), z)
        @test ratio ≈ 2 * cdf(TDist(ν + 1), -α * sqrt(ν + 1)) rtol = 1e-7
        # Direct integral of the density over the tail, mapped to a finite interval.
        standard = SkewT(0, 1, α, ν)
        @test cdf(standard, z) ≈ quadgk(u -> pdf(standard, -1 / u) / u^2, 0, -1 / z; rtol = 1e-13)[1] rtol = 1e-12
    end

    # Where the integrand of (5.4) peaks far below one: the light lower tail of a positive shape,
    # and, far out, the heavy one of a negative shape, where the peak is narrower than the first
    # nodes of a quadrature in φ. Both gave -Inf. Against (5.4) integrated in BigFloat, where
    # nothing underflows, with the peak at max(α, 0) as a breakpoint; and against the normal tail
    # for α < 0, which is the skew-normal's to within 2Φ(αz) → 2 there.
    function bigtail(z, α)
        z, α = big(z), big(α)
        I = quadgk(u -> exp(-z^2 * u^2 / 2) / (1 + u^2), α, max(α, 0), max(α, 0) + 1, big(Inf); rtol = 1e-25)[1]
        return Float64(-z^2 / 2 + log(I / π))
    end
    for (α, z) in ((5.0, -8.0), (2.0, -25.0), (0.5, -95.0), (50.0, -2.0), (-2.0, -40.0))
        @test logcdf(SkewT(0, 1, α), z) ≈ bigtail(z, α) rtol = 1e-14
    end
    @test logcdf(SkewT(0, 1, -2.0), -1500.0) ≈ log(2) + log(cdf(Normal(), big(-1500.0))) rtol = 1e-14
    @test logccdf(SkewT(0, 1, -5.0), 8.0) ≈ bigtail(-8.0, 5.0) rtol = 1e-14
    for ν in (3.4, 1e4)
        light = SkewT(0, 1, 5.0, ν)
        z = -60.0 / sqrt(1 + 1 / ν)
        L = logcdf(light, z)
        @test isfinite(L)
        @test quadgk(x -> exp(logpdf(light, x) - L), -Inf, 1.01z, z; rtol = 1e-12)[1] ≈ 1 rtol = 1e-9
    end

    # Near the location the distribution function moves with the density. The integral (5.4)
    # misses the change of its integrand near u = 1/√c there: it was flat within about 5e-8 of
    # the location (0.49999999999999295 at -1e-8 for ν = 3, against 0.499999996324474).
    @test cdf(SkewT(0, 1, 0, 3.0), -1e-8) ≈ cdf(TDist(3.0), -1e-8) rtol = 1e-15
    for (α, ν) in CASES, δ in (-1e-9, -1e-10, 1e-10, 1e-9)
        near = SkewT(0, 1, α, ν)
        @test cdf(near, δ) ≈ cdf(near, 0.0) + pdf(near, 0.0) * δ atol = 4e-16
    end

    # Published parameters of the paper (Table 3): the NY Fed reference for December 2007 puts
    # about a quarter of its mass on negative growth, far more than the baseline.
    @test 0.20 < cdf(SkewT(2.7, 2.2, -0.5, 3.4), 0.0) < 0.30
    @test cdf(SkewT(1.3, 1.1, 0.0, 50.0), 0.0) < 0.13
end

@testitem "SkewT: quantiles" tags = [:skewt] setup = [SkewTSetup] begin
    probs = (1e-12, 1e-6, 0.01, 0.15, 0.25, 0.5, 0.75, 0.85, 0.99, 1 - 1e-9)
    for (α, ν) in CASES
        d = SkewT(1.0, 2.0, α, ν)
        for p in probs
            x = quantile(d, p)
            # Round trip, to a tolerance relative to the smaller tail probability.
            @test cdf(d, x) ≈ p rtol = 1e-11 * max(1, p / (1 - p))
            # (1 − p is not representable accurately enough for the extreme p.)
            0.01 <= p <= 0.99 && @test cquantile(d, 1 - p) ≈ x rtol = 1e-9
            # Bracket given by the two limiting half-t distributions.
            if p <= 0.99
                t = ν == Inf ? Normal() : TDist(ν)
                @test quantile(t, p / 2) - 1e-9 <= (x - 1.0) / 2.0 <= quantile(t, (1 + p) / 2) + 1e-9
            end
        end
        @test issorted(quantile.(d, collect(probs)))
        # Upper tail through the survival function, without loss of accuracy.
        for q in (1e-14, 1e-9)
            @test ccdf(d, cquantile(d, q)) ≈ q rtol = 1e-10
        end
        @test (quantile(d, 0), quantile(d, 1)) == (-Inf, Inf)
        @test (cquantile(d, 0), cquantile(d, 1)) == (Inf, -Inf)
    end

    # α = 0: Student-t quantiles; the median is the location.
    @test quantile(SkewT(1.3, 1.1, 0, 50), 0.5) ≈ 1.3 atol = 1e-14
    @test quantile(SkewT(0, 1, 0, 50), 0.85) ≈ quantile(TDist(50), 0.85) rtol = 1e-12
    @test median(SkewT(0, 1, 3, 5)) ≈ quantile(SkewT(0, 1, 3, 5), 0.5)

    # The round trip quoted in the documentation of the MATLAB routines (shape 3, 5 d.o.f.).
    d = SkewT(0, 1, 3, 5)
    q = quantile.(d, [0.25, 0.5, 0.75])
    @test cdf.(d, q) ≈ [0.25, 0.5, 0.75] rtol = 1e-13
    @test all(q .> 0)

    # The paper's fitted densities (Table 3, parameters published to one decimal) give back the
    # percentiles they were fitted to (methodology §10.1-10.2), up to that rounding. This pins
    # down the parameterisation: order of the parameters and sign of the shape.
    near(d, probs, target) = all(abs.(quantile.(d, probs) .- target) .<= 0.15)
    oar = [0.10, 0.25, 0.50, 0.75, 0.90]
    @test near(SkewT(2.7, 2.2, -0.5, 3.4), oar, [-1.69, 0.23, 1.84, 3.31, 4.80])   # NY Fed, Dec 2007
    @test near(SkewT(2.5, 1.3, -0.3, 3.0), oar, [-0.03, 1.14, 2.12, 3.03, 4.01])   # NY Fed, Dec 2018
    @test near(SkewT(2.1, 1.1, 0.5, 50.0), [0.05, 0.15, 0.50, 0.85, 0.95], [0.7, 1.3, 2.5, 3.6, 4.3])
    @test near(SkewT(1.3, 1.1, 0.0, 50.0), [0.15, 0.50, 0.85], [0.1, 1.3, 2.5])    # baseline, Dec 2007
    @test near(SkewT(1.2, 1.9, 2.1, 50.0), [0.15, 0.50, 0.85], [1.2, 2.4, 3.9])    # baseline, Dec 2018
    @test !near(SkewT(2.7, 2.2, 0.5, 3.4), oar, [-1.69, 0.23, 1.84, 3.31, 4.80])   # wrong sign of the shape

    # The solver recovers when the bracket it is given does not contain the root (the bracket
    # comes from library Student-t quantiles, which can be off at extreme probabilities).
    S = ScenarioSynthesis
    for (α, ν, p) in ((3.0, 5.0, 0.3), (-0.5, 3.4, 0.02), (1.0, Inf, 0.45))
        exact = S._std_quantile(p, α, ν)
        @test S._solve_quantile(log(p), α, ν, exact + 2.0, exact + 3.0) ≈ exact rtol = 1e-11
        @test S._solve_quantile(log(p), α, ν, exact - 9.0, exact - 0.5) ≈ exact rtol = 1e-11
    end

    # Near the probability of the location: the quantile stopped at the edge of the flat stretch
    # of the distribution function (2.05e-8 for 2.7e-10 at F(0) + 1e-10).
    for (α, ν) in CASES
        d0 = SkewT(0, 1, α, ν)
        F0, f0 = cdf(d0, 0.0), pdf(d0, 0.0)
        for δ in (-1e-10, 1e-10)
            p = F0 + δ
            @test quantile(d0, p) ≈ (p - F0) / f0 rtol = 1e-6
        end
    end
    # The median of a shape of 1e-8: P(Z ≤ 0) is 1/2 − atan(α)/π, and the density there t_ν(0).
    @test median(SkewT(0, 1, 1e-8, 50)) ≈ atan(1e-8) / π / pdf(TDist(50), 0) rtol = 1e-6

    @test_throws DomainError quantile(d, -0.1)
    @test_throws DomainError quantile(d, 1.1)
    @test_throws DomainError quantile(d, NaN)
    @test_throws DomainError cquantile(d, 2)

    # A probability of a higher precision is converted to the type of the computation after the
    # tail nearer to it is formed: one that converts to 0 has an infinite quantile. Tested
    # before, BigFloat("1e-400") went on as 0, with a logarithm of -Inf, and the search ended at
    # -1.3e154, the edge of the normal's distribution function; the tail above 1 - 1e-20, formed
    # after the conversion, was 0, and its quantile 1.3e154 too.
    n = SkewT(0.0, 1.0, 0.0, Inf)
    tiny = BigFloat("1e-400")
    @test quantile(n, tiny) == -Inf && quantile(n, 1 - tiny) == Inf
    @test cquantile(n, tiny) == Inf && cquantile(n, 1 - tiny) == -Inf
    @test quantile(n, 1 - BigFloat("1e-20")) ≈ cquantile(n, 1e-20) rtol = 1e-14
    @test cquantile(n, 1 - BigFloat("1e-20")) ≈ quantile(n, 1e-20) rtol = 1e-14
    @test quantile(SkewT(0.0, 1.0, 2.0, 5.0), tiny) == -Inf
    @test quantile(SkewT(0.0, 1.0, 2.0, 5.0), 1 - BigFloat("1e-20")) ≈ cquantile(SkewT(0.0, 1.0, 2.0, 5.0), 1e-20) rtol = 1e-12
end

@testitem "SkewT: very many degrees of freedom" tags = [:skewt] setup = [SkewTSetup] begin
    # Where 1/ν, z²/ν and (αz)²/ν are below the rounding error, the skew-t is the skew-normal to
    # the last digit, and is computed as such. Computed as a skew-t, ν / z² overflowed for small z:
    # the argument of the skewing factor and the parameter c of the tail integral were 0. With
    # ν = 1e308 and α = 5 the density at 0.5 was about half what it is, P(Z ≤ -0.5) 0.055 for
    # 2.7e-4, and the quantile at 0.1 was 0.284 for 0.081.
    normal = SkewT(0.0, 1.0, 5.0, Inf)
    for ν in (1e20, 1e300, 1e308, floatmax(Float64))
        d = SkewT(0.0, 1.0, 5.0, ν)
        for z in (-8.0, -0.5, -1e-5, 1e-5, 0.5, 3.0)
            @test logpdf(d, z) ≈ logpdf(normal, z) rtol = 1e-14
            @test logcdf(d, z) ≈ logcdf(normal, z) rtol = 1e-14
        end
        @test quantile(d, 0.1) ≈ quantile(normal, 0.1) rtol = 1e-12
    end
    @test logpdf(SkewT(0.0f0, 1.0f0, 5.0f0, 1.0f38), 0.5f0) ≈ logpdf(SkewT(0.0f0, 1.0f0, 5.0f0, Inf32), 0.5f0) rtol = 1e-6
    # Short of the limit the Student-t terms are kept, and meet the normal ones.
    for z in (-2.0, 0.5)
        @test logpdf(SkewT(0.0, 1.0, 5.0, 1e16), z) ≈ logpdf(normal, z) rtol = 1e-13
        @test logcdf(SkewT(0.0, 1.0, 5.0, 1e16), z) ≈ logcdf(normal, z) rtol = 1e-13
    end
    # The argument of the skewing factor where ν / z² overflows and the limit does not hold.
    @test ScenarioSynthesis._tilt_argument(1e-160, 5.0, 4.0) ≈ 5e-160 * sqrt(1.25) rtol = 1e-15
end

@testitem "SkewT: moments" tags = [:skewt] setup = [SkewTSetup] begin
    # Cumulants κ₁..κ₄ quoted in the documentation of the MATLAB routines (four decimals).
    cumulants(d) = (m = mean(d); v = var(d); [m, v, skewness(d) * v^1.5, kurtosis(d) * v^2])
    matches(d, ref) = all(abs.(cumulants(d) .- ref) .<= 5e-5)        # each to four decimals
    @test matches(SkewT(10, 2, -8, 5.2), [8.1310, 3.0070, -12.2242, 144.2662])
    @test matches(SkewT(0, 1, 0, 5), [0, 1.6667, 0, 16.6667])
    @test matches(SkewT(0, 1, 3, 5), [0.9003, 0.8561, 1.6846, 11.9140])
    @test matches(SkewT(0, 1, 9, 5), [0.9432, 0.7770, 1.7070, 11.8093])

    # Against numerical integration of the density.
    for d in (SkewT(1.0, 2.0, -3.0, 12.0), SkewT(-0.5, 0.7, 1.5, 9.0), SkewT(0.3, 1.2, -2.0))
        mom(k, c) = quadgk(x -> (x - c)^k * pdf(d, x), -Inf, location(d), Inf; rtol = 1e-11)[1]
        m = mom(1, 0.0)
        v = mom(2, m)
        @test mean(d) ≈ m rtol = 1e-9
        @test var(d) ≈ v rtol = 1e-9
        @test std(d) ≈ sqrt(v) rtol = 1e-9
        @test skewness(d) ≈ mom(3, m) / v^1.5 rtol = 1e-8
        @test kurtosis(d) ≈ mom(4, m) / v^2 - 3 rtol = 1e-8
    end

    # α = 0 reduces to the Student-t, ν = Inf to the skew-normal.
    t = SkewT(0, 1, 0, 9)
    @test mean(t) == 0 && skewness(t) == 0
    @test var(t) ≈ var(TDist(9)) && kurtosis(t) ≈ kurtosis(TDist(9))
    δ = 2 / sqrt(5)
    μ = δ * sqrt(2 / π)
    sn = SkewT(0, 1, 2)
    @test mean(sn) ≈ μ
    @test var(sn) ≈ 1 - μ^2
    @test skewness(sn) ≈ (4 - π) / 2 * μ^3 / (1 - μ^2)^1.5
    @test kurtosis(sn) ≈ 2 * (π - 3) * μ^4 / (1 - μ^2)^2

    # Moments that do not exist, with the conventions of TDist.
    @test isnan(mean(SkewT(0, 1, 1, 1))) && isfinite(mean(SkewT(0, 1, 1, 1.01)))
    @test isnan(var(SkewT(0, 1, 1, 1))) && var(SkewT(0, 1, 1, 2)) == Inf
    @test isnan(skewness(SkewT(0, 1, 1, 3))) && isfinite(skewness(SkewT(0, 1, 1, 3.01)))
    @test isnan(kurtosis(SkewT(0, 1, 1, 2))) && kurtosis(SkewT(0, 1, 1, 4)) == Inf
    @test var(TDist(1.5)) == var(SkewT(0, 1, 0, 1.5)) && isnan(var(TDist(1.0)))

    # Large ν, towards the skew-normal, about 1/ν away. The constant b_ν was a difference of
    # log-gamma values: at ν = 1e15 the mean was 1.42 for 0.564, the variance -1.02.
    for ν in (1e6, 1e10, 1e12, 1e15)
        @test mean(SkewT(0, 1, 1, ν)) ≈ mean(SkewT(0, 1, 1)) rtol = 1 / ν + 1e-14
        @test var(SkewT(0, 1, 1, ν)) ≈ var(SkewT(0, 1, 1)) rtol = 4 / ν + 1e-14
        @test skewness(SkewT(0, 1, 1, ν)) ≈ skewness(SkewT(0, 1, 1)) rtol = 20 / ν + 1e-12
    end
    # Up to the largest finite ν, the kurtosis too: from √floatmax on, ν² and (ν - 2)(ν - 4)
    # overflowed and the kurtosis was NaN (1.3e154 in Float64, 1.8e19 in Float32).
    for ν in (1e15, 1e155, 1e300, floatmax(Float64))
        @test kurtosis(SkewT(0.0, 1.0, 3.0, ν)) ≈ kurtosis(SkewT(0.0, 1.0, 3.0, Inf)) rtol = 1e-12
        @test abs(kurtosis(SkewT(0.0, 1.0, 0.0, ν))) < 1e-14
    end
    @test kurtosis(SkewT(0.0, 1.0, 9.0, 1e6)) ≈ kurtosis(SkewT(0.0, 1.0, 9.0)) rtol = 1e-4
    # In Float32 the kurtosis is a difference of terms near 3 and loses some of its digits.
    for ν in (1.0f20, 1.0f30, floatmax(Float32))
        k = kurtosis(SkewT(0.0f0, 1.0f0, 3.0f0, ν))
        @test k isa Float32
        @test k ≈ kurtosis(SkewT(0.0, 1.0, 3.0, Inf)) rtol = 1e-4
    end
end

@testitem "SkewT: sampling" tags = [:skewt] setup = [SkewTSetup] begin
    using StableRNGs
    n = 200_000
    for (ξ, ω, α, ν) in ((2.7, 2.2, -0.5, 3.4), (1.2, 1.9, 2.1, 50.0), (0.0, 1.0, 3.0, Inf),
                         (-1.0, 0.5, -6.0, 8.0))
        d = SkewT(ξ, ω, α, ν)
        x = rand(StableRNG(20250509), d, n)
        @test eltype(x) == Float64 && all(isfinite, x)
        # Empirical c.d.f. within five binomial standard errors at several quantiles.
        for p in (0.02, 0.15, 0.5, 0.85, 0.98)
            q = quantile(d, p)
            @test abs(count(<=(q), x) / n - p) < 5 * sqrt(p * (1 - p) / n)
        end
        if ν > 4
            @test mean(x) ≈ mean(d) atol = 5 * std(d) / sqrt(n)
            @test var(x) ≈ var(d) rtol = 0.03
        end
    end
    # Reproducible, scalar and array draws agree in type.
    d = SkewT(2.7, 2.2, -0.5, 3.4)
    @test rand(StableRNG(1), d, 5) == rand(StableRNG(1), d, 5)
    @test rand(StableRNG(1), d) isa Float64
    @test rand(StableRNG(1), SkewT(0.0f0, 1.0f0, 1.0f0, 5.0f0)) isa Float32
end

@testitem "SkewT: Float32 and BigFloat parameters" tags = [:skewt, :shift, :copula] setup = [SkewTSetup] begin
    using StableRNGs
    to64(d) = SkewT(Float64.(params(d))...)

    # Float32 parameters stay Float32, also when ν is left out.
    @test SkewT(0.0f0, 1.0f0, 1.0f0) isa SkewT{Float32}
    @test dof(SkewT(0.0f0, 1.0f0, 1.0f0)) === Inf32

    # At Float32 points and probabilities the results are Float32 (the distribution function and
    # the quantiles are computed in Float64 and rounded: the next item). Quantiles failed for
    # every Float32 skew-t, and the mass below the location came out as a Float64 for α ≤ 0.
    for (α, ν) in ((1.0f0, 5.0f0), (0.0f0, 5.0f0), (-2.0f0, Inf32), (-0.5f0, 3.4f0))
        d = SkewT(0.4f0, 1.3f0, α, ν)
        for p in (1.0f-6, 0.01f0, 0.3f0, 0.5f0, 0.85f0, 0.999f0)
            x = quantile(d, p)
            @test x isa Float32
            # Round trip on the smaller tail (1 - p is exact in Float32 for p ≥ 1/2).
            @test (p <= 0.5f0 ? cdf(d, x) : ccdf(d, x)) ≈ min(p, 1 - p) rtol = 1e-4
            @test abs(x - quantile(to64(d), Float64(p))) <= 1e-5 * (1 + abs(x))
            # (1 − p is not representable accurately enough for p = 1e-6.)
            p >= 0.01f0 && @test cquantile(d, 1 - p) ≈ x rtol = 1e-4
        end
        @test median(d) isa Float32
        @test median(d) ≈ median(to64(d)) rtol = 1e-5
        @test cdf(d, 0.4f0) isa Float32 && logcdf(d, 0.4f0) isa Float32
        @test cdf(d, 0.4f0) ≈ 1 / 2 - atan(α) / π rtol = 1e-6
    end

    # At Float64 points and probabilities they are computed in Float64, as for Normal: the
    # distribution with these parameters, to the accuracy of Float64. It returned Float32 before.
    d = SkewT(2.7f0, 2.2f0, -0.5f0, 3.4f0)
    d64 = to64(d)
    for x in (-30.0, -1.0, 2.7, 4.0, 1.0e6)
        @test cdf(d, x) === cdf(d64, x)
        @test ccdf(d, x) === ccdf(d64, x)
        @test logcdf(d, x) === logcdf(d64, x)
        @test logccdf(d, x) === logccdf(d64, x)
        @test logpdf(d, x) === logpdf(d64, x)
        @test pdf(d, x) === pdf(d64, x)
    end
    for p in (1.0e-9, 0.15, 0.5, 0.9)
        @test quantile(d, p) === quantile(d64, p)
        @test cquantile(d, p) === cquantile(d64, p)
    end
    @test (quantile(d, 0.0), cquantile(d, 0.0)) === (-Inf, Inf)
    # An integer point keeps the type of the parameters, as for Normal.
    @test cdf(d, 1) isa Float32 && cdf(d64, 1) === cdf(d64, 1.0)

    # What goes through the quantile: the shift of a skewed skew-t, and draws from a copula with
    # a Float32 marginal (both failed).
    @test location_shift(d, 1.0) === location_shift(d64, 1.0)
    other = SkewT(1.0, 1.0, 0.0, 10.0)
    @test rand(StableRNG(3), GaussianCopulaDistribution([d, other], 0.4), 5) ==
          rand(StableRNG(3), GaussianCopulaDistribution([d64, other], 0.4), 5)

    # BigFloat: the distribution function, the density, the moments and draws work, and with
    # ν = Inf every function of the distribution; the quantiles of a finite ν need the Student-t
    # quantile function, which StatsFuns 2 has only for Float32 and Float64 (the docstring says
    # so). StatsFuns 1, which the bounds allow, has it in Float64 through Rmath, and the quantile
    # is then found in BigFloat. The density takes the Student-t c.d.f. from the skew-t's own with α = 0. The
    # distribution function is computed to the same relative tolerance, 1e-13, whatever the type.
    b = SkewT(big(0.4), big(1.3), big(1.0), big(5.0))
    @test cdf(b, big(0.5)) isa BigFloat
    @test cdf(b, big(0.5)) ≈ cdf(SkewT(0.4, 1.3, 1.0, 5.0), 0.5) rtol = 1e-12
    for x in (-3.0, 0.4, 0.400001, 2.0)
        @test pdf(b, big(x)) isa BigFloat
        @test pdf(b, big(x)) ≈ pdf(SkewT(0.4, 1.3, 1.0, 5.0), x) rtol = 1e-12
    end
    q = try quantile(b, big(0.3)) catch problem; problem end
    @test q isa MethodError || (q isa BigFloat && abs(cdf(b, q) - big(0.3)) < 1e-40)
    @test mean(b) isa BigFloat && rand(StableRNG(1), b) isa BigFloat
    n = SkewT(big(0.4), big(1.3), big(1.0))
    @test n isa SkewT{BigFloat}
    @test pdf(n, big(0.5)) ≈ pdf(SkewT(0.4, 1.3, 1.0), 0.5) rtol = 1e-12
    @test quantile(n, big(0.3)) ≈ quantile(SkewT(0.4, 1.3, 1.0), 0.3) rtol = 1e-10
    # The docstring says what a BigFloat skew-normal does beyond its own functions: it can be
    # shifted, but not tilted, so a synthesis can have it as baseline only with shifted
    # scenarios and no backstop (a tilt). Change the two together.
    @test location_shift(n, 1.0) isa SkewT{BigFloat}
    @test_throws MethodError tilt(n, 0.5 => 1.0)
end

@testitem "SkewT: Float32 points, the distribution function and quantiles in Float64" tags = [:skewt] setup = [SkewTSetup] begin
    # In Float32 the integral of the distribution function had a tolerance of 1.2e-5, which
    # QuadGK met after its first 15 nodes with an error estimate a hundred times too small: near
    # the location of a skewed skew-t the probability was off by up to 7e-3 in relative terms
    # (1e-5 for the normal itself), and far out the integrand underflowed, so that a log
    # probability of -105 came out -Inf. The quantile, solved in Float32, had these errors, and
    # stopped 1.2e-5 (1 + |z|) short of a root on the end of its bracket (α = -30, ν = 3.4,
    # p = 0.0015). Both are now computed in Float64 and rounded once: with ξ = 0 and ω = 1,
    # where the point is the standardised point, they are the Float64 values rounded, to the bit.
    for (α, ν) in ((3.0f0, Inf32), (10.0f0, 10.0f0), (-20.0f0, 10.0f0), (3.0f0, 3.4f0),
                   (0.0f0, Inf32), (-30.0f0, 3.4f0), (30.0f0, 50.0f0), (1.0f0, 1.0f0))
        e32 = SkewT(0.0f0, 1.0f0, α, ν)
        e64 = SkewT(0.0, 1.0, Float64(α), Float64(ν))
        for x in Float32.(-1:0.125:1.5)
            @test cdf(e32, x) === Float32(cdf(e64, Float64(x)))
            @test ccdf(e32, x) === Float32(ccdf(e64, Float64(x)))
            @test logcdf(e32, x) === Float32(logcdf(e64, Float64(x)))
            @test logccdf(e32, x) === Float32(logccdf(e64, Float64(x)))
        end
        for p in (1.0f-30, 0.0015f0, 0.13f0, 0.5f0, 0.941f0)
            @test quantile(e32, p) === Float32(quantile(e64, Float64(p)))
            @test cquantile(e32, p) === Float32(cquantile(e64, Float64(p)))
        end
    end
    # A log probability below the smallest Float32 (-105.4) was -Inf.
    far32 = SkewT(0.0f0, 1.0f0, -30.0f0, 50.0f0)
    far64 = SkewT(0.0, 1.0, -30.0, 50.0)
    @test logccdf(far32, 1.62f0) === Float32(logccdf(far64, Float64(1.62f0)))
    @test isfinite(logccdf(far32, 1.62f0))

    # Other location and scale: z = (x − ξ)/ω is rounded to Float32 first. Near the location
    # that moves the smaller tail by less than 5e-7 in relative terms; at x = 0.5 it was 7e-3
    # off.
    for x in Float32.(-1:0.1:2)
        g32 = SkewT(0.4f0, 1.3f0, 3.0f0, Inf32)
        g64 = SkewT(Float64(0.4f0), Float64(1.3f0), 3.0, Inf)
        small = min(cdf(g64, Float64(x)), ccdf(g64, Float64(x)))
        small32 = cdf(g64, Float64(x)) <= 0.5 ? cdf(g32, x) : ccdf(g32, x)
        @test abs(small32 - small) <= 2.0e-6 * small
    end
end

@testitem "SkewT: points of a type other than Float32 and Float64" tags = [:skewt] setup = [SkewTSetup] begin
    # Float64 parameters at a BigFloat or Rational{BigInt} point compute in Float64, from
    # (x − ξ)/ω rounded to it; at these points that gives the value at the rounded point, to the
    # bit. Widened to BigFloat, they reached Student-t functions that StatsFuns has only
    # for Float32 and Float64: the density and the quantiles threw a MethodError, and the
    # distribution function ran a BigFloat quadrature (1.5 ms against 4 µs) for no accuracy.
    d = SkewT(2.7, 2.2, -0.5, 3.4)
    n = SkewT(0.5, 2.0, 1.0)            # the skew-normal: it worked, in BigFloat
    for e in (d, n), x in (big(1.0), big(-30.0), big(1) // 3)
        for f in (pdf, logpdf, cdf, ccdf, logcdf, logccdf)
            @test f(e, x) === f(e, Float64(x))
        end
    end
    for e in (d, n), p in (big(0.3), big(1) // 3, big(1.0e-9))
        @test quantile(e, p) === quantile(e, Float64(p))
        @test cquantile(e, p) === cquantile(e, Float64(p))
    end
    @test @inferred(pdf(d, big(1.0))) isa Float64
    @test @inferred(cdf(d, big(1) // 3)) isa Float64
    @test @inferred(quantile(d, big(0.3))) isa Float64

    # What is built on a SkewT and passes such a point on: a tilt, a mixture, a truncation and a
    # quadrature with BigFloat ends (all threw).
    t = tilt(d, 0.5 => 1.0)
    @test pdf(t, big(1.0)) === pdf(t, 1.0)
    @test cdf(t, big(1.0)) === cdf(t, 1.0)
    @test quantile(t, big(0.3)) === quantile(t, 0.3)
    @test pdf(MixtureModel([d, d]), big(1.0)) ≈ pdf(d, 1.0) rtol = 1e-15
    @test quantile(truncated(d, big(0.0), Inf), 0.5) ≈ quantile(truncated(d, 0.0, Inf), 0.5) rtol = 1e-12
    @test quadgk(x -> pdf(d, x), big(-Inf), big(Inf); rtol = 1e-10)[1] ≈ 1 rtol = 1e-9

    # Float32 parameters keep Float32 there, as at a Float32 point.
    d32 = SkewT(2.7f0, 2.2f0, -0.5f0, 3.4f0)
    @test pdf(d32, big(1.0)) isa Float32
    @test pdf(d32, big(1.0)) ≈ pdf(d32, 1.0f0) rtol = 1e-6
    @test quantile(d32, big(0.3)) isa Float32
    @test quantile(d32, big(0.3)) ≈ quantile(d32, 0.3f0) rtol = 1e-6
end

@testitem "SkewT: quantiles where the Student-t bracket overflows" tags = [:skewt] setup = [SkewTSetup] begin
    # The lower end of the bracket, T_ν⁻¹(p/2) from StatsFuns, is -Inf in Float32 from about
    # p = 1e-20 for ν = 1, though the root is finite, and in Float64 at the smallest p, where p/2
    # underflows. The quantile came out -Inf: an iteration cannot leave it.
    cauchy(p) = -cot(π * big(p))        # quantile of the standard Cauchy, α = 0 and ν = 1
    c32 = SkewT(0.0f0, 1.0f0, 0.0f0, 1.0f0)
    for p in (1.0f-20, 1.0f-30, 1.0f-38)
        @test quantile(c32, p) ≈ cauchy(p) rtol = 1e-5
        @test cquantile(c32, p) ≈ -cauchy(p) rtol = 1e-5
    end
    for (α, ν, p) in ((3.0f0, 1.0f0, 1.0f-20), (3.0f0, 1.5f0, 1.0f-30), (-30.0f0, 1.0f0, 1.0f-38))
        x = quantile(SkewT(0.4f0, 1.3f0, α, ν), p)
        @test x isa Float32
        @test x ≈ quantile(SkewT(0.4, 1.3, Float64(α), Float64(ν)), Float64(p)) rtol = 1e-5
    end
    # A root beyond the largest Float32 is ∓Inf32, as it was.
    @test quantile(c32, 1.0f-44) === -Inf32
    @test cquantile(c32, 1.0f-44) === Inf32

    # Float64 at the smallest probability, where every ν gave -Inf, and roots near the largest
    # number, where the widened bracket or its midpoint overflowed.
    tiny = nextfloat(0.0)
    for (α, ν) in ((0.0, 3.4), (3.0, 3.4), (-3.0, 2.0), (0.0, 50.0), (2.0, Inf))
        d = SkewT(0.0, 1.0, α, ν)
        @test logcdf(d, quantile(d, tiny)) ≈ log(tiny) rtol = 1e-12
    end
    c = SkewT(0.0, 1.0, 0.0, 1.0)
    @test quantile(c, tiny) === -Inf     # the root, -6e322, is beyond the largest Float64
    for p in (3.5e-309, 2.0e-309)
        @test quantile(c, p) ≈ cauchy(p) rtol = 1e-12
    end

    # For ν < 1, z²/ν overflows before z²: log F was -Inf there, and the quantile for p = 1e-100
    # stuck at -9.5e153 for every α. For α = 0 the tail of the Student-t gives the root, -1e199:
    # T_ν(t) ≈ c |t|^(-ν) / ν with c = Γ((ν+1)/2) ν^((ν+1)/2) / (√(νπ) Γ(ν/2)).
    for α in (-3.0, 0.0, 3.0)
        d = SkewT(0.0, 1.0, α, 0.5)
        @test logcdf(d, quantile(d, 1.0e-100)) ≈ log(1.0e-100) rtol = 1e-12
    end
    c_half = 1.2254167024651776 * 0.5^0.75 / (sqrt(0.5 * π) * 3.6256099082219083)   # Γ(3/4), Γ(1/4)
    @test quantile(SkewT(0.0, 1.0, 0.0, 0.5), 1.0e-100) ≈ -(c_half / (0.5 * 1.0e-100))^2 rtol = 1e-10
end

@testitem "SkewT: location and scale changes" tags = [:skewt] setup = [SkewTSetup] begin
    d = SkewT(1.25, 1.5, 2.0, 50.0)
    @test d + 0.5 === SkewT(1.75, 1.5, 2.0, 50.0)
    @test 0.5 + d === d + 0.5
    @test d - 0.5 === SkewT(0.75, 1.5, 2.0, 50.0)
    @test 2 * d === SkewT(2.5, 3.0, 2.0, 50.0)
    @test d * 2 === 2 * d
    @test d / 2 === SkewT(0.625, 0.75, 2.0, 50.0)
    @test -d === SkewT(-1.25, 1.5, -2.0, 50.0)
    @test -2 * d === SkewT(-2.5, 3.0, -2.0, 50.0)
    @test_throws ArgumentError 0 * d

    # The transformed distribution is the distribution of the transformed variable.
    for x in (-3.0, 0.5, 2.0, 6.0)
        @test cdf(d + 0.5, x) ≈ cdf(d, x - 0.5) rtol = 1e-13
        @test cdf(3 * d, x) ≈ cdf(d, x / 3) rtol = 1e-13
        @test cdf(-d, x) ≈ ccdf(d, -x) rtol = 1e-13
        @test pdf(-2 * d, x) ≈ pdf(d, -x / 2) / 2 rtol = 1e-13
    end
    # A shift moves every quantile by the same amount.
    @test quantile(d + 1.5, 0.15) ≈ quantile(d, 0.15) + 1.5 rtol = 1e-12
end
