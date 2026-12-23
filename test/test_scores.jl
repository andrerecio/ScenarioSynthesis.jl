#! format: off
# Entropic tilting on general scores, and redundant scenarios: docs/method/methodology.md §6.2–6.4.

@testsnippet ScoresSetup begin
    using Distributions
    using QuadGK

    # December 2007 baseline, from the closed form (5.7).
    BASELINE = SkewT(1.3, 1.2 / quantile(TDist(50), 0.85), 0.0, 50.0)

    within(a, b, tol) = size(a) == size(b) && all(abs.(a .- b) .<= tol)
end

@testitem "Tilting on scores: cases with a known answer" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # A mean on a normal baseline is a shift of its location; τ = δ / σ², ESS = exp(-δ² / σ²).
    shifted = tilt(Normal(1.3, 1.1), identity => 0.5)
    known = Normal(0.5, 1.1)
    @test shifted isa ScoreTilt && shifted.baseline === Normal(1.3, 1.1) && shifted.targets == [0.5]
    @test shifted.tilting ≈ [-0.8 / 1.1^2] rtol = 1e-10
    @test within([pdf(shifted, y) for y in -4:0.5:5], [pdf(known, y) for y in -4:0.5:5], 1e-12)
    @test within([cdf(shifted, y) for y in -4:0.5:5], [cdf(known, y) for y in -4:0.5:5], 1e-12)
    @test within([quantile(shifted, u) for u in 0.05:0.05:0.95], [quantile(known, u) for u in 0.05:0.05:0.95], 1e-9)
    @test tilting_ess(shifted) ≈ exp(-0.8^2 / 1.1^2) rtol = 1e-9
    # Far tails keep their relative accuracy from either end.
    @test cdf(shifted, -6.0) ≈ cdf(known, -6.0) rtol = 1e-8
    @test ccdf(shifted, 8.0) ≈ ccdf(known, 8.0) rtol = 1e-8
    @test quantile(shifted, 1e-9) ≈ quantile(known, 1e-9) atol = 1e-8
    @test cquantile(shifted, 1e-11) ≈ cquantile(known, 1e-11) atol = 1e-8

    # Mean and second moment: the normal distribution with those moments.
    both = tilt(Normal(), (identity, abs2) => (0.3, 0.09 + 0.25))
    @test both.tilting ≈ [0.3 / 0.25, 0.5 - 0.5 / 0.25] rtol = 1e-9
    @test within([quantile(both, u) for u in 0.1:0.1:0.9], [quantile(Normal(0.3, 0.5), u) for u in 0.1:0.1:0.9], 1e-9)
    # Also when the tilt is a hundred times narrower than the baseline.
    narrow = tilt(Normal(), [identity, abs2] => [0.3, 0.09 + 1e-4])
    @test quantile(narrow, 0.975) ≈ quantile(Normal(0.3, 0.01), 0.975) atol = 1e-9
    # Or thirty standard deviations away from it.
    far = tilt(Normal(), identity => 30.0)
    @test median(far) ≈ 30 atol = 1e-8
    @test quantile(far, 0.975) ≈ 30 + quantile(Normal(), 0.975) atol = 1e-8

    # A gamma baseline keeps its shape; the search has to stay where the integral exists (τ < 1/θ).
    gamma = tilt(Gamma(3.0, 0.4), identity => 1.5)
    @test gamma.tilting ≈ [1 / 0.4 - 1 / 0.5] rtol = 1e-9
    @test within([cdf(gamma, y) for y in 0.2:0.4:4], [cdf(Gamma(3.0, 0.5), y) for y in 0.2:0.4:4], 1e-11)
    @test tilting_ess(gamma) ≈ ess(Gamma(3.0, 0.4), Gamma(3.0, 0.5)) rtol = 1e-8
    @test minimum(gamma) == 0 && cdf(gamma, -1.0) == 0 && pdf(gamma, -1.0) == 0 && !insupport(gamma, -1.0)
    # Laplace: mean 2τ / (1 - τ²) for |τ| < 1, and the first Newton step lands outside.
    laplace = tilt(Laplace(0, 1), identity => 3.0)
    @test laplace.tilting ≈ [(sqrt(10) - 1) / 3] rtol = 1e-9
    @test quadgk(y -> y * pdf(laplace, y), -Inf, 0, Inf)[1] ≈ 3 atol = 1e-8
    # Its ESS is zero: the square of the tilted density over the baseline's cannot be integrated.
    @test tilting_ess(laplace) == 0
    mild = tilt(Laplace(0, 1), identity => 0.5)
    @test tilting_ess(mild) ≈ ess(Laplace(0, 1), mild) rtol = 1e-7

    # Targets the baseline already meets: nothing to do.
    same = tilt(Normal(1.3, 1.1), identity => 1.3)
    @test same.tilting == [0.0]
    @test tilting_ess(same) ≈ 1 atol = 1e-12
end

@testitem "Tilting on scores: indicators give the tilt on percentiles" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # One region: the closed form (6.6)–(6.7), whether or not the jump is pointed out.
    exact = tilt(BASELINE, 0.5 => -0.35)
    below = cdf(BASELINE, -0.35)
    for d in (tilt(BASELINE, (y -> y <= -0.35) => 0.5), tilt(BASELINE, (y -> y <= -0.35) => 0.5; breakpoints = [-0.35]))
        @test d.tilting ≈ [log((1 - below) / below)] rtol = 1e-9
        @test tilting_ess(d) ≈ tilting_ess(exact) rtol = 1e-9
        @test median(d) ≈ -0.35 atol = 1e-12
        @test within([quantile(d, u) for u in 0.05:0.05:0.95], [quantile(exact, u) for u in 0.05:0.05:0.95], 1e-9)
        @test within([cdf(d, y) for y in -3:0.25:5], [cdf(exact, y) for y in -3:0.25:5], 1e-11)
        @test within([pdf(d, y) for y in -3:0.25:5], [pdf(exact, y) for y in -3:0.25:5], 1e-11)
        @test cquantile(d, 1e-9) ≈ cquantile(exact, 1e-9) atol = 1e-8
        @test any(k -> abs(k + 0.35) < 1e-14, d.knots)
    end

    # Three regions, the scores of the paper's three-percentile case.
    values = [-1.6, -0.35, 0.9]
    exact3 = tilt(BASELINE, [0.15, 0.5, 0.85] => values)
    d3 = tilt(BASELINE, (y -> y <= values[1], y -> values[1] < y <= values[2], y -> values[2] < y <= values[3]) =>
                        (0.15, 0.35, 0.35))
    regions = diff([0.0; cdf.(BASELINE, values); 1.0])
    @test d3.tilting ≈ [log(m * regions[4] / (0.15 * regions[k])) for (k, m) in enumerate((0.15, 0.35, 0.35))] rtol = 1e-8
    @test tilting_ess(d3) ≈ tilting_ess(exact3) rtol = 1e-9
    @test within([quantile(d3, u) for u in 0.05:0.05:0.95], [quantile(exact3, u) for u in 0.05:0.05:0.95], 1e-9)
    @test within(quantile.(d3, [0.15, 0.5, 0.85]), values, 1e-9)

    # A probability rather than a percentile: four chances in five of a contraction.
    recession = tilt(BASELINE, (y -> y < 0) => 0.8)
    @test cdf(recession, 0.0) ≈ 0.8 atol = 1e-12
    @test tilting_ess(recession) ≈ tilting_ess(tilt(BASELINE, 0.8 => 0.0)) rtol = 1e-9
end

@testitem "Tilting on scores: indicators of narrow intervals" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # The tilt on the indicator of (a, b] is the tilt on two percentiles, in closed form.
    function exact_band(baseline, a, b, m)
        P = cdf(baseline, b) - cdf(baseline, a)
        below = cdf(baseline, a) * (1 - m) / (1 - P)
        return tilt(baseline, [below, below + m] => [a, b])
    end

    # Both ends within one eighth of a gap between two knots: neither was found, and the
    # distribution function was wrong by 0.12 and not monotone.
    d = tilt(BASELINE, (y -> 1.62 < y <= 1.72) => 0.15)
    exact = exact_band(BASELINE, 1.62, 1.72, 0.15)
    @test 1.62 in d.knots && 1.72 in d.knots
    ys = 1.0:0.01:3.0
    @test within([cdf(d, y) for y in ys], [cdf(exact, y) for y in ys], 1e-10)
    narrow = tilt(Normal(), (y -> 0.2 < y <= 0.25) => 0.051)
    @test cdf(narrow, quantile(narrow, 0.75)) ≈ 0.75 atol = 1e-10
    band = tilt(Normal(), (y -> 0.3 < y <= 0.35) => 0.0946)
    @test mean(band) ≈ mean(exact_band(Normal(), 0.3, 0.35, 0.0946)) atol = 1e-9
    @test emr(Normal(), band) ≈ emr(Normal(), exact_band(Normal(), 0.3, 0.35, 0.0946)) atol = 1e-9
    # An interval that starts at a knot, the median of the baseline, and ends within one step.
    atknot = tilt(Normal(), (y -> 0.0 < y <= 0.01) => 0.05)
    @test 0.01 in atknot.knots
    @test cdf(atknot, 0.01001) ≈ cdf(exact_band(Normal(), 0.0, 0.01, 0.05), 0.01001) atol = 1e-10

    # Intervals at many places, some narrower than the steps of the search for jumps: the tilt is
    # right, or it is refused with the reason; never wrong without a word.
    for baseline in (Normal(), BASELINE), w in (0.05, 0.02, 0.003), c in range(-1.5, 2.5; length = 17)
        outcome = try
            tilted = tilt(baseline, (y -> c < y <= c + w) => 0.05)
            truth = exact_band(baseline, c, c + w, 0.05)
            points = [collect(range(c - 2, c + w + 2; length = 201)); c - 1e-5; c + 1e-5; c + w - 1e-5; c + w + 1e-5]
            within([cdf(tilted, y) for y in points], [cdf(truth, y) for y in points], 1e-9) ? :right : :wrong
        catch e
            e isa ArgumentError || e isa ErrorException || rethrow()
            :refused
        end
        @test outcome in (:right, :refused)
    end

    # Two jumps of one score in one step that are a staircase, not an interval: the tilt on two
    # percentiles again, with probabilities in the ratios P_k exp(kτ) of the baseline's P_k.
    function exact_stairs(baseline, a, b, m)
        P = [cdf(baseline, a), cdf(baseline, b) - cdf(baseline, a), ccdf(baseline, b)]
        level(τ) = (P[2] * exp(τ) + 2 * P[3] * exp(2τ)) / (P[1] + P[2] * exp(τ) + P[3] * exp(2τ))
        low, high = -50.0, 50.0
        for _ in 1:200
            middle = (low + high) / 2
            level(middle) > m ? (high = middle) : (low = middle)
        end
        q = P .* exp.((0:2) .* low)
        q ./= sum(q)
        return tilt(baseline, [q[1], q[1] + q[2]] => [a, b])
    end
    # The second jump was not found. The jump left between two knots is a single one, so the masses
    # agreed, and the distribution function between the two jumps was wrong by 4e-4 in silence.
    stairs = tilt(BASELINE, (y -> (y > 0.5) + (y > 0.505)) => 0.3)
    @test any(k -> abs(k - 0.505) < 1e-12, stairs.knots)
    @test cdf(stairs, 0.5025) ≈ cdf(exact_stairs(BASELINE, 0.5, 0.505, 0.3), 0.5025) atol = 1e-10
    for baseline in (Normal(), BASELINE), gap in (1e-4, 5e-3), a in range(-1.0, 2.0; length = 7)
        result = try
            stepped = tilt(baseline, (y -> (y > a) + (y > a + gap)) => 0.3)
            reference = exact_stairs(baseline, a, a + gap, 0.3)
            grid = [collect(range(a - 2, a + 2; length = 81)); a - 1e-9; a + gap / 2; a + gap + 1e-9]
            within([cdf(stepped, y) for y in grid], [cdf(reference, y) for y in grid], 1e-9) ? :right : :wrong
        catch e
            e isa ArgumentError || e isa ErrorException || rethrow()
            :refused
        end
        @test result == :right
    end
end

@testitem "Tilting on scores: rounding is not a jump" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # Far out a score that levels off moves by single units in the last place, or not at all:
    # those steps were taken for jumps and made knots (fifteen for tanh on a skew-t baseline with
    # three degrees of freedom, eight of them at one point for one with 2.05).
    jumps(s, knots) = ScenarioSynthesis._jumps(Any[s], knots)
    knots = collect(range(-25.0, 25.0; length = 11))
    logistic(y) = 1 / (1 + exp(-y))
    for s in (tanh, logistic, y -> cdf(Normal(), y), y -> 2 * tanh(y / 3) - 7)
        @test isempty(jumps(s, knots))
    end
    for (baseline, s) in ((SkewT(0.5, 1.0, 2.0, 3.0), tanh), (SkewT(0.0, 1.0, -1.0, 2.05), tanh), (TDist(3), logistic))
        smooth = tilt(baseline, s => 0.6)
        @test isempty(jumps(s, smooth.knots))
    end
    # A jump where the score has levelled off is still one, however small next to the score.
    @test only(unique(jumps(y -> tanh(y) + (y > 17.3), knots))) ≈ 17.3 atol = 1e-14
    @test only(unique(jumps(y -> tanh(y) + 1e-12 * (y > 17.3), knots))) ≈ 17.3 atol = 1e-14
end

@testitem "Tilting on scores: a score quantised by floating point has no jumps" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # Where its argument is quantised, a smooth score moves by a step at every number: log y next
    # to an end at 1, where numbers are 1.1e-16 apart, log(y − 1e5), y − 0.3 between two knots
    # 1e-12 apart. Each step was taken for a jump, the search was repeated next to each jump
    # found, and millions of knots followed: the tilts were refused after seconds, or took minutes.
    lbeta(a, b) = ScenarioSynthesis.loggamma(a) + ScenarioSynthesis.loggamma(b) - ScenarioSynthesis.loggamma(a + b)
    ys = [0.01, 0.1, 0.5, 0.9, 0.99, 1 - 1e-6]
    # The bounds on time are on the work, the second of two identical calls: the first compiles
    # for a new baseline (3–5 s on an M4 with Julia 1.13, 10.1 s for the far gamma on CI's runner
    # with 1.10), the work takes about 0.01 s.
    timed(f) = (value = f(); (value, @elapsed f()))
    # A log tilt of a beta baseline moves its first shape: Beta(0.8, 0.8) to Beta(1.2, 0.8).
    d, elapsed = timed(() -> tilt(Beta(0.8, 0.8), log => meanlogx(Beta(1.2, 0.8))))
    @test elapsed < 10
    @test length(d.knots) <= 30
    @test d.tilting ≈ [0.4] rtol = 1e-9
    @test within([cdf(d, y) for y in ys], [cdf(Beta(1.2, 0.8), y) for y in ys], 1e-10)
    @test tilting_ess(d) ≈ exp(2 * lbeta(1.2, 0.8) - lbeta(0.8, 0.8) - lbeta(1.6, 0.8)) rtol = 1e-8
    arcsine = tilt(Beta(0.5, 0.5), log => meanlogx(Beta(0.75, 0.5)))
    @test length(arcsine.knots) <= 30
    @test arcsine.tilting ≈ [0.25] rtol = 1e-7
    @test within([cdf(arcsine, y) for y in ys], [cdf(Beta(0.75, 0.5), y) for y in ys], 1e-8)
    # y − 1 is the identity moved by a constant, and its tilt the same.
    baseline = Beta(3.0, 0.9)
    moved = tilt(baseline, (y -> y - 1) => mean(baseline) - 1 + 0.01)
    same = tilt(baseline, identity => mean(baseline) + 0.01)
    @test length(moved.knots) == length(same.knots)
    @test moved.tilting ≈ same.tilting rtol = 1e-12
    @test within([cdf(moved, y) for y in ys], [cdf(same, y) for y in ys], 1e-12)
    # A gamma far from 0 tilted on the log of the distance from its end: the shape moves.
    far, elapsed = timed(() -> tilt(1e5 + Gamma(3.0, 0.4), (y -> log(y - 1e5)) => 8 / 3 - 2 * log(2) - Base.MathConstants.eulergamma + log(0.4)))
    @test elapsed < 10
    @test length(far.knots) <= 30
    @test within([cdf(far, 1e5 + x) for x in (0.01, 0.1, 1.0, 3.0)], [cdf(Gamma(2.5, 0.4), x) for x in (0.01, 0.1, 1.0, 3.0)], 1e-10)
    # A smooth score between two breakpoints 1e-12 apart: 4.4 GB and two and a half minutes.
    between, elapsed = timed(() -> tilt(Normal(), (y -> y - 0.3) => 0.0; breakpoints = [0.3, 0.3 + 1e-12]))
    @test elapsed < 10
    @test length(between.knots) <= 30
    @test within([cdf(between, y) for y in -3:0.5:3], [cdf(Normal(0.3, 1.0), y) for y in -3:0.5:3], 1e-10)

    # A score that returns Float32 is a staircase of single-precision units: no jumps either (tens
    # of millions of knots, and two minutes). A jump of a score next to a large value is one.
    knots = collect(range(-6.0, 6.0; length = 13))
    with_jumps(s) = ScenarioSynthesis._find_jumps!(copy(knots), Any[s])
    for s in (y -> Float32(tanh(y)), y -> Float32(y), y -> Float32(cdf(Normal(), y)))
        @test with_jumps(s) == knots
    end
    @test only(setdiff(with_jumps(y -> 2e6 + (y > 0.3)), knots)) ≈ 0.3 atol = 1e-15
    @test only(setdiff(with_jumps(y -> Float32(y > 0.3)), knots)) ≈ 0.3 atol = 1e-15
end

@testitem "Tilting on scores: jumps beyond the baseline's knots, and jumps that crowd" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # The indicator of a tail event: a jump beyond the outermost knot of the baseline, which the
    # tilt's own quantiles then fell on both sides of. The probability next to it was wrong by up
    # to 0.7% (P(y > 7) on a normal), and the target was missed by 7e-6 (P(y > 30) on an
    # exponential). The tilt is the baseline rescaled on each side of the jump.
    for (baseline, c, p, upper) in ((Normal(), 7.0, 1e-6, true), (BASELINE, -9.0, 0.02, false), (Exponential(1.0), 30.0, 0.01, true))
        tailed = tilt(baseline, (upper ? (y -> y > c) : (y -> y < c)) => p)
        P = upper ? ccdf(baseline, c) : cdf(baseline, c)
        @test any(k -> abs(k - c) <= 1e-12 * abs(c), tailed.knots)
        @test (upper ? ccdf(tailed, c) : cdf(tailed, c)) ≈ p rtol = 1e-9
        @test tilting_ess(tailed) ≈ 1 / (p^2 / P + (1 - p)^2 / (1 - P)) rtol = 1e-8
        for δ in (1e-6, 1e-3, 0.1)
            inside, beyond = upper ? (c - δ, c + δ) : (c + δ, c - δ)
            before = log(p + (1 - p) * ((upper ? ccdf(baseline, inside) : cdf(baseline, inside)) - P) / (1 - P))
            @test (upper ? logccdf(tailed, inside) : logcdf(tailed, inside)) ≈ before rtol = 1e-8
            after = log(p) + (upper ? logccdf(baseline, beyond) : logcdf(baseline, beyond)) - log(P)
            @test (upper ? logccdf(tailed, beyond) : logcdf(tailed, beyond)) ≈ after rtol = 1e-8
        end
    end

    # Jumps that crowd towards a point, c + g 2^-i: each pass of the search finds one more. Past
    # its limit the jumps left were not found, and the distribution function was wrong without a
    # word; now the tilt is refused, and given the jumps as breakpoints it is right.
    message(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
    function exact_staircase(baseline, c, m)
        P = diff([0.0; cdf.(baseline, c); 1.0])
        weights(τ) = P .* exp.(τ .* (0:length(c)) .- max(0.0, τ * length(c)))
        level(τ) = sum((0:length(c)) .* weights(τ)) / sum(weights(τ))
        low, high = -50.0, 50.0
        for _ in 1:200
            middle = (low + high) / 2
            level(middle) > m ? (high = middle) : (low = middle)
        end
        q = weights(low) ./ sum(weights(low))
        return tilt(baseline, cumsum(q)[1:(end - 1)] => c)
    end
    staircase(c) = y -> Float64(count(<(y), c))
    eight = sort([0.13 + 0.01 * 2.0^-i for i in 0:7])
    found = tilt(Normal(), staircase(eight) => 2.4)
    @test all(x -> any(k -> abs(k - x) < 1e-12, found.knots), eight)
    points = [eight .- 1e-12; eight .+ 1e-12; collect(-1:0.25:1)]
    @test within([cdf(found, y) for y in points], [cdf(exact_staircase(Normal(), eight, 2.4), y) for y in points], 1e-9)
    twelve = sort([0.13 + 0.01 * 2.0^-i for i in 0:11])
    @test occursin("breakpoints", message(() -> tilt(Normal(), staircase(twelve) => 3.6)))
    given = tilt(Normal(), staircase(twelve) => 3.6; breakpoints = twelve)
    points = [twelve .- 1e-12; twelve .+ 1e-12; collect(-1:0.25:1)]
    @test within([cdf(given, y) for y in points], [cdf(exact_staircase(Normal(), twelve, 3.6), y) for y in points], 1e-9)
    # More than a thousand jumps between the knots: refused at once (it was refused before too,
    # with a wrong reason, and built later in a minute).
    elapsed = @elapsed dense = message(() -> tilt(Normal(), (y -> round(y; digits = 2)) => 0.3))
    @test occursin("breakpoints", dense)
    @test elapsed < 10

    # The indicator of a stretch next to a finite end that the baseline gives 4e-19 (Beta(0.5, 2))
    # or 1e-12 (uniform). The first was refused: as out of reach while the gap up to the end was
    # not searched for its jump, then because the first step, 2.7e16, was not cut (the indicator
    # was 0 at every probe of the step) and the integrals along the way missed their tolerance.
    # The second was refused in 0.3.0 as infinite; once found, its effective sample size left out
    # what lies beyond the jump, which is closer to 1 than the stretch of that integral goes.
    for (baseline, c, m) in ((Beta(0.5, 2.0), 1 - 1e-9, 0.01), (Uniform(), 1 - 1e-12, 0.1))
        tailed = tilt(baseline, (y -> y > c) => m)
        P = ccdf(baseline, c)
        @test only(tailed.tilting) ≈ log(m * (1 - P) / ((1 - m) * P)) rtol = 1e-9
        @test ccdf(tailed, c) ≈ m rtol = 1e-8
        @test cdf(tailed, (1 + c) / 2) ≈ 1 - m * ccdf(baseline, (1 + c) / 2) / P rtol = 1e-8
        @test tilting_ess(tailed) ≈ 1 / (m^2 / P + (1 - m)^2 / (1 - P)) rtol = 1e-8
    end
end

@testitem "Tilting on scores: targets far from the baseline, and tails that fall slowly" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # The indicator of an event, to a probability far from the baseline's: the baseline rescaled on
    # each side of the jump, τ = log(m (1 − P) / ((1 − m) P)). All were refused. From τ = 0 the
    # full Newton step went where the event held all the mass (y > 4 to 0.8: "at the edge"); the
    # variance of the score, one pass about the target, cancelled to a negative number (y < -9 to
    # 0.2: "constant"); a jump beyond the outermost knot was not found (y > 8 to 0.01; also in
    # units of 1e9). The test's own baseline, from 2.5% to 90%, has the closed form of a tilt on
    # percentiles.
    cases = ((Normal(), 4.0, 0.8, true), (Normal(), -9.0, 0.2, false), (Normal(), 8.0, 0.01, true),
             (Normal(0, 1e9), 8e9, 0.01, true), (Normal(), 12.0, 0.3, true), (BASELINE, -1.0, 0.9, false))
    for (baseline, c, m, upper) in cases
        P = upper ? ccdf(baseline, c) : cdf(baseline, c)
        d = tilt(baseline, (upper ? (y -> y > c) : (y -> y < c)) => m)
        @test d.tilting[1] ≈ log(m * (1 - P) / ((1 - m) * P)) rtol = 1e-9
        @test any(k -> abs(k - c) <= 1e-12 * abs(c), d.knots)
        @test (upper ? ccdf(d, c) : cdf(d, c)) ≈ m rtol = 1e-9
        @test tilting_ess(d) ≈ 1 / (m^2 / P + (1 - m)^2 / (1 - P)) rtol = 1e-8
    end
    closed = tilt(BASELINE, 0.9 => -1.0)
    scored = tilt(BASELINE, (y -> y < -1) => 0.9)
    @test within([cdf(scored, y) for y in -3:0.5:4], [cdf(closed, y) for y in -3:0.5:4], 1e-9)

    # Bounded scores on TDist(0.5), whose quantiles of 1e-10, the outermost knots, are near
    # ±1e20. Quadrature in the outcome missed its tolerance on the tails beyond them, and the
    # tilts were refused with "no finite variance".
    halves = tilt(TDist(0.5), (y -> y < 0) => 0.3)
    @test halves.tilting[1] ≈ log(0.3 / 0.7) rtol = 1e-9
    @test cdf(halves, 0.0) ≈ 0.3 rtol = 1e-9
    reference = SkewT(0.0, 1.0, 0.0, 0.5)               # accurate in the far tails, TDist is not
    for y in (-1e30, -1e10, -2.0, 3.0, 1e10, 1e30)
        @test cdf(halves, y) ≈ (y < 0 ? 0.6 * cdf(reference, y) : 0.3 + 1.4 * (cdf(reference, y) - 0.5)) rtol = 1e-8
    end
    smooth = tilt(TDist(0.5), tanh => 0.3)
    side(u, sign) = (y = sign * expm1(u); tanh(y) * pdf(smooth, y) * exp(u))
    @test quadgk(u -> side(u, 1) + side(u, -1), 0, 1, 10, 100, 690; rtol = 1e-12)[1] ≈ 0.3 atol = 1e-9

    # log(1 + y²) on TDist(5) can be tilted for τ < 2.5, where the tilt falls like |y|^(2τ − 6).
    # From τ = 2.22 on it was refused: its tails fall slowly, and quadrature in the outcome missed
    # its tolerance. The target of a given τ, in the logarithm of the distance from 0.
    function target(τ)
        logw(u) = (y = expm1(u); s = isfinite(y^2) ? log1p(y^2) : 2 * log(y); (τ * s + logpdf(TDist(5), y) + u, s))
        Z = quadgk(u -> exp(logw(u)[1]), 0, 1, 10, 100, 700; rtol = 1e-13)[1]
        E = quadgk(u -> ((l, s) = logw(u); s * exp(l)), 0, 1, 10, 100, 700; rtol = 1e-13)[1]
        return E / Z
    end
    for τ in (2.22, 2.3, 2.45)
        logtilt = tilt(TDist(5), (y -> log1p(y^2)) => target(τ))
        @test logtilt.tilting[1] ≈ τ rtol = 1e-8
        @test tilting_ess(logtilt) == 0             # 2τ is beyond 2.5
    end

    # How close to the edge a target may be (methodology §6.3): a score varying under the tilt by
    # less than a millionth of its standard deviation under the baseline is refused. For the
    # indicator of an event of probability 1/2 that is a target below 2.5e-13.
    message(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
    close = tilt(Normal(), (y -> y < 0) => 3e-13)
    @test close.tilting[1] ≈ log(3e-13 / (1 - 3e-13)) rtol = 1e-9
    @test cdf(close, 0.0) ≈ 3e-13 rtol = 1e-8
    @test occursin("too close to it to compute", message(() -> tilt(Normal(), (y -> y < 0) => 1e-13)))
end

@testitem "Tilting on scores: the tilted distribution" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    using StableRNGs

    # A bounded score on the heavy-tailed baseline of the paper.
    d = tilt(BASELINE, tanh => -0.2)
    @test quadgk(y -> tanh(y) * pdf(d, y), -Inf, d.knots..., Inf)[1] ≈ -0.2 atol = 1e-9
    @test quadgk(y -> pdf(d, y), -Inf, d.knots..., Inf)[1] ≈ 1 atol = 1e-10
    @test logpdf(d, 0.4) ≈ logpdf(BASELINE, 0.4) + d.tilting[1] * tanh(0.4) - d.lognorm
    @test tilting_ess(d) ≈ ess(BASELINE, d) rtol = 1e-8
    @test 0 < tilting_ess(d) < 1
    ys = -6:0.4:8
    @test all(cdf(d, y) + ccdf(d, y) ≈ 1 for y in ys)
    @test issorted([cdf(d, y) for y in ys])
    @test within([cdf(d, quantile(d, u)) for u in 0.01:0.07:0.99], collect(0.01:0.07:0.99), 1e-10)
    @test cdf(d, quantile(d, 1e-9)) ≈ 1e-9 rtol = 1e-7
    @test ccdf(d, cquantile(d, 1e-9)) ≈ 1e-9 rtol = 1e-7
    @test logcdf(d, -5.0) ≈ log(cdf(d, -5.0))
    @test logccdf(d, 6.0) ≈ log(ccdf(d, 6.0))
    # Where the probabilities underflow their logarithms must not (methodology §12.4). Far out
    # tanh is ±1, so the tilt is the baseline times a constant there.
    @test cdf(d, -1e9) == 0 && ccdf(d, 1e9) == 0
    @test logcdf(d, -1e9) ≈ logcdf(BASELINE, -1e9) - d.tilting[1] - d.lognorm rtol = 1e-8
    @test logccdf(d, 1e9) ≈ logccdf(BASELINE, 1e9) + d.tilting[1] - d.lognorm rtol = 1e-8
    # A mean tilt of the standard normal is the normal with that mean.
    shifted = tilt(Normal(), identity => 0.5)
    for y in (-2e5, -40.0, -20.0, 3.0)
        @test logcdf(shifted, y) ≈ logcdf(Normal(0.5, 1), y) rtol = 1e-8
        @test logccdf(shifted, -y) ≈ logccdf(Normal(0.5, 1), -y) rtol = 1e-8
    end
    # QuadGK spaces its nodes on an infinite interval a unit of the outcome apart. A tail that
    # falls away faster than that, 2e5 scales out above or ten scales of a narrow baseline here,
    # fell between them all, and the log tail came out −Inf.
    narrow = tilt(Normal(0, 1e-4), identity => 0.5e-4)
    @test logcdf(narrow, -1e-3) ≈ logcdf(Normal(0.5e-4, 1e-4), -1e-3) rtol = 1e-8
    @test logccdf(narrow, 1e-3) ≈ logccdf(Normal(0.5e-4, 1e-4), 1e-3) rtol = 1e-8
    @test (@elapsed logcdf(shifted, -1e4)) < 0.1                 # it used ten million evaluations
    @test quantile(d, 0) == -Inf && quantile(d, 1) == Inf && cquantile(d, 0) == Inf
    @test cdf(d, -Inf) == 0 && cdf(d, Inf) == 1 && isnan(cdf(d, NaN)) && isnan(pdf(d, NaN))
    @test_throws DomainError quantile(d, 1.2)
    @test minimum(d) == -Inf && maximum(d) == Inf && insupport(d, 0.0)
    @test sprint(show, d) == "ScoreTilt($(BASELINE); 1 score, target = -0.2)"
    @test occursin("2 scores, targets = [0.3, 0.34]", sprint(show, tilt(Normal(), (identity, abs2) => (0.3, 0.34))))

    # Draws follow the distribution function.
    draws = sort(rand(StableRNG(11), d, 1500))
    @test maximum(abs.([cdf(d, y) for y in draws] .- (1:1500) ./ 1500)) < 1.63 / sqrt(1500)

    # A kink instead of a jump, and a score with a mean of its own on Student-t tails.
    hinge = tilt(BASELINE, (y -> max(y, 0.0)) => 1.0; breakpoints = [0.0])
    @test quadgk(y -> max(y, 0.0) * pdf(hinge, y), -Inf, 0, Inf)[1] ≈ 1.0 atol = 1e-8
    squashed = tilt(TDist(3), (y -> y / sqrt(1 + y^2)) => 0.4)
    @test quadgk(y -> y / sqrt(1 + y^2) * pdf(squashed, y), -Inf, 0, Inf)[1] ≈ 0.4 atol = 1e-9
    @test tilting_ess(squashed) ≈ ess(TDist(3), squashed) rtol = 1e-8

    # Tilts of tilts.
    inner = tilt(BASELINE, 0.5 => 0.9)
    onjumps = tilt(inner, tanh => 0.3)
    @test quadgk(y -> tanh(y) * pdf(onjumps, y), -Inf, 0.9, Inf)[1] ≈ 0.3 atol = 1e-9
    outer = tilt(onjumps, 0.5 => 0.2)
    @test median(outer) == 0.2
    @test cdf(outer, 0.2) ≈ 0.5

    # In the two evaluators.
    reference = SkewT(2.7, 2.2, -0.5, 3.4)
    step = tilt(BASELINE, (y -> y <= -0.35) => 0.5)
    design = discretize(reference, [BASELINE, d, step, tilt(BASELINE, 0.5 => -0.35)])
    @test within(captured_mass(design), ones(4), 1e-9)
    @test emr(design, 3) ≈ emr(design, 4) atol = 1e-9
    @test ess(design, 3) ≈ ess(design, 4) rtol = 1e-8
    sampled = discretize(reference, [BASELINE, d], MonteCarlo(500; rng = StableRNG(5)))
    w = [exp(logpdf(d, y) - logpdf(reference, y)) for y in sampled.nodes]
    @test sampled.M[:, 2] ≈ w ./ sum(w)
end

@testitem "Tilting on scores: the effective sample size near the edge of its existence" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # A log score on a Student-t baseline with five degrees of freedom: exp(τ log(1 + y²)) p0
    # falls like |y|^(2τ - 6), so the tilt exists for τ < 2.5 and its effective sample size, from
    # ∫ p_j² / p0, for τ < 1.25. Near that edge the integrand falls like a small power of y, on
    # which quadrature in y misses its tolerance; the effective sample size came out 0.
    L(y) = log1p(y^2)
    t5 = TDist(5)
    # Integrals in v = asinh(y), where a power of y is an exponential in v; beyond |v| = 340 what
    # is left is added from the rate of decay.
    function integral(f)
        g(v) = (y = sinh(v); f(y) * cosh(v))
        main = quadgk(g, -340, -20, 0, 20, 340; rtol = 1e-13)[1]
        g(340.0) > 0 || return main
        return main + 2 * g(340.0) * 10 / log(g(330.0) / g(340.0))
    end
    for τ in (1.2, 1.24, 1.3)
        Z = integral(y -> exp(τ * L(y) + logpdf(t5, y)))
        d = tilt(t5, L => integral(y -> L(y) * exp(τ * L(y) + logpdf(t5, y))) / Z)
        @test d.tilting[1] ≈ τ rtol = 1e-9
        if τ < 1.25
            exact = Z^2 / integral(y -> exp(2τ * L(y) + logpdf(t5, y)))
            @test tilting_ess(d) ≈ exact rtol = 1e-8
            @test tilting_ess(d) ≈ ess(t5, d) rtol = 1e-8
        else
            @test tilting_ess(d) == 0
        end
    end
end

@testitem "Tilting on scores: the effective sample size at a finite end of the support" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # A gamma baseline with shape k tilted on log y is the gamma with another shape k′, and
    # ∫ p_j² / p_0 = Γ(k) Γ(2k′ − k) / Γ(k′)²: infinite for k′ ≤ k / 2, from the end at 0, where
    # the integrand grows like y^(2k′ − k − 1). Version 0.3.0 gave 0 there only because a
    # quadrature short of its tolerance gave 0; once it no longer did, the effective sample size
    # was 1 there, or a number between 1e-195 and 5e-4, with no more than a warning.
    γ = Base.MathConstants.eulergamma
    meanlog = Dict(1.0 => -γ, 1.5 => 2 - γ - 2 * log(2), 2.0 => 1 - γ, 2.5 => 8 / 3 - γ - 2 * log(2))  # of Gamma(k′, 1)
    for k′ in (1.0, 1.5)
        @test tilting_ess(tilt(Gamma(3.0, 0.4), log => meanlog[k′] + log(0.4))) == 0
    end
    @test tilting_ess(tilt(Gamma(3.0, 0.4), log => meanlog[2.0] + log(0.4))) ≈ 1 / 2 rtol = 1e-8
    @test tilting_ess(tilt(Gamma(3.0, 0.4), log => meanlog[2.5] + log(0.4))) ≈ 9π / 32 rtol = 1e-8
    @test tilting_ess(tilt(Gamma(3.5, 0.4), log => meanlog[2.0] + log(0.4))) ≈ 8 / (15π) rtol = 1e-8
    # Moved to 1000, where numbers are 1e-13 apart, close to the edge (k′ = 1.55, the integrand
    # grows like y^(-0.9)): the tilt's quantile of 1e-11 is 4e-8 from the end, and the piece
    # below it, integrated in the outcome, had the effective sample size 5% off.
    target = log(0.4) + 0.08
    @test tilting_ess(tilt(1000 + Gamma(3.0, 0.4), (y -> log(y - 1000)) => target)) ≈
          tilting_ess(tilt(Gamma(3.0, 0.4), log => target)) rtol = 1e-5

    # The same at an end at 1: a beta baseline tilted on log(1 − y) is a beta with another second
    # shape b′. For Beta(2, 3), E log(1 − y) = −1/b′ − 1/(b′ + 1) and the effective sample size is
    # 12 (2b′ − 3) (2b′ − 2) / (b′ (b′ + 1))² for b′ > 3/2, 0 below; 0.023 at b′ = 3/2, and 1% off
    # at 1.56. And at 0, on log y, for Beta(3, 2).
    for b′ in (1.2, 1.5)
        @test tilting_ess(tilt(Beta(2.0, 3.0), (y -> log1p(-y)) => -1 / b′ - 1 / (b′ + 1))) == 0
        @test tilting_ess(tilt(Beta(3.0, 2.0), log => -1 / b′ - 1 / (b′ + 1))) == 0
    end
    for b′ in (1.56, 2.4)
        exact = 12 * (2b′ - 3) * (2b′ - 2) / (b′ * (b′ + 1))^2
        @test tilting_ess(tilt(Beta(2.0, 3.0), (y -> log1p(-y)) => -1 / b′ - 1 / (b′ + 1))) ≈ exact rtol = 1e-8
        @test tilting_ess(tilt(Beta(3.0, 2.0), log => -1 / b′ - 1 / (b′ + 1))) ≈ exact rtol = 1e-8
    end

    # ∫ p_j² / p_0 is at least 1. Below that it is an error, not an effective sample size of 1, as
    # an integral that underflowed to 0 was: here with a wrong log normaliser.
    ess_of(τ, lognorm) = ScenarioSynthesis._tilt_ess(Normal(), Any[identity], [τ], lognorm, [-Inf; -6.0:6.0; Inf])
    @test ess_of(0.5, 0.125) ≈ exp(-0.25) rtol = 1e-9
    @test_throws ErrorException ess_of(0.0, 1.0)
    @test_throws ErrorException ess_of(0.0, 1000.0)
end

@testitem "Tilting on scores: a baseline whose density is infinite at an end" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # Beta(1/2, 1/2): the outermost knot is 2.5e-14 below 1, a piece a hundred units in the last
    # place wide. Its eighths were checked against it, QuadGK met the infinite density at 1, and
    # the tilt stopped with a DomainError, on bounded scores too. That piece is now integrated in
    # the logarithm of the distance to 1. In the outcome, where QuadGK's error estimate fails
    # against a density that grows like (1 − y)^(−1/2), its mass came out 3% short, 4e-9.
    arcsine = Beta(0.5, 0.5)
    for (s, m, p, at) in (((y -> y > 0.7), 0.5, 0.5, 0.7), ((y -> y < 0.2), 0.6, 0.6, 0.2))
        for baseline in (arcsine, Arcsine())
            indicator = tilt(baseline, s => m)
            percentile = tilt(baseline, p => at)
            @test tilting_ess(indicator) ≈ tilting_ess(percentile) rtol = 1e-8
            @test within([cdf(indicator, x) for x in 0.05:0.05:0.95], [cdf(percentile, x) for x in 0.05:0.05:0.95], 1e-8)
        end
    end
    # On the mean, exp(τy) against the baseline is exp(τ/2) I₀(τ/2), so the effective sample
    # size is I₀(τ/2)² / I₀(τ). Integrals against the tilt are taken over θ, with y = sin²θ, in
    # which Beta(1/2, 1/2) has the density 2/π. With the outermost pieces integrated in the
    # outcome, the tilt to a mean of 0.95 had a total mass of 1 + 1.6e-8.
    function I0(x)
        term, total = 1.0, 1.0
        for k in 1:200
            term *= (x / 2)^2 / k^2
            total += term
        end
        return total
    end
    for m in (0.3, 0.95)
        moved = tilt(arcsine, identity => m)
        τ = only(moved.tilting)
        against(f) = quadgk(θ -> (y = sin(θ)^2; f(y) * exp(τ * y - moved.lognorm) * 2 / π), 0, π / 4, π / 2; rtol = 1e-13)[1]
        @test against(y -> 1.0) ≈ 1 atol = 1e-10
        @test against(identity) ≈ m atol = 1e-8
        @test tilting_ess(moved) ≈ I0(τ / 2)^2 / I0(τ) rtol = 1e-7
    end
    tanhed = tilt(arcsine, tanh => 0.4)
    @test quadgk(y -> tanh(y) * pdf(tanhed, y), 0, 0.5, 1)[1] ≈ 0.4 atol = 1e-8
    # Built inside an integrand, a tilt is not inferred again with the types widened for the
    # recursion (`_BUILD_SCORE_TILT`): this line, with the tilt built at each of 1620 points,
    # took 4 minutes, nearly all of them in inference.
    @test quadgk(y -> pdf(tilt(arcsine, tanh => 0.4), y), 0.3, 0.7; maxevals = 1)[1] ≈ cdf(tanhed, 0.7) - cdf(tanhed, 0.3) rtol = 1e-6
    @test tilting_ess(tilt(Beta(0.8, 0.8), identity => 0.5 + 1e-9)) ≈ 1 atol = 1e-12
end

@testitem "Tilting on scores: far tails, and tilts far from their baseline" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # A mean twenty standard deviations from that of a standard normal: the normal with that
    # mean. With the baseline's knots alone, all below 6.7, the lower tail was 1 − ccdf, wrong
    # by 1e-15 and not monotone, and the far upper quantiles were arbitrary (52.1 for 26.7).
    far = tilt(Normal(), identity => 20.0)
    known = Normal(20, 1)
    for y in (-10.0, 8.0, 10.0, 12.0, 14.0, 26.0, 30.0)
        @test cdf(far, y) ≈ cdf(known, y) rtol = 1e-8
        @test ccdf(far, y) ≈ ccdf(known, y) rtol = 1e-8
        @test logcdf(far, y) ≈ logcdf(known, y) rtol = 1e-8
    end
    @test issorted([cdf(far, y) for y in 6.5:0.01:14])
    for u in (1e-3, 1e-11, 1e-20, 1e-100, 1e-300)
        @test quantile(far, u) ≈ quantile(known, u) atol = 1e-8
        @test cquantile(far, u) ≈ cquantile(known, u) atol = 1e-8
    end

    # Close to its baseline. Quantiles beyond the outermost knot were counted from it, to an error
    # relative to the probability beyond it, 1e-11: arbitrary further out (−21.35 for −9.69).
    shifted = tilt(Normal(1.3, 1.1), identity => 0.5)
    for u in (1e-18, 1e-20, 1e-25, 1e-300)
        @test quantile(shifted, u) ≈ quantile(Normal(0.5, 1.1), u) atol = 1e-8
        @test cquantile(shifted, u) ≈ cquantile(Normal(0.5, 1.1), u) atol = 1e-8
    end

    # A hundred times narrower than its baseline, between two of its knots: the upper tail was
    # 1 − cdf.
    narrow = tilt(Normal(), [identity, abs2] => [0.3, 0.09 + 1e-4])
    for y in (0.23, 0.26, 0.34, 0.37)
        @test cdf(narrow, y) ≈ cdf(Normal(0.3, 0.01), y) rtol = 1e-8
        @test ccdf(narrow, y) ≈ ccdf(Normal(0.3, 0.01), y) rtol = 1e-8
    end

    # Quantiles and distribution function agree however far out, on Student-t tails too.
    d = tilt(BASELINE, tanh => -0.2)
    for u in (1e-15, 1e-100, 1e-300)
        @test exp(logcdf(d, quantile(d, u)) - log(u)) ≈ 1 atol = 1e-9
        @test exp(logccdf(d, cquantile(d, u)) - log(u)) ≈ 1 atol = 1e-9
    end
    # Also with a breakpoint far out, which stretches the knots over 1e6: a far quantile searched
    # over the logarithm of its distance from a point that far inside the knot resolves the
    # outcome too coarsely for a normal tail (6e-8 in probability).
    stretched = tilt(Normal(), identity => 1.0; breakpoints = [1e6])
    for u in (1e-15, 1e-100, 1e-300)
        @test exp(logcdf(stretched, quantile(stretched, u)) - log(u)) ≈ 1 atol = 1e-9
    end
end

@testitem "Tilting on scores: far tails against exact answers" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # Heavy tails. Beyond |y| = 20 tanh is ±1, so there a tanh tilt is its baseline times
    # exp(∓τ − log normaliser). Integrated from −∞ in the outcome itself, the tail of a Student-t
    # with three degrees of freedom came out short by e^-7.5 1e20 scales out and by e^-100 1e60
    # out, and the quantiles below 1e-60 with it (1.2e54 for 3.3e66 at 1e-200); the distribution
    # function underflowed where its logarithm was still finite.
    for ν in (3.0, 5.0)
        t = SkewT(0.0, 1.0, 0.0, ν)
        d = tilt(t, tanh => 0.4)
        low, high = -d.tilting[1] - d.lognorm, d.tilting[1] - d.lognorm
        for y in (1e4, 1e15, 1e20, 1e30, 1e60, 1e100)
            @test logcdf(d, -y) ≈ low + logcdf(t, -y) rtol = 1e-10
            @test logccdf(d, y) ≈ high + logccdf(t, y) rtol = 1e-10
            @test cdf(d, -y) ≈ exp(low) * cdf(t, -y) rtol = 1e-9
            @test ccdf(d, y) ≈ exp(high) * ccdf(t, y) rtol = 1e-9
        end
        for u in (1e-20, 1e-60, 1e-100, 1e-200, 1e-300)
            @test quantile(d, u) ≈ quantile(t, u * exp(-low)) rtol = 1e-9
            @test cquantile(d, u) ≈ cquantile(t, u * exp(-high)) rtol = 1e-9
        end
    end

    # Towards a finite end. A mean tilt of an exponential is an exponential, of a gamma a gamma
    # of the same shape. Halving towards 0 stopped at 4e-132: the quantiles of the exponential
    # came out 3.9e-132 from 1e-150 down. Those of the gamma of shape 1/2 round to 0 from 1e-200
    # (1.3e-400), and must.
    for (baseline, m, known) in ((Exponential(1.0), 2.0, Exponential(2.0)), (Gamma(0.5, 1.0), 0.8, Gamma(0.5, 1.6)),
                                 (Gamma(2.0, 1.0), 3.9, Gamma(2.0, 1.95)))
        d = tilt(baseline, identity => m)
        for u in (1e-20, 1e-100, 1e-150, 1e-200, 1e-300)
            @test quantile(d, u) ≈ quantile(known, u) rtol = 1e-9
        end
        for y in (1e-300, 1e-150, 1e-50)
            @test logcdf(d, y) ≈ logcdf(known, y) rtol = 1e-10
        end
    end
    exponential = tilt(Exponential(1.0), identity => 2.0)
    for u in (1e-20, 1e-100, 1e-300)
        @test cquantile(exponential, u) ≈ cquantile(Exponential(2.0), u) rtol = 1e-9
    end
end

@testitem "Tilting on scores: the effective sample size on the scale of a finite end" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # An indicator of y > c: 1 / ((1 − p)² / (1 − P) + p² / P), P the baseline's probability above c.
    indicator_ess(baseline, c, p) = (P = ccdf(baseline, c); 1 / ((1 - p)^2 / (1 - P) + p^2 / P))
    # Ends far from 0 relative to the width of the baseline. The test of existence at an end was
    # placed on the span of the knots, found no room within the spacing of the numbers there, and
    # gave 0 for every tilt of these baselines.
    for (baseline, c) in ((Uniform(1e5, 1e5 + 1), 1e5 + 0.5), (1000 + 0.01 * Beta(2.0, 2.0), 1000.005),
                          (truncated(Normal(1e4, 0.01), 1e4 - 0.03, 1e4 + 0.03), 1e4 + 0.005))
        @test tilting_ess(tilt(baseline, (y -> y > c) => 0.3)) ≈ indicator_ess(baseline, c, 0.3) rtol = 1e-9
    end
    # Narrow as well: what lies within 2^20 units in the last place of the end (1.5e-5 here) was
    # taken as a power of the distance from it, 9% short for a density that is finite at the end,
    # and the effective sample size came out up to 2e-3 too large.
    narrow = truncated(Normal(1e5, 1e-3), 1e5 - 3e-3, 1e5 + 3e-3)
    for (c, p) in ((1e5, 0.3), (1e5 - 2.7e-3, 0.5))
        @test tilting_ess(tilt(narrow, (y -> y > c) => p)) ≈ indicator_ess(narrow, c, p) rtol = 1e-9
    end
    # A jump of the score between the two points of that test, close to the end: it read as a rise
    # towards the end, and gave 0. Next to the end of Beta(0.8, 0.8) at 1, where its density is
    # infinite, the tilt itself has 0.01 + 3.8e-9 above c, and its effective sample size is 6.5e-7
    # from that of the exact tilt.
    for (baseline, c, p) in ((Uniform(0.0, 1.0), 1 - 1e-8, 0.01), (Uniform(0.0, 1.0), 1 - 1e-7, 0.05))
        @test tilting_ess(tilt(baseline, (y -> y > c) => p)) ≈ indicator_ess(baseline, c, p) rtol = 1e-9
    end
    @test tilting_ess(tilt(Beta(0.8, 0.8), (y -> y > 1 - 1e-9) => 0.01)) ≈ indicator_ess(Beta(0.8, 0.8), 1 - 1e-9, 0.01) rtol = 2e-6

    # A gamma tilted on log y near the edge of existence: Gamma(3, 0.1) to shape k′ = 3 + τ = 1.6,
    # whose E log y is ψ(1.6) + log 0.1, with an effective sample size of Γ(k′)² / (Γ(3) Γ(2k′ − 3)),
    # 0.087. Moved to 1000 and with a breakpoint at 1e6, which stretches the knots, the test was
    # placed a distance 1 from the end, where the exponential factor rules, and gave 0.
    Γ(x) = x < 1 ? Γ(x + 1) / x : quadgk(t -> t^(x - 1) * exp(-t), 0, 1, 10, Inf; rtol = 1e-14)[1]
    target = 0.1260474527734760 + log(0.1)
    unmoved = tilt(Gamma(3.0, 0.1), log => target)
    k′ = 3 + only(unmoved.tilting)
    exact = Γ(k′)^2 / (Γ(3.0) * Γ(2k′ - 3))
    @test k′ ≈ 1.6 rtol = 1e-9
    @test tilting_ess(unmoved) ≈ exact rtol = 1e-7
    @test tilting_ess(tilt(Gamma(3.0, 0.1), log => target; breakpoints = [1e6])) ≈ exact rtol = 1e-7
    for breakpoints in (Float64[], [1e6])
        @test tilting_ess(tilt(1000 + Gamma(3.0, 0.1), (y -> log(y - 1000)) => target; breakpoints)) ≈ exact rtol = 1e-5
    end
end

@testitem "Tilting on scores: next to an end where the density is infinite" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    # An indicator tilt on Beta(1/2, 1/2) or Arcsine is the baseline times a constant on each side
    # of c, and their distribution function is (2/π) asin(√y). Towards 1, cquantile met the end
    # itself in QuadGK from 1e-9 down and stopped with a DomainError, and so did cdf and ccdf within
    # 1e-14 of 1, discretize, emr and synthesize with such a tilt.
    F0(y) = (2 / π) * asin(sqrt(y))
    for baseline in (Beta(0.5, 0.5), Arcsine())
        tilted = tilt(baseline, (y -> y > 0.7) => 0.5)
        above, below = 0.5 / (1 - F0(0.7)), 0.5 / F0(0.7)
        for u in (1e-9, 1e-20, 1e-300)
            @test cquantile(tilted, u) == 1          # the exact quantile rounds to 1 (1 − 1.4e-18 at 1e-9)
        end
        @test cquantile(tilted, 1e-7) ≈ 1 - sin(π / 2 * 1e-7 / above)^2 atol = 1e-15
        for u in (1e-9, 1e-20, 1e-100)
            @test quantile(tilted, u) ≈ sin(π / 2 * u / below)^2 rtol = 1e-8
        end
        # The last two beyond the outermost knot. The tilt itself is good to 3e-9 (its search for τ
        # integrates in the outcome up to 1), and so is ccdf there, to 5e-9 at 1 − 1e-8.
        for y in (1 - 1e-3, 1 - 1e-8, 1 - 2.0^-50, 1 - 2.0^-53)
            @test ccdf(tilted, y) ≈ above * F0(1 - y) rtol = 2e-8
            @test logccdf(tilted, y) ≈ log(above * F0(1 - y)) rtol = 1e-9
        end
        for y in (1e-12, 1e-100, 1e-300, 5e-324)
            @test cdf(tilted, y) ≈ below * F0(y) rtol = 1e-8
        end
    end

    # In the evaluators, against the same tilt in closed form, on percentiles. Next to an infinite
    # density the quadrature evaluator may miss its tolerance, for the closed form and the untilted
    # baseline too, and says so; that is not looked at here.
    using Logging
    quiet(f) = with_logger(f, NullLogger())
    d = tilt(Beta(0.5, 0.5), (y -> y > 0.7) => 0.5)
    closed = tilt(Beta(0.5, 0.5), 0.5 => 0.7)
    @test ess(quiet(() -> discretize(Beta(0.5, 0.5), [d])), 1) ≈ tilting_ess(closed) rtol = 2e-8
    @test quiet(() -> emr(Uniform(0, 1), d)) ≈ quiet(() -> emr(Uniform(0, 1), closed)) atol = 1e-8
    arcsine = tilt(Arcsine(), (y -> y < 0.2) => 0.6)
    @test ess(quiet(() -> discretize(Arcsine(), [arcsine])), 1) ≈ tilting_ess(tilt(Arcsine(), 0.6 => 0.2)) rtol = 2e-8
    @test quiet(() -> emr(Uniform(0, 1), arcsine)) ≈ quiet(() -> emr(Uniform(0, 1), tilt(Arcsine(), 0.6 => 0.2))) atol = 1e-8
    moved = tilt(Arcsine(), identity => 0.3)
    @test cquantile(moved, 1e-20) == 1
    direct = quadgk(y -> (p1 = pdf(moved, y); p2 = pdf(Beta(2, 2), y); p1 * p2 / (p1 + p2)), 0, 0.5, 1; rtol = 1e-12)[1]
    @test quiet(() -> emr(Beta(2, 2), moved)) ≈ direct atol = 1e-8
    up = [Scenario("Up"; score = y -> y > 0.7, target = 0.5)]
    result = quiet(() -> synthesize(Beta(0.5, 0.5), Beta(0.5, 0.5), up; backstop = false))
    known = quiet(() -> synthesize(Beta(0.5, 0.5), Beta(0.5, 0.5), [Scenario("Up", closed)]; backstop = false))
    @test within(result.mode.weights, known.mode.weights, 1e-6)

    # A gamma of shape 0.3 or 1/2 tilted on its mean is a gamma of the same shape, whose quantile
    # at u is θ (u k Γ(k))^(1/k) this far out. Next to 0, F integrated in the outcome was off by
    # 8e-8 at 1e-300 and by 6% at 1e-320, and the quantiles with it; QuadGK met the infinite
    # density at 0 among the subnormal numbers, and quantiles from 1e-97 down (shape 0.3) and cdf
    # at 5e-324 stopped with a DomainError.
    gammas = ((0.3, 2.0, 2.991568987687591), (0.3, 0.5, 2.991568987687591), (0.5, 0.8, sqrt(π)))  # shape, mean, Γ(shape)
    for (k, m, Γk) in gammas
        g = tilt(Gamma(k, 1.0), identity => m)
        θ = m / k
        # In logarithms throughout: a subnormal number divided or multiplied loses its digits.
        exact_quantile(u) = exp(log(θ) + (log(u) + log(k) + log(Γk)) / k)
        exact_logcdf(y) = k * (log(y) - log(θ)) - log(k) - log(Γk)
        for u in (1e-50, 1e-90, 1e-97, 1e-100, 1e-150, 1e-200, 1e-300)
            q = exact_quantile(u)
            @test abs(quantile(g, u) - q) <= max(1e-9 * q, nextfloat(0.0))
        end
        for y in (1e-200, 1e-300, 1e-310, 1e-320, 5e-324)
            @test logcdf(g, y) ≈ exact_logcdf(y) rtol = 1e-10
            @test cdf(g, y) ≈ exp(exact_logcdf(y)) rtol = 1e-8
        end
        for u in (1e-20, 1e-50, 1e-80)
            @test exp(logcdf(g, quantile(g, u)) - log(u)) ≈ 1 atol = 1e-9
        end
    end
end

@testitem "Tilting on scores: when there is no tilt" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    message(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end

    # A mean on Student-t tails: exp(τy) cannot be integrated against the baseline for any τ ≠ 0.
    for baseline in (TDist(5), BASELINE, SkewT(2.7, 2.2, -0.5, 3.4))
        @test occursin("too heavy", message(() -> tilt(baseline, identity => 0.5)))
    end
    # Next to the mean only the test on the tails refuses: the tilting vector is so small that
    # the integrals come out finite, and without that test these were built in two steps.
    for (baseline, target) in ((TDist(5), 1e-4), (TDist(5), 1e-8), (BASELINE, mean(BASELINE) + 1e-6))
        @test occursin("too heavy", message(() -> tilt(baseline, identity => target)))
    end
    @test occursin("no finite variance", message(() -> tilt(TDist(1.5), identity => 0.5)))
    # One-sided: a log-normal mean can be lowered, not raised.
    @test occursin("too heavy", message(() -> tilt(LogNormal(0, 0.5), identity => 2.0)))
    lower = tilt(LogNormal(0, 0.5), identity => 0.8)
    @test quadgk(y -> y * pdf(lower, y), 0, 1, Inf)[1] ≈ 0.8 atol = 1e-9
    # The quartic of a normal outcome cannot be raised either, however light the tails.
    @test occursin("too heavy", message(() -> tilt(Normal(), (y -> y^4) => 6.0)))
    @test tilt(Normal(), (y -> y^4) => 1.5).tilting[1] < 0

    # Targets no distribution on the support can have, or only one without a density.
    @test occursin("edge", message(() -> tilt(BASELINE, (y -> y <= 0.0) => 1.2)))
    @test occursin("edge", message(() -> tilt(BASELINE, (y -> y <= 0.0) => 1.0)))
    @test_throws ArgumentError tilt(Uniform(0, 1), identity => 1.5)
    @test_throws ArgumentError tilt(Normal(), identity => 40.0)          # eight hundred nats away

    # Scores that carry no information of their own. Also with targets the baseline meets: the
    # search stopped there before the test, and (0, 0) gave a tilt where (0.1, 0.2) was refused.
    @test occursin("linearly dependent", message(() -> tilt(Normal(), (identity, y -> 2y + 1) => (0.3, 1.6))))
    @test occursin("linearly dependent", message(() -> tilt(Normal(), (identity, y -> 2y) => (0.0, 0.0))))
    @test occursin("linearly dependent", message(() -> tilt(Normal(), (identity, y -> 2y + 1) => (0.0, 1.0))))
    @test occursin("constant", message(() -> tilt(Normal(), (y -> 1.0) => 1.0)))

    @test_throws ArgumentError tilt(BASELINE, "median" => 1.0)
    @test_throws DimensionMismatch tilt(BASELINE, (tanh, atan) => (0.1,))
    @test_throws ArgumentError tilt(BASELINE, tanh => NaN)
    @test_throws ArgumentError tilt(BASELINE, [0.5] => [1.0]; breakpoints = [1.0])   # percentiles take none
    # Breakpoints that are not finite are refused, as by `Quadrature`; they were dropped unsaid.
    for points in ([NaN], [0.3, Inf], (-Inf,))
        @test_throws "breakpoints must be finite" tilt(Normal(), identity => 0.5; breakpoints = points)
    end
end

@testitem "Tilting on scores: a mean and a variance on heavy tails" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    message(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end
    both(m, v) = (identity, abs2) => (m, v + m^2)
    # Mass, mean and variance of a tilt, by a quadrature of its density.
    function moments(d, m, s)
        cuts = filter(y -> minimum(d) < y < maximum(d), m .+ s .* [-6.0, -2.0, 0.0, 2.0, 6.0])
        z, a, b = quadgk(y -> pdf(d, y) .* [1, y - m, (y - m)^2], minimum(d), cuts..., maximum(d); rtol = 1e-12)[1]
        return [z, a, b]
    end

    # Together with y² a mean has a tilt on tails that allow a mean alone none: exp(τ₁y + τ₂y²) can
    # be integrated against any density for τ₂ < 0, and for no τ₂ > 0 against tails heavier than a
    # normal's. The search starts at 0, there on the edge of the vectors it can use. When its first
    # step went towards τ₂ > 0 (on a symmetric baseline, when v + (m - μ)² is above the variance) no
    # length of it would do, and it said that there was no tilt: for 62 of 104 means and variances
    # on BASELINE, 60 on a skew-t with 10 degrees of freedom.
    for baseline in (BASELINE, SkewT(0.0, 1.0, 1.0, 10.0), 2.0 * TDist(6.0) + 5.0, Logistic(0.0, 1.0))
        μ, σ = mean(baseline), std(baseline)
        for δ in (-1.5, -0.75, 0.25, 1.0, 2.0), r in (0.1, 0.7, 0.95)
            m, v = μ + δ * σ, r * σ^2
            d = tilt(baseline, both(m, v))
            @test d.tilting[2] < 0
            @test within(moments(d, m, sqrt(v)), [1, 0, v], 1e-9 * max(1, v))
        end
    end
    # In two steps the search never met the edge: a tilt of a tilt on the same scores is a tilt
    # of the first baseline, and with the same targets the same one.
    target = both(-0.35, 1.0)
    direct, steps = tilt(BASELINE, target), tilt(tilt(BASELINE, abs2 => 0.5), target)
    @test within([pdf(direct, y) for y in -5:0.25:5], [pdf(steps, y) for y in -5:0.25:5], 1e-12)
    # A variance above the baseline's can be had as well, with another mean. With the same mean
    # it cannot: K falls all the way to τ = 0.
    wider = tilt(BASELINE, both(mean(BASELINE) + 1, 1.5 * var(BASELINE)))
    @test within(moments(wider, mean(BASELINE) + 1, 1.4), [1, 0, 1.5 * var(BASELINE)], 1e-9)
    @test occursin("too heavy", message(() -> tilt(BASELINE, both(mean(BASELINE), 1.2 * var(BASELINE)))))
    @test occursin("unless a variance is given too", message(() -> tilt(BASELINE, identity => 0.5)))

    # A gamma tilted on its mean is a gamma of the same shape, with variance m²/3 here. Any
    # variance below that has a tilt, and none above it. Just below, a step cut short at the edge
    # left the search there: 0.9 for 0.963 was refused still when it started from inside.
    m = 1.7
    for v in (0.5, 0.9, 0.96)
        @test within(moments(tilt(Gamma(3.0, 1.0), both(m, v)), m, sqrt(v)), [1, 0, v], 1e-9)
    end
    for v in (0.97, 1.5)
        @test occursin("too heavy", message(() -> tilt(Gamma(3.0, 1.0), both(m, v))))
    end
    # On a log-normal y alone goes one way, down, but with y² it goes both ways. Kept below 0,
    # its coefficient missed the tilts to a small variance.
    up = tilt(LogNormal(0.0, 0.5), both(0.83, 0.02))
    @test up.tilting[1] > 0 > up.tilting[2]
    @test within(moments(up, 0.83, 0.14), [1, 0, 0.02], 1e-9)
    # Two scores that both go one way only.
    parts = tilt(BASELINE, (y -> max(y, 0.0), y -> max(-y, 0.0)) => (1.0, 0.1); breakpoints = [0.0])
    @test all(<(0), parts.tilting)
    @test quadgk(y -> y * pdf(parts, y), 0, 1, 3, Inf; rtol = 1e-12)[1] ≈ 1.0 atol = 1e-9
    @test quadgk(y -> -y * pdf(parts, y), -Inf, -3, -1, 0; rtol = 1e-12)[1] ≈ 0.1 atol = 1e-9

    # Far from 0 nearly all of y² is a multiple of y. In units of the whole of it every point the
    # search tried to start from was too close to the edge, and this target was still refused.
    remote = SkewT(13.167, 0.02996, -0.346, 4.5097)
    m, v = mean(remote) + 3.759 * std(remote), 0.0147 * var(remote)
    @test within(moments(tilt(remote, both(m, v)), m, sqrt(v)) ./ [1, sqrt(v), v], [1, 0, 1], 1e-7)
    # The terms of τ's are then near 1e7 and cancel to 1e-9. The pieces of the tilt were held to
    # 1e-10, which took minutes; the answer is a normal distribution again.
    m, v = 32.3 - 0.3 * 0.137, 0.002 * 0.137^2
    d = tilt(Normal(32.3, 0.137), both(m, v))
    @test within([quantile(d, u) for u in (0.025, 0.5, 0.975)], [quantile(Normal(m, sqrt(v)), u) for u in (0.025, 0.5, 0.975)], 1e-9)
    @test tilting_ess(d) ≈ exp(-0.09 / 1.998) * sqrt(0.002 * 1.998) rtol = 1e-6

    # The effective sample size as the variance nears twice that of a normal baseline, where it is
    # exp(-δ²/(2 - r)) √(r (2 - r)): ∫ p_j² / p_0 peaks 1e4 standard deviations out or more, where
    # only the refined nodes of a first pass met it. The integral came out 0, and the tilt was
    # refused with an error.
    for (δ, r) in ((1.0, 2.0), (-1.25, 2.0), (1.0, 2 - 1e-4), (0.3, 2 - 1e-6), (0.3, 2 - 1e-12))
        @test tilting_ess(tilt(Normal(), both(δ, r))) == 0
    end
    @test tilting_ess(tilt(Normal(), both(0.1, 1.99))) ≈ exp(-0.01 / 0.01) * sqrt(1.99 * 0.01) rtol = 1e-7
    @test tilting_ess(tilt(Normal(), both(0.0, 2 - 1e-6))) ≈ sqrt((2 - 1e-6) * 1e-6) rtol = 1e-6

    # As a scenario on the baseline of the paper.
    s = Scenario("Recession"; score = (identity, abs2), target = (-0.35, 1.0 + 0.35^2))
    result = synthesize(SkewT(1.2, 1.5, -0.8, 5.0), BASELINE, [s, Scenario("Boom"; median = 2.5)])
    @test mean(result.densities[2]) ≈ -0.35 atol = 1e-9
    @test var(result.densities[2]) ≈ 1 atol = 1e-9
    @test 0 < result.tilting_ess[2] < 1
end

@testitem "Scenarios given by scores" tags = [:tilting, :scores] setup = [ScoresSetup] begin
    baseline = Normal(1.3, 1.1)

    # A point forecast taken as the mean.
    s = Scenario("Credit crunch"; mean = -0.35)
    d = scenario_density(baseline, s)
    @test d isa ScoreTilt && d.targets == [-0.35]
    @test within([cdf(d, y) for y in -3:0.5:3], [cdf(Normal(-0.35, 1.1), y) for y in -3:0.5:3], 1e-12)
    @test sprint(show, s) == "Scenario(\"Credit crunch\", mean = -0.35)"
    # The paper's baselines have Student-t tails, for which there is no such density.
    @test_throws ArgumentError scenario_density(BASELINE, s)

    # Any expected value: here the probability of a contraction.
    risk = Scenario("Deep recession"; score = y -> y < 0, target = 0.8)
    @test cdf(scenario_density(BASELINE, risk), 0.0) ≈ 0.8 atol = 1e-12
    @test sprint(show, risk) == "Scenario(\"Deep recession\", 1 score, target = 0.8)"
    two = Scenario("Mean and spread"; score = (identity, abs2), target = (0.5, 0.25 + 0.64))
    @test quantile(scenario_density(baseline, two), 0.85) ≈ quantile(Normal(0.5, 0.8), 0.85) atol = 1e-9
    @test occursin("2 scores", sprint(show, two))
    hinge = Scenario("Upside"; score = y -> max(y, 2.0), target = 2.6, breakpoints = [2.0])
    @test 2.0 in scenario_density(baseline, hinge).knots

    @test_throws ArgumentError Scenario("x"; mean = 1.0, median = 1.0)
    @test_throws ArgumentError Scenario("x"; mean = 1.0, score = identity, target = 1.0)
    @test_throws ArgumentError Scenario("x"; score = identity)
    @test_throws ArgumentError Scenario("x"; target = 1.0)
    @test_throws ArgumentError Scenario("x"; mean = Inf)
    @test_throws DimensionMismatch Scenario("x"; score = (identity, abs2), target = 1.0)
    @test_throws ArgumentError Scenario("x"; median = 1.0, breakpoints = [0.0])
    # Breakpoints are checked with the scenario, as its targets are; a NaN was kept, and refused
    # only when the density was built.
    for points in ([NaN], [0.3, Inf])
        @test_throws "breakpoints must be finite" Scenario("x"; score = identity, target = 0.5, breakpoints = points)
    end

    # In a synthesis they are the densities they stand for, and the backstop is built from them.
    reference = Normal(0.8, 1.6)
    means = [-0.35, 1.9, 0.6]
    result = synthesize(reference, baseline, [Scenario("S$j"; mean = m) for (j, m) in enumerate(means)])
    direct = synthesize(reference, baseline, [Scenario("S$j", Normal(m, 1.1)) for (j, m) in enumerate(means)])
    @test within(result.mode.weights, direct.mode.weights, 1e-7)
    @test result.mode.emr ≈ direct.mode.emr atol = 1e-9
    @test within(result.tilting_ess[2:4], [exp(-(m - 1.3)^2 / 1.1^2) for m in means], 1e-9)
    @test result.densities[5] isa PercentileTilt
    @test within(result.densities[5].values, direct.densities[5].values, 1e-8)
end

@testitem "Redundant scenarios" tags = [:scores, :synthesis] setup = [ScoresSetup] begin
    using Logging
    using StableRNGs
    TB = ScenarioSynthesis.Tealbook
    everything(tb) = [tb.scenarios; [Scenario(name; median = forecast) for (name, forecast) in tb.excluded]]
    baseline_of(tb) = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution
    names(pairs) = [(pair.first, pair.second) for pair in pairs]

    # The scenarios the paper leaves out (methodology §6.4) are the ones found.
    @test names(redundant(baseline_of(TB.dec2007), everything(TB.dec2007))) ==
          [("With better export performance", "More room to grow")]
    found = redundant(baseline_of(TB.dec2018), everything(TB.dec2018))
    @test names(found) == [("Baseline", "Supply constraints"), ("Baseline", "Lower oil prices"),
                           ("Supply constraints", "Lower oil prices")]
    @test all(pair -> pair.emr ≈ 0.5, found)
    # Nothing among the scenarios the paper keeps, at either date or in 2019.
    @test all(tb -> isempty(redundant(baseline_of(tb), tb.scenarios)), (TB.dec2007, TB.dec2018, TB.dec2019))

    # The tolerance: a forecast one tenth from the baseline's is caught at 1e-3 (the authors'
    # code keeps this one, by a floating-point margin: methodology §11, item 8), and every pair
    # is listed at 0.5, most alike first.
    b07 = baseline_of(TB.dec2007)
    @test names(redundant(b07, TB.dec2007.scenarios; atol = 1e-3)) == [("Baseline", "Greater cost pressure")]
    every = redundant(b07, TB.dec2007.scenarios; atol = 0.5)
    @test length(every) == 7 * 6 ÷ 2
    @test issorted([pair.emr for pair in every]; rev = true)
    # For a tilt on the median against its baseline the distance from 0.5 is δ² / 2(1 - δ²), with
    # δ the baseline probability between the two medians.
    δ = cdf(b07, 1.2) - 0.5
    @test 0.5 - every[1].emr ≈ δ^2 / (2 * (1 - δ^2)) rtol = 1e-6
    @test every[1].emr ≈ emr(b07, tilt(b07, 0.5 => 1.2)) atol = 1e-9
    # Two tilts on the median, away from the baseline's, are linear in the distance, (6.9):
    # medians 0.005 apart, 0.004 standard deviations, are not reported at the default tolerance.
    # As shifts they are on the quadratic scale of (6.8).
    close = [Scenario("A"; median = -0.35), Scenario("B"; median = -0.345)]
    pair = only(redundant(b07, close; atol = 0.01))
    @test (pair.first, pair.second) == ("A", "B")
    @test 0.5 - pair.emr ≈ 7.59e-4 rtol = 1e-3
    F, G = cdf(b07, -0.35), cdf(b07, -0.345)
    @test pair.emr ≈ (F / (F + G) + (G - F) / (1 - F + G) + (1 - G) / (2 - F - G)) / 2 atol = 1e-9
    @test isempty(redundant(b07, close))
    shifted = [Scenario("A"; median = -0.35, method = :shift), Scenario("B"; median = -0.345, method = :shift)]
    @test 0.5 - only(redundant(b07, shifted; atol = 0.01)).emr ≈ 2.29e-6 rtol = 0.01
    # A tenth apart, the two closest pairs of 2019 and 2018: on either side of 1e-3.
    b18, b19 = baseline_of(TB.dec2018), baseline_of(TB.dec2019)
    @test 0.5 - emr(tilt(b19, 0.5 => 1.8), tilt(b19, 0.5 => 1.9)) ≈ 7.9e-4 atol = 1e-5
    @test 0.5 - emr(tilt(b18, 0.5 => 1.5), tilt(b18, 0.5 => 1.6)) ≈ 5.6e-3 atol = 1e-4
    @test_throws ArgumentError redundant(b07, TB.dec2007.scenarios; atol = 0.6)
    @test_throws ArgumentError redundant(b07, [1.0, 2.0])
    # Distributions without names, and another name for the baseline.
    plain = redundant(Normal(), [Normal(1, 1), Normal()]; baseline_name = "Staff forecast")
    @test names(plain) == [("Staff forecast", "Scenario 2")]

    # In a synthesis: reported, never dropped. The redundant scenarios get the baseline's weight
    # under the posterior mode, as the paper says they would; the other weights are not unique.
    tb = TB.dec2018
    reference = fit_skewt(tb.outlook_at_risk).distribution
    result = @test_logs (:warn, r"linearly dependent") synthesize(reference, baseline_of(tb), everything(tb))
    @test length(result.names) == 8
    @test Set(names(redundant(result))) == Set(names(found))
    @test result.mode.weights[6] ≈ result.mode.weights[1] atol = 1e-8
    @test result.mode.weights[7] ≈ result.mode.weights[1] atol = 1e-8
    @test !result.mle.unique && result.mode.unique
    text = sprint(show, MIME"text/plain"(), result)
    @test occursin("Not distinguishable", text) && occursin("Baseline = Supply constraints", text)
    @test !occursin("split by the constraint", text)
    # A copy of the baseline while the constraint holds another component at the baseline's
    # weight: the constraint, not the data, splits the two, unevenly, and the maximum-likelihood
    # weights give the copy nothing and are unique (methodology §6.4). The docstring promised an
    # even split of the posterior mode, and a sum alone determined by the maximum likelihood.
    held = @test_logs synthesize(Normal(3, 1), Normal(), [Normal(), Normal(3, 1)]; backstop = false)
    @test held.mode.tied == [false, false, true]
    @test within(held.mode.weights, [0.4983, 0.0034, 0.4983], 1e-4)
    @test within(held.mle.weights, [0.5, 0.0, 0.5], 1e-9) && held.mle.unique
    text = sprint(show, MIME"text/plain"(), held)
    @test occursin("Baseline = Scenario 1", text)
    @test occursin("Baseline and Scenario 1 are split by the constraint, not evenly", text)
    # With the second scenario tied it is uneven, and without a tie even again.
    tied = synthesize(Normal(0.5, 1), Normal(), [Normal(), Normal(1, 1)]; backstop = false)
    @test tied.mode.tied[3] && within(tied.mode.weights, [0.442, 0.116, 0.442], 1e-3)
    even = @test_logs (:warn, r"linearly dependent") synthesize(Normal(0.2, 1), Normal(), [Normal(), Normal(1, 1)];
                                                               backstop = false)
    @test !any(even.mode.tied)
    @test even.mode.weights[1] ≈ even.mode.weights[2] rtol = 1e-6
    @test !even.mle.unique
    @test !occursin("split by the constraint", sprint(show, MIME"text/plain"(), even))
    # A near copy of the baseline that the data split themselves, with nothing tied: the
    # constraint splits nothing, whether it is on or off. The line was printed for both, with
    # the mode at 0.458 and 0.542 against Normal(1, 1) and the constraint off, and at 0.542 and
    # 0.458 against Normal(-1, 1) with it on.
    for (reference, modal) in ((Normal(1, 1), false), (Normal(-1, 1), true), (Normal(-1, 1), false))
        near = synthesize(reference, Normal(), [Normal(0.002, 1)]; backstop = false, modal_baseline = modal)
        @test !any(near.mode.tied)
        @test abs(near.mode.weights[1] - near.mode.weights[2]) > 0.08
        shown = sprint(show, MIME"text/plain"(), near)
        @test occursin("Baseline = Scenario 1", shown)
        @test !occursin("split by the constraint", shown)
    end
    clean = synthesize(reference, baseline_of(tb), tb.scenarios)
    @test isempty(redundant(clean))
    @test !occursin("Not distinguishable", sprint(show, MIME"text/plain"(), clean))
    # The backstop counts as a component.
    @test ("Baseline", "Backstop") in names(redundant(clean; atol = 0.5))

    # On a design, components are numbered; draws tell identical columns apart just as well.
    design = discretize(reference, [Normal(), Normal(0.5, 1), Normal()])
    @test names(redundant(design)) == [(1, 3)]
    sampled = discretize(reference, [Normal(), Normal(0.5, 1), Normal()], MonteCarlo(2000; rng = StableRNG(2)))
    @test names(redundant(sampled)) == [(1, 3)]
    @test redundant(sampled; atol = 0.5)[2].emr ≈ emr(Normal(), Normal(0.5, 1)) atol = 0.02
    # Copies in a design of a lower precision are found, as `emr` finds 0.5. In Float16 the
    # product of two masses of 1/8192 is below the smallest number, and two such columns gave an
    # EMR of 0; identical random columns gave 0.4964 at 1000 nodes (not found) and 0.50015 at 100,
    # from the rounding of each term and of the column sums.
    masses = fill(Float16(1 / 8192), 8192)
    copies = EvaluationDesign(eachindex(masses), masses, hcat(masses, masses))
    @test only(redundant(copies)) == (first = 1, second = 2, emr = 0.5)
    @test emr(copies, 1) == 0.5
    rng = StableRNG(3)
    for T in (Float16, Float32), n in (100, 1000)
        w = T.(rand(rng, n) ./ (n / 2))
        @test only(redundant(EvaluationDesign(1:n, w, hcat(w, w)))).emr ≈ 0.5 atol = 1e-12
    end
end
