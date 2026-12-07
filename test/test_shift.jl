#! format: off
# Scenarios as the baseline moved to a point forecast, and the residual divergence:
# methodology §12.2 and §12.3.

@testitem "Shift: the baseline moved to a point forecast" tags = [:shift] begin
    using Distributions

    baseline = SkewT(1.3, 1.146, 0.0, 50.0)
    moved = location_shift(baseline, -0.35)
    # A skew-t moved is a skew-t with another location: scale, shape and tails are the baseline's.
    @test moved isa SkewT
    @test collect(params(moved)) ≈ [-0.35, 1.146, 0.0, 50.0] atol = 1e-14
    @test median(moved) ≈ -0.35 atol = 1e-12
    # For a symmetric baseline the new location is the forecast itself, not the old location plus
    # a difference, which would be the forecast to rounding (1.3 + (-0.35 - 1.3) is not -0.35).
    @test location(moved) === -0.35
    @test all(m -> location(location_shift(baseline, m)) === m, (0.95, 1.7, 1.9, 1.2, 1.55, -0.7))
    # Every percentile moves by the same amount, 1.65 here.
    probs = [0.01, 0.15, 0.5, 0.85, 0.99]
    @test maximum(abs, quantile.(moved, probs) .- quantile.(baseline, probs) .+ 1.65) < 1e-10
    # To its own median: nothing to do, and the same object comes back.
    @test location_shift(baseline, 1.3) === baseline

    # A skewed baseline: the median is not the location, and it is the median that is moved.
    skewed = SkewT(2.7, 2.2, -0.5, 3.4)
    target = location_shift(skewed, 0.4)
    @test median(target) ≈ 0.4 atol = 1e-10
    @test collect(params(target))[2:4] == [2.2, -0.5, 3.4]
    @test location(target) - location(skewed) ≈ 0.4 - median(skewed) atol = 1e-12

    # Any other distribution: the same density, moved.
    gamma = Gamma(2.0, 1.0)
    late = location_shift(gamma, 5.0)
    δ = 5.0 - median(gamma)
    @test median(late) ≈ 5.0 atol = 1e-10
    @test pdf(late, 6.0) ≈ pdf(gamma, 6.0 - δ) rtol = 1e-12
    @test minimum(late) ≈ δ atol = 1e-12
    # A tilt can be moved too.
    crunch = tilt(baseline, 0.5 => -0.35)
    @test median(location_shift(crunch, 1.0)) ≈ 1.0 atol = 1e-9

    # A shift and a tilt to the same median are different scenarios: the shift takes the tails
    # along, the tilt leaves them where they were.
    @test median(crunch) ≈ median(moved) atol = 1e-9
    @test quantile(moved, 0.85) ≈ quantile(baseline, 0.85) - 1.65 atol = 1e-10
    @test quantile(crunch, 0.85) > quantile(moved, 0.85) + 0.8
    @test quantile(crunch, 0.99) > quantile(moved, 0.99) + 1.2
    @test emr(crunch, moved) < 0.45                                    # far from the same density

    @test_throws ArgumentError location_shift(baseline, Inf)
    @test_throws ArgumentError location_shift(baseline, [1.0, 2.0])
end

@testitem "Shift: scenarios" tags = [:shift] begin
    using Distributions

    baseline = SkewT(1.3, 1.146, 0.0, 50.0)
    s = Scenario("Credit crunch"; median = -0.35, method = :shift)
    @test s.name == "Credit crunch"
    @test occursin("method = :shift", sprint(show, s))
    @test scenario_density(baseline, s) == location_shift(baseline, -0.35)
    # The default is still a tilt.
    @test scenario_density(baseline, Scenario("Credit crunch"; median = -0.35)) isa PercentileTilt
    @test scenario_density(baseline, Scenario("Credit crunch"; median = -0.35, method = :tilt)) isa PercentileTilt

    # A shift takes a median and nothing else.
    @test_throws ArgumentError Scenario("a"; median = 1.0, band = (0.15, 0.85), method = :shift)
    @test_throws ArgumentError Scenario("a"; mean = 1.0, method = :shift)
    @test_throws ArgumentError Scenario("a"; percentiles = [0.15, 0.5] => [0.0, 1.0], method = :shift)
    @test_throws ArgumentError Scenario("a"; method = :shift)
    @test_throws ArgumentError Scenario("a"; median = NaN, method = :shift)
    @test_throws ArgumentError Scenario("a"; median = 1.0, method = :move)
    # Forecasts for several variables: only by a shift, and only on a baseline that has them.
    @test_throws ArgumentError Scenario("a"; median = [1.0, 2.0])
    two = Scenario("a"; median = [1.0, 2.0], method = :shift)
    @test occursin("[1.0, 2.0]", sprint(show, two))
    @test_throws DimensionMismatch scenario_density(baseline, two)

    # In a synthesis. With a normal baseline the distance of a moved scenario from the baseline
    # is known: ESS = exp(−δ²/σ²).
    normal = Normal(0.0, 1.0)
    result = synthesize(Normal(0.2, 1.5), normal,
                        [Scenario("Up"; median = 1.0, method = :shift),
                         Scenario("Down"; median = -0.5, method = :shift)]; backstop = false)
    @test result.names == ["Baseline", "Up", "Down"]
    @test result.tilting_ess ≈ [1.0, exp(-1.0), exp(-0.25)] rtol = 1e-8
    table = summary_table(result)
    @test table.P50[1:3] ≈ [0.0, 1.0, -0.5] atol = 1e-10
    @test table.P85[2] - table.P15[2] ≈ table.P85[1] - table.P15[1] atol = 1e-10
    # The residual divergence is one half minus the misclassification rate of the synthesis.
    @test residual_divergence(result) == 0.5 - result.mode.emr
    @test residual_divergence(result; weights = :mle) == 0.5 - result.mle.emr
    @test 0 < residual_divergence(result; weights = :mle) <= residual_divergence(result) < 0.5
    @test_throws ArgumentError residual_divergence(result; weights = :other)

    # The backstop is built from the percentiles of the scenarios as before: lowest 15th, median
    # of the medians, highest 85th.
    with_backstop = synthesize(Normal(0.2, 1.5), normal,
                               [Scenario("Up"; median = 1.0, method = :shift),
                                Scenario("Down"; median = -0.5, method = :shift)])
    @test with_backstop.names[end] == "Backstop"
    z = quantile(normal, 0.85)
    t = summary_table(with_backstop)
    @test [t.P15[4], t.P50[4], t.P85[4]] ≈ [-0.5 - z, 0.25, 1.0 + z] atol = 1e-8
    # Shifts and tilts can be mixed in one set.
    mixed = synthesize(Normal(0.2, 1.5), normal,
                       [Scenario("Up"; median = 1.0, method = :shift), Scenario("Down"; median = -0.5)];
                       backstop = false)
    @test mixed.densities[2] isa Normal || mixed.densities[2] isa Distributions.AffineDistribution
    @test mixed.densities[3] isa PercentileTilt
end
