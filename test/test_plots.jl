#! format: off
# Plots: where the curves are evaluated (no plotting package needed), the Makie extension, and
# the script that redraws the figures of the paper.

@testitem "Plots: where a curve is evaluated" tags = [:plots] begin
    using Distributions
    using ScenarioSynthesis: _curve, _curve_points, _jump_points, _labelled, _plot_limits

    baseline = SkewT(1.3, 1.146, 0.0, 50.0)
    crunch = tilt(baseline, 0.5 => -0.35)

    # A tilt has a jump at each target, a mixture those of its parts; other densities are taken
    # as smooth, the ends of a bounded support included.
    @test isempty(_jump_points(baseline))
    @test _jump_points(crunch) == [-0.35]
    wide = tilt(baseline, [0.15, 0.5, 0.85] => [-1.0, 1.3, 2.9])
    @test sort(_jump_points(MixtureModel([baseline, crunch, wide], [0.5, 0.3, 0.2]))) == [-1.0, -0.35, 1.3, 2.9]
    @test isempty(_jump_points(Gamma(2, 1)))
    # A tilt on scores finds the jump of its score, to the neighbouring number.
    @test any(x -> abs(x + 0.35) < 1e-14, _jump_points(tilt(baseline, (y -> y < -0.35) => 0.5)))
    # Through Distributions' wrappers: a tilt moved (as `location_shift` moves it), scaled by −1,
    # truncated. A bound inside the support of the untruncated density is a jump too; an end of
    # that support is not.
    @test only(_jump_points(location_shift(crunch, 1.0))) ≈ 1.0 atol = 1e-15
    @test _jump_points(-1.0 * crunch) == [0.35]
    @test sort(_jump_points(truncated(wide; lower = -3.0, upper = 2.0))) == [-3.0, -1.0, 1.3, 2.0]
    @test _jump_points(truncated(Gamma(0.5, 1.0); lower = 0.0, upper = 2.0)) == [2.0]
    @test isempty(_jump_points(location_shift(Gamma(0.5, 1.0), 2.0)))
    # The step is drawn at the moved jump, with the two sides of the density next to it.
    moved = location_shift(crunch, 1.0)
    jump = only(_jump_points(moved))
    xs, ys = _curve(pdf, moved, -5.0, 7.0, 15)
    left, right = findfirst(==(prevfloat(jump)), xs), findfirst(==(nextfloat(jump)), xs)
    F = cdf(baseline, -0.35)
    @test ys[left] ≈ pdf(baseline, -0.35) * 0.5 / F rtol = 1e-10
    @test ys[right] ≈ pdf(baseline, -0.35) * 0.5 / (1 - F) rtol = 1e-10
    # The wrapper evaluates the tilt at (x − μ)/σ, which rounds: moved by 1, the jump of a tilt at
    # −1.6 lies between −0.6 and the next number, not at 1 + (−1.6). Each point is moved onto its
    # jump, so that the numbers next to it carry the two limits of the tilt there, scaled. Before,
    # 7 of these 24 points missed, and the step was drawn as a slope a grid step wide.
    three = tilt(baseline, [0.15, 0.5, 0.85] => [-1.6, -0.35, 0.9])
    function sides(f, x, v, σ)
        a, b = pdf(three, prevfloat(v)) / abs(σ), pdf(three, nextfloat(v)) / abs(σ)
        σ < 0 && ((a, b) = (b, a))
        return isapprox(pdf(f, prevfloat(x)), a; rtol = 1e-10) && isapprox(pdf(f, nextfloat(x)), b; rtol = 1e-10)
    end
    for (μ, σ) in ((1.0, 1.0), (1.7, 1.0), (2.0, -3.0), (0.1, 1 / 3), (-0.7, 0.123456789), (1e3, 7.1),
                   (0.3, -0.37), (-2.3, 2.9))
        @test [sides(μ + σ * three, x, v, σ) for (x, v) in zip(_jump_points(μ + σ * three), three.values)] == trues(3)
    end
    @test _jump_points(location_shift(three, 0.65)) == [-0.6, 0.65, 1.9]

    # The grid, plus the two neighbours of each jump inside the range — and only those.
    xs = _curve_points(crunch, -6.0, 8.0, 15)
    @test issorted(xs) && allunique(xs)
    @test length(xs) == 17 && first(xs) == -6.0 && last(xs) == 8.0
    @test prevfloat(-0.35) in xs && nextfloat(-0.35) in xs
    @test _curve_points(crunch, 0.0, 8.0, 15) == collect(range(0.0, 8.0; length = 15))
    @test_throws ArgumentError _curve_points(crunch, 0.0, 8.0, 1)

    # So a jump is drawn as a step: the two points next to it carry the two sides of the density,
    # here the baseline's scaled by 0.5/F(−0.35) below and by 0.5/(1 − F(−0.35)) above.
    xs, ys = _curve(pdf, crunch, -6.0, 8.0, 15)
    below, above = findfirst(==(prevfloat(-0.35)), xs), findfirst(==(nextfloat(-0.35)), xs)
    @test above == below + 1
    F = cdf(baseline, -0.35)
    @test ys[below] ≈ pdf(baseline, -0.35) * 0.5 / F rtol = 1e-10
    @test ys[above] ≈ pdf(baseline, -0.35) * 0.5 / (1 - F) rtol = 1e-10
    @test ys[below] > 10 * ys[above]
    # The cumulative distribution function is continuous there.
    _, Fs = _curve(cdf, crunch, -6.0, 8.0, 15)
    @test Fs[below] ≈ 0.5 atol = 1e-12
    @test Fs[above] ≈ 0.5 atol = 1e-12
    # A density unbounded at the end of its support: no point is added next to the end, and the
    # value that is not finite, where the grid falls on it, is left out.
    xs, ys = _curve(pdf, Gamma(0.5, 1), -1.0, 3.0, 9)
    @test xs == -1.0:0.5:3.0
    @test count(isnan, ys) == 1 && isnan(ys[findfirst(iszero, xs)])
    @test all(iszero, ys[xs .< 0]) && maximum(filter(!isnan, ys)) < 1

    # Range: given, or the widest 1st-to-99th percentile range.
    @test _plot_limits([baseline, crunch], (-6, 8)) === (-6.0, 8.0)
    lo, hi = _plot_limits([baseline, crunch], nothing)
    @test lo == quantile(crunch, 0.01) < quantile(baseline, 0.01)
    @test hi == quantile(baseline, 0.99)
    @test_throws ArgumentError _plot_limits([baseline], (8, -6))
    @test_throws ArgumentError _plot_limits([baseline], (0, Inf))
    @test_throws ArgumentError _plot_limits([baseline], (0, 1, 2))

    @test _labelled("Baseline" => baseline) == ("Baseline", baseline)
    @test _labelled(:b => baseline) == ("b", baseline)
    @test _labelled(baseline) == (nothing, baseline)
    @test_throws ArgumentError _labelled(1.0)

    # A distribution of one variable in a multivariate type is drawn by its marginal.
    using ScenarioSynthesis: _univariate
    @test _univariate(crunch) === crunch
    @test _univariate(MvNormal([0.5], fill(4.0, 1, 1))) == Normal(0.5, 2.0)
    mix = MixtureModel([MvNormal([0.0], ones(1, 1)), MvNormal([1.0], ones(1, 1))], [0.3, 0.7])
    @test cdf(_univariate(mix), 0.4) ≈ 0.3 * cdf(Normal(), 0.4) + 0.7 * cdf(Normal(1, 1), 0.4)
    @test_throws "marginal is not known" _univariate(MvTDist(3.0, [0.0], ones(1, 1)))
end

@testitem "Plots: regions of highest density" tags = [:plots, :copula] begin
    using Distributions
    using ScenarioSynthesis: _contour_data, _contour_limits, _density_grid, _joint_limits,
                             _labelled_joint, _region_levels, _variable_label

    # Two independent standard normal variables: the region of highest density that holds the
    # probability p is a disc, on whose edge the density is (1 − p) / 2π.
    normal = GaussianCopulaDistribution([Normal(), Normal()], 0.0)
    xs, ys, density, levels = _contour_data(normal, ((-6.0, 6.0), (-6.0, 6.0)), (0.5, 0.9), 400)
    @test size(density) == (400, 400) && xs == ys
    @test levels ≈ [0.1, 0.5] ./ (2π) rtol = 0.01                       # lowest first
    @test issorted(levels)
    # The same from the density of any joint distribution, node by node.
    mvn = MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])
    # Each node to 1e-10 of itself: `≈` on the matrices compared the norm of the difference, and
    # the values span 3.7e-17 to 0.16.
    @test all(isapprox.(_density_grid(mvn, xs[1:40:end], ys[1:40:end]), density[1:40:end, 1:40:end]; rtol = 1e-10))
    correlated = GaussianCopulaDistribution([Normal(0, 1), Normal(0, 2)], 0.5)
    @test all(isapprox.(_density_grid(correlated, [0.3, -1.0], [0.5]),
                        [pdf(MvNormal(zeros(2), [1.0 1.0; 1.0 4.0]), [x, 0.5]) for x in [0.3, -1.0], _ in 1:1];
                        rtol = 1e-10))

    # Levels from a table of densities: the cells are taken from the highest down.
    pad(t) = [zeros(1, size(t, 2) + 2); zeros(size(t, 1)) t zeros(size(t, 1)); zeros(1, size(t, 2) + 2)]
    table = pad([4.0 1.0; 3.0 2.0])
    @test _region_levels(table, 0.1, (0.4, 0.7, 0.95)) == [4.0, 3.0, 1.0]
    @test _region_levels(pad([4.0 NaN; 3.0 Inf]), 0.1, (0.4,)) == [4.0]
    @test_throws ArgumentError _region_levels(table, 0.05, (0.9,))        # the table holds half
    @test_throws ArgumentError _region_levels(table, 0.1, (1.0,))
    # A region that reaches the edge of the table goes on beyond it: refused, though the table
    # holds the probability.
    edge = pad([4.0 0.0; 3.0 2.0])
    edge[1, 2] = 1.0
    @test _region_levels(edge, 0.1, (0.7,)) == [3.0]
    @test_throws ArgumentError _region_levels(edge, 0.1, (0.95,))
    # Cells that add up to more than the whole distribution, or to less than the range holds for
    # certain (the fourth argument), do not resolve the density: refused, whatever the levels.
    err = try _region_levels(table, 0.11, (0.4,)) catch e; e end
    @test err isa ArgumentError && occursin("too coarse", err.msg)
    @test _region_levels(table, 0.1, (0.4,), 0.99) == [4.0]
    err = try _region_levels(table, 0.05, (0.9,), 0.9) catch e; e end
    @test err isa ArgumentError && occursin("too coarse", err.msg) && !occursin("range of the plot holds", err.msg)
    # A range too narrow for the region asked for says so.
    err = try _contour_data(normal, ((-1.0, 1.0), (-1.0, 1.0)), (0.9,), 100) catch e; e end
    @test err isa ArgumentError && occursin("widen `limits`", err.msg)
    @test_throws ArgumentError _contour_data(normal, ((-6.0, 6.0), (-6.0, 6.0)), (0.5,), 5)
    # So is a range that holds more than the probability but cuts the region: 93 percent of
    # this distribution, and a level 47 percent too low for the region of 90 percent.
    shifted = GaussianCopulaDistribution([Normal(0, 1), Normal(1, 2)], 0.0)
    err = try _contour_data(shifted, ((-1.5, 8.0), (-15.0, 17.0)), (0.9,), 200) catch e; e end
    @test err isa ArgumentError && occursin("widen `limits`", err.msg)
    # The default range runs from the 1st to the 99th percentile, ±2.33 standard deviations, and
    # the region of 95 percent of a normal reaches 2.45: that range is widened until it fits,
    # with as many more points as it is wider, and the level is then right.
    @test_throws ArgumentError _contour_data(normal, _joint_limits([normal], nothing), (0.95,), 200)
    span, n = _contour_limits([normal], nothing, (0.95,), 200)
    @test span[1][1] < -2.45 && span[1][2] > 2.45 && span[2][1] < -2.45 && span[2][2] > 2.45
    @test n == 300                                                       # 1.5 times as wide
    @test only(_contour_data(normal, span, (0.95,), n)[4]) ≈ 0.05 / (2π) rtol = 0.01
    @test _contour_limits([normal], nothing, (0.5, 0.9), 200) == (_joint_limits([normal], nothing), 200)
    # Only the sides that cut a region move: here the upper end of the second variable.
    skewed = GaussianCopulaDistribution([SkewT(0.0, 1.0, 0.0, 3.0), SkewT(0.0, 1.0, -2.0, 3.0)], 0.4)
    default = _joint_limits([skewed], nothing)
    widened, n = _contour_limits([skewed], nothing, (0.9,), 200)
    @test widened[1] == default[1] && widened[2][1] == default[2][1] && widened[2][2] > default[2][2]
    @test length(_contour_data(skewed, widened, (0.9,), n)[4]) == 1
    # Given ranges are kept as they are, and refused when drawn if they cut a region.
    @test _contour_limits([normal], ((-1, 2), (0, 3)), (0.9,), 200) === (((-1.0, 2.0), (0.0, 3.0)), 200)

    # Ranges: given, or from the marginals.
    wide = GaussianCopulaDistribution([Normal(0, 1), Normal(10, 2)], 0.3)
    span = _joint_limits([normal, wide], nothing)
    @test span[1] == (quantile(Normal(), 0.01), quantile(Normal(), 0.99))
    @test span[2] == (quantile(Normal(), 0.01), quantile(Normal(10, 2), 0.99))
    @test _joint_limits([normal], ((-1, 2), (0, 3))) === ((-1.0, 2.0), (0.0, 3.0))
    @test _joint_limits([mvn], nothing)[1] == span[1]                    # a normal has marginals too
    @test_throws ArgumentError _joint_limits([normal], (-1, 2))
    @test_throws ArgumentError _joint_limits([normal], ((2, -1), (0, 3)))
    @test_throws ArgumentError _joint_limits([Normal()], nothing)
    @test_throws ArgumentError _joint_limits([MvTDist(4.0, zeros(2), [1.0 0.0; 0.0 1.0])], nothing)
    three = GaussianCopulaDistribution([Normal(), Normal(), Normal()], [1.0 0 0; 0 1 0; 0 0 1])
    @test_throws ArgumentError _joint_limits([three], nothing)

    @test _labelled_joint("Baseline" => normal) == ("Baseline", normal)
    @test _labelled_joint(normal) == (nothing, normal)
    @test_throws ArgumentError _labelled_joint(Normal())
    @test _variable_label("2") == "Variable 2"
    @test _variable_label("GDP growth") == "GDP growth"
end

@testitem "Plots: regions of highest density, heavy tails and coarse grids" tags = [:plots, :copula] begin
    using Distributions, StableRNGs
    using ScenarioSynthesis: _contour_data, _contour_limits, _joint_limits, _MAX_POINTS, _WIDEN_MAX

    # The probability of the region above `level`, on draws.
    function held(d, level, draws)
        x = rand(StableRNG(1), d, draws)
        return count(i -> pdf(d, x[:, i]) >= level, axes(x, 2)) / size(x, 2)
    end
    width(span, k) = span[k][2] - span[k][1]
    heavy(ν, ρ) = GaussianCopulaDistribution([SkewT(0.0, 1.0, 0.0, ν), SkewT(0.0, 1.0, 3.0, ν)], ρ)

    # Cauchy marginals: the region of 99 percent reaches hundreds of scales out. The default
    # range was widened to ±161 on 200 points, cells of 1.6 over a peak of width 1, and the level
    # drawn was 900 times too high: an outline that held 82 percent. The range is now widened
    # with as many more points as it is wider, to ten times the default width, and refused
    # beyond.
    cauchy = heavy(1.0, 0.0)
    err = try _contour_limits([cauchy], nothing, (0.99,), 200) catch e; e end
    @test err isa ArgumentError && occursin("10 times as wide", err.msg)
    # That range given is refused. On 200 points its cells add up to 117 percent of the
    # distribution and the region covers 32 of them; on the 1225 points that such a region now
    # gets, it reaches the edge of the range. On 400 points the cells miss the peak and find 97
    # percent where the range holds more than 99; the error says so, not that the range holds 97
    # percent.
    wide = ((-161.1, 161.1), (-130.9, 191.3))
    err = try _contour_data(cauchy, wide, (0.99,), 200) catch e; e end
    @test err isa ArgumentError && occursin("edge of the range", err.msg)
    err = try _contour_data(cauchy, wide, (0.99,), 400) catch e; e end
    @test err isa ArgumentError && occursin("too coarse", err.msg)
    @test !occursin("range of the plot holds", err.msg)
    # The same for a grid of 200 points on ±1200 that finds 3 percent of a distribution.
    err = try _contour_data(heavy(1.5, 0.3), ((-1200.0, 1200.0), (-1200.0, 1200.0)), (0.995,), 200) catch e; e end
    @test err isa ArgumentError && occursin("too coarse", err.msg)

    # Where the regions fit, they are drawn right, on cells no larger than those of the default
    # range. A range of at most four times the default width refused the last three; widened on
    # 200 points, it had drawn the first two of them right and the third at 98.65 percent. They
    # take 1261, 1890 and 1051 points.
    for (ν, ρ, p, draws, tol) in ((1.0, 0.3, 0.95, 100_000, 0.002), (2.0, 0.3, 0.99, 100_000, 0.002),
                                  (3.0, 0.3, 0.999, 10_000, 4 * sqrt(0.999 * 0.001 / 10_000)),
                                  (2.5, 0.3, 0.999, 10_000, 4 * sqrt(0.999 * 0.001 / 10_000)),
                                  (1.5, 0.0, 0.99, 20_000, 4 * sqrt(0.99 * 0.01 / 20_000)))
        joint = heavy(ν, ρ)
        default = _joint_limits([joint], nothing)
        widened, points = _contour_limits([joint], nothing, (p,), 200)
        @test 200 < points <= _MAX_POINTS
        @test all(k -> width(widened, k) / (points - 1) <= width(default, k) / 199 * (1 + 1e-12), 1:2)
        @test all(k -> width(widened, k) <= _WIDEN_MAX * width(default, k) * (1 + 1e-12), 1:2)
        @test held(joint, only(_contour_data(joint, widened, (p,), points)[4]), draws) ≈ p atol = tol
    end
    # Asked for more than 200 points, the range grows as far as for 200, on no more than 2000
    # points: it took 3997 points for the region of 2 degrees of freedom at 99 percent with
    # 1000 asked for.
    span2, n2 = _contour_limits([heavy(2.0, 0.3)], nothing, (0.99,), 1000)
    @test n2 == _MAX_POINTS
    @test all(k -> width(span2, k) <= _WIDEN_MAX * width(_joint_limits([heavy(2.0, 0.3)], nothing), k), 1:2)
end

@testitem "Plots: regions of highest density, marginals with jumps" tags = [:plots, :copula] begin
    using Distributions, QuadGK, StableRNGs
    using ScenarioSynthesis: _contour_data, _contour_grid, _contour_limits, _grid_axis, _jump_points

    # A marginal with jumps (a tilt, the end of a bounded support) and a standard normal, with no
    # correlation: the region above the level ℓ holds ∫ f(x) P(φ(Y) ≥ ℓ / f(x)) dx, where
    # P(φ(Y) ≥ c) = 2Φ(√(−2 log(c √(2π)))) − 1.
    function held(m, level)
        inner(x) = (f = pdf(m, x); c = level / f * sqrt(2π); f > 0 && c < 1 ? f * (2 * cdf(Normal(), sqrt(-2 * log(c))) - 1) : 0.0)
        knots = filter(isfinite, vcat(_jump_points(m), minimum(m), maximum(m), quantile(m, 1e-12), quantile(m, 1 - 1e-12)))
        return quadgk(inner, sort!(unique!(knots))...; rtol = 1e-10)[1]
    end

    # An even grid took the density at a node for the whole of its cell, also where a jump cut
    # the cell: half a cell times the jump in each such cell. For the credit crunch as a marginal
    # the region of 95 percent held 94.1 and that of 99.9 held 99.0; for a half-normal that of 99.9
    # held 99.5. The grid now has a point on each side of every jump, and each node stands for the
    # part of the outcome nearer to it, on its side.
    crunch = tilt(SkewT(1.3, 1.146, 0.0, 50.0), 0.5 => -0.35)
    for m in (crunch, Exponential(1.0), truncated(Normal(), 0.0, Inf))
        joint = GaussianCopulaDistribution([m, Normal()], 0.0)
        for probs in ((0.5, 0.9), (0.95,), (0.999,))
            span, n = _contour_limits([joint], nothing, probs, 200)
            for (p, level) in zip(sort(collect(probs); rev = true), _contour_data(joint, span, probs, n)[4])
                @test held(m, level) ≈ p atol = min(0.002, 0.2 * (1 - p))
            end
        end
    end

    # The points of an axis: a thousandth of a step on each side of a jump. Once for the bound of
    # a truncated normal, which is a jump and an end of its support; none next to a density
    # unbounded at a point, as a gamma with shape 1/2 is at 0.
    h = 4 / 199
    xs = _grid_axis(truncated(Normal(), 0.0, Inf), -1.0, 3.0, 200)
    @test length(xs) == 202 && -h / 1000 in xs && h / 1000 in xs
    @test _grid_axis(Gamma(0.5), -1.0, 3.0, 200) == collect(range(-1.0, 3.0; length = 200))
    @test _grid_axis(nothing, -1.0, 3.0, 200) == collect(range(-1.0, 3.0; length = 200))
    # Each node of the grid stands for the cell around it: the areas add up to the range and half
    # a step beyond it on every side.
    _, _, _, area = _contour_grid(GaussianCopulaDistribution([crunch, Normal()], 0.0), ((-4.0, 5.5), (-3.5, 3.5)), 300)
    @test size(area) == (302, 300)
    @test sum(area) ≈ (9.5 + 9.5 / 299) * (7 + 7 / 299) rtol = 1e-12

    # A range given from the end of a support: its first node has the density 0 and stood for
    # half a cell inside. The cells of an exponential from 0 added up to 98.0 percent and the
    # grid was refused; 0.3.0 drew regions of 50 and 90 percent that held 51.6 and 92.0. There is
    # now the point inside there too.
    @test _grid_axis(Exponential(1.0), 0.0, 8.0, 200) == sort!(vcat(range(0.0, 8.0; length = 200), 8 / 199 / 1000))
    for (m, box) in ((Exponential(1.0), ((0.0, 8.0), (-4.0, 4.0))), (truncated(Normal(), 0.0, Inf), ((0.0, 4.0), (-4.0, 4.0))))
        from_end = _contour_data(GaussianCopulaDistribution([m, Normal()], 0.0), box, (0.5, 0.9), 200)[4]
        @test held(m, from_end[1]) ≈ 0.9 atol = 0.002
        @test held(m, from_end[2]) ≈ 0.5 atol = 0.002
    end

    # With correlation 0.3 the region of 90 percent of an exponential and a normal runs along the
    # end of the support, down towards −∞, in a spike of no mass. The point next to the jump sees
    # it, and a range that it reaches is refused; an even grid missed it, and its outlines held
    # 48.7 and 88.6 percent. Half a unit lower the range is drawn right.
    spike = GaussianCopulaDistribution([Exponential(1.0), Normal()], 0.3)
    w = 7 / 199
    err = try _contour_data(spike, ((-1.0 + w / 2, 6.0 + w / 2), (-3.5, 3.5)), (0.5, 0.9), 200) catch e; e end
    @test err isa ArgumentError && occursin("edge of the range", err.msg)
    spike_levels = _contour_data(spike, ((-1.0 + w / 2, 6.0 + w / 2), (-4.0, 3.5)), (0.5, 0.9), 200)[4]
    draws = rand(StableRNG(1), spike, 100_000)
    on_draws = [pdf(spike, draws[:, i]) for i in axes(draws, 2)]
    @test count(>=(spike_levels[1]), on_draws) / length(on_draws) ≈ 0.9 atol = 0.003
    @test count(>=(spike_levels[2]), on_draws) / length(on_draws) ≈ 0.5 atol = 0.005
end

@testitem "Plots: regions of highest density, a narrow density next to a wide one" tags = [:plots, :copula] begin
    using Distributions
    using ScenarioSynthesis: _contour_data, _contour_limits

    # Drawn together, distributions share a range, and a narrow one gets the cells of the range
    # of a wide one. On 200 points the regions of half and of 90 percent of a normal ten times
    # narrower held 50.7 and 89.9 percent, of one twenty times narrower 49.0 and 88.4, of one
    # fifty times narrower 57.8 and 93.6; the sums of the cells were right. Its grid now gets as
    # many more points as give every region 1000 cells, up to 2000 in each direction, and is
    # refused beyond. For a bivariate normal the region above ℓ holds 1 − 2πσ₁σ₂√(1 − ρ²) ℓ.
    wide = GaussianCopulaDistribution([Normal(0.0, 5.0), Normal(0.0, 5.0)], 0.0)
    for σ in (0.5, 0.25)
        narrow = GaussianCopulaDistribution([Normal(1.0, σ), Normal(-1.0, σ)], 0.3)
        span, n = _contour_limits([wide, narrow], nothing, (0.5, 0.9), 200)
        @test n == 200
        xs, _, _, levels = _contour_data(narrow, span, (0.5, 0.9), n)
        @test length(xs) > 200
        @test 1 - 2π * σ^2 * sqrt(1 - 0.3^2) * levels[1] ≈ 0.9 atol = 0.0025
        @test 1 - 2π * σ^2 * sqrt(1 - 0.3^2) * levels[2] ≈ 0.5 atol = 0.0025
    end
    tiny = GaussianCopulaDistribution([Normal(1.0, 0.1), Normal(-1.0, 0.1)], 0.3)
    shared, points = _contour_limits([wide, tiny], nothing, (0.5, 0.9), 200)
    err = try _contour_data(tiny, shared, (0.5, 0.9), points) catch e; e end
    @test err isa ArgumentError && occursin("cells", err.msg)
    # The wide one keeps its 200 points.
    @test length(_contour_data(wide, shared, (0.5, 0.9), points)[1]) == 200
end

@testitem "Plots: the Makie extension" tags = [:plots] begin
    # Before a backend is loaded the functions have no methods, and the error says what to do.
    # The hint exists only while the extension is absent: if an earlier item has loaded Makie,
    # the check runs in a fresh process instead of being skipped without a word.
    if Base.get_extension(ScenarioSynthesis, :ScenarioSynthesisMakieExt) === nothing
        err = try plot_synthesis(nothing) catch e; e end
        @test err isa MethodError
        @test occursin("Makie backend", sprint(showerror, err))
    else
        script = """
            using ScenarioSynthesis
            err = try plot_synthesis(nothing) catch e; e end
            print(err isa MethodError && occursin("Makie backend", sprint(showerror, err)))
            """
        fresh = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
        @test read(fresh, String) == "true"
    end

    using CairoMakie
    using Distributions
    @test Base.get_extension(ScenarioSynthesis, :ScenarioSynthesisMakieExt) isa Module

    axes_of(fig) = filter(x -> x isa Axis, fig.content)
    curves(ax) = count(p -> p isa Lines, ax.scene.plots)
    legends(fig) = count(x -> x isa Legend, fig.content)
    # A figure must also render: the file is written and is a PNG.
    function renders(fig)
        file = joinpath(mktempdir(), "figure.png")
        save(file, fig)
        return read(file)[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]
    end

    tb = ScenarioSynthesis.Tealbook.dec2007
    reference = fit_skewt(tb.outlook_at_risk).distribution
    baseline = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution
    crunch = tilt(baseline, 0.5 => -0.35)

    # Densities and cumulative distribution functions of any distributions.
    for plot in (plot_densities, plot_cdfs)
        fig = plot("Reference" => reference, "Baseline" => baseline, crunch)
        @test fig isa Figure
        ax = only(axes_of(fig))
        @test curves(ax) == 3
        @test legends(fig) == 1
        @test renders(fig)
        @test legends(plot(reference, baseline)) == 0                   # nothing labelled: no legend
    end
    # The range is the one asked for, and keywords reach the axis and the lines.
    fig = plot_densities("Baseline" => baseline; limits = (-6, 8), axis = (; xlabel = "Growth"),
                         figure = (; size = (500, 300)), color = :black)
    ax = only(axes_of(fig))
    @test ax.xlabel[] == "Growth"
    @test (ax.limits[][1]...,) == (-6.0, 8.0)
    @test renders(fig)
    # Into an axis of one's own, one call for each curve.
    fig = Figure()
    ax = Axis(fig[1, 1])
    drawn = plot_densities!(ax, "Baseline" => baseline; limits = (-6, 8))
    @test length(drawn) == 1 && only(drawn) isa Lines
    plot_cdfs!(ax, crunch, reference; limits = (-6, 8), linestyle = :dash)
    @test curves(ax) == 3
    @test_throws ArgumentError plot_densities()
    @test_throws ArgumentError plot_densities(1.0)
    @test_throws ArgumentError plot_cdfs!(ax)

    # The synthesis against its reference: two panels of four curves each, one legend.
    result = synthesize(reference, baseline, tb.scenarios)
    fig = plot_synthesis(result; limits = (-6, 8))
    panels = axes_of(fig)
    @test length(panels) == 2
    @test all(ax -> curves(ax) == 4, panels)
    @test legends(fig) == 1
    @test renders(fig)
    @test renders(plot_synthesis(result))                               # range chosen by itself

    # The scenarios against the baseline: one panel for each component but the baseline.
    fig = plot_scenarios(result; limits = (-6, 8))
    panels = axes_of(fig)
    @test length(panels) == length(result.densities) - 1 == 7
    @test all(ax -> curves(ax) == 2, panels)
    @test [ax.title[] for ax in panels] == result.names[2:end]
    @test panels[2].subtitle[] == "weight 0.08"                         # Credit crunch, Table 4
    @test renders(fig)
    # From scenarios that are not yet densities, and from distributions.
    fig = plot_scenarios(baseline, [tb.scenarios[1:2]; Normal(0, 1)]; ncols = 3)
    panels = axes_of(fig)
    @test [ax.title[] for ax in panels] == ["Greater housing correction", "Credit crunch", "Scenario 3"]
    @test renders(fig)
    @test_throws ArgumentError plot_scenarios(baseline, Scenario[])
    @test_throws "takes a collection of scenarios" plot_scenarios(baseline, tb.scenarios[1])
    @test_throws ArgumentError plot_scenarios(result; ncols = 0)

    # A synthesis without a baseline: the two panels without a curve for one, and a panel for
    # every scenario, over the reference.
    using Printf: @sprintf
    labels(ax) = [p.label[] for p in ax.scene.plots if p isa Lines]
    alone = synthesize(reference, [Scenario("Low", SkewT(0.5, 1.2, 0.0, 50.0)), Scenario("High", SkewT(2.5, 1.2, 0.0, 50.0))])
    fig = plot_synthesis(alone)
    panels = axes_of(fig)
    @test length(panels) == 2
    @test all(ax -> labels(ax) == ["Reference", "Synthesis, posterior mode", "Synthesis, maximum likelihood"], panels)
    @test legends(fig) == 1
    @test renders(fig)
    @test renders(plot_synthesis(alone; limits = (-6, 8)))
    fig = plot_scenarios(alone)
    panels = axes_of(fig)
    @test [ax.title[] for ax in panels] == ["Low", "High"]
    @test all(ax -> labels(ax) == ["Reference", "Scenario"], panels)
    @test [ax.subtitle[] for ax in panels] == [@sprintf("weight %.2f", w) for w in alone.mode.weights]
    @test renders(fig)
    # With a baseline the curve behind each scenario is the baseline's, as before.
    @test labels(axes_of(plot_scenarios(result))[1]) == ["Baseline", "Scenario"]

    # One variable in a multivariate type, drawn by its marginal. `plot_synthesis` failed with a
    # MethodError, and `plot_scenarios` refused one variable as not one or two.
    using StableRNGs
    p, alternative = MvNormal([0.0], ones(1, 1)), MvNormal([0.5], ones(1, 1))
    one_variable = synthesize(p, p, [alternative]; backstop = false, method = MonteCarlo(500; rng = StableRNG(1)))
    fig = plot_synthesis(one_variable)
    @test length(axes_of(fig)) == 2
    @test all(ax -> curves(ax) == 4, axes_of(fig))
    @test renders(fig)
    fig = plot_scenarios(one_variable)
    @test curves(only(axes_of(fig))) == 2
    @test renders(fig)
    @test renders(plot_scenarios(p, [alternative]))
    # A scenario of other variables than the baseline is refused. One of two variables against a
    # baseline of one was drawn by its first marginal, the second variable dropped unsaid; one of
    # three against a baseline of two stopped in the contours.
    wide = MvNormal([0.0, 100.0], [1.0 0.0; 0.0 1.0])
    @test_throws "a scenario of 2 variables for a baseline of 1" plot_scenarios(p, [wide])
    pair = MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])
    trio = MvNormal(zeros(3), [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0])
    @test_throws "a scenario of 3 variables for a baseline of 2" plot_scenarios(pair, [trio])
    # The same distributions given as a `Scenario`: `scenario_density` returned them as they were,
    # and the first was drawn by its first marginal.
    named = Scenario("Two vars", wide)
    @test_throws "a scenario \"Two vars\" of 2 variables for a baseline of 1" scenario_density(p, named)
    @test_throws "a scenario \"Two vars\" of 2 variables for a baseline of 1" plot_scenarios(p, [named])
    @test_throws "a scenario \"Three\" of 3 variables for a baseline of 2" plot_scenarios(pair, [Scenario("Three", trio)])
    @test scenario_density(pair, Scenario("Same", pair)) === pair
end

@testitem "Plots: two variables" tags = [:plots, :copula, :joint] begin
    using CairoMakie
    using Distributions

    axes_of(fig) = filter(x -> x isa Axis, fig.content)
    count_of(T, ax) = count(p -> p isa T, ax.scene.plots)
    legends(fig) = count(x -> x isa Legend, fig.content)
    function renders(fig)
        file = joinpath(mktempdir(), "figure.png")
        save(file, fig)
        return read(file)[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47]
    end

    reference = GaussianCopulaDistribution([SkewT(1.8, 1.4, -0.6, 6.0), Normal(2.1, 0.9)], 0.3)
    baseline = GaussianCopulaDistribution([Normal(2.0, 1.0), Normal(2.0, 0.7)], 0.3)
    scenarios = [Scenario("Recession"; median = [-0.5, 1.6], method = :shift),
                 Scenario("Boom"; median = [3.2, 2.4], method = :shift),
                 Scenario("Stagflation"; median = [1.0, 3.0], method = :shift)]

    # Outlines of the regions of highest density: one contour plot for each distribution.
    fig = plot_contours("Reference" => reference, "Baseline" => baseline, location_shift(baseline, [3.2, 2.4]))
    ax = only(axes_of(fig))
    @test count_of(Contour, ax) == 3
    @test legends(fig) == 1                                              # the two that are named
    @test renders(fig)
    @test legends(plot_contours(reference)) == 0
    fig = plot_contours("Baseline" => baseline; limits = ((-2, 6), (0, 4)), probs = (0.5,),
                        axis = (; xlabel = "Growth"), linestyle = :dash)
    ax = only(axes_of(fig))
    @test ax.xlabel[] == "Growth"
    @test (ax.limits[][1]...,) == (-2.0, 6.0) && (ax.limits[][2]...,) == (0.0, 4.0)
    @test renders(fig)
    # Any joint distribution with a density, given the range.
    @test renders(plot_contours(MvTDist(4.0, zeros(2), [1.0 0.3; 0.3 1.0]); limits = ((-4, 4), (-4, 4))))
    # No region asked for is refused with a reason. The levels were an empty vector, which Makie
    # refused with an error of its own about iso values, in each of the three plots.
    @test_throws "at least one probability" plot_contours(baseline; probs = Float64[])
    @test_throws "at least one probability" plot_contours(baseline; probs = (), limits = ((-2, 6), (0, 4)))
    @test_throws "at least one probability" plot_scenarios(baseline, scenarios; probs = Float64[])
    # A region of 95 percent reaches beyond the 1st and 99th percentiles of the marginals: the
    # range chosen by itself is widened to hold it, and the same range given is refused.
    fig = plot_contours(baseline; probs = (0.5, 0.95))
    ax = only(axes_of(fig))
    @test ax.limits[][1][1] < 2 - 2.45 && ax.limits[][1][2] > 2 + 2.45
    @test ax.limits[][2][1] < 2 - 2.45 * 0.7 && ax.limits[][2][2] > 2 + 2.45 * 0.7
    @test renders(fig)
    default = ((2 - 2.33, 2 + 2.33), (2 - 2.33 * 0.7, 2 + 2.33 * 0.7))
    @test_throws ArgumentError plot_contours(baseline; probs = (0.5, 0.95), limits = default)
    # Into an axis of one's own.
    fig = Figure()
    ax = Axis(fig[1, 1])
    drawn = plot_contours!(ax, reference, baseline; limits = ((-3, 7), (0, 4.5)))
    @test length(drawn) == 2 && all(p -> p isa Contour, drawn)
    @test_throws ArgumentError plot_contours()
    @test_throws ArgumentError plot_contours(Normal())
    @test_throws ArgumentError plot_contours!(ax)

    # A synthesis of two variables: the joint densities, and the densities of each variable.
    result = synthesize(reference, baseline, scenarios; backstop = false, variables = ["Growth", "Inflation"])
    fig = plot_synthesis(result)
    panels = axes_of(fig)
    @test length(panels) == 3
    @test [ax.title[] for ax in panels] == ["Growth", "Inflation", "Joint density"]
    @test count_of(Lines, panels[1]) == 4 && count_of(Lines, panels[2]) == 4
    @test count_of(Contour, panels[3]) == 3
    @test panels[3].xlabel[] == "Growth" && panels[3].ylabel[] == "Inflation"
    @test legends(fig) == 1
    @test renders(fig)
    @test renders(plot_synthesis(result; limits = ((-4, 7), (0, 4.5)), probs = (0.25, 0.5, 0.8)))
    # A range that does not hold the regions asked for is refused, not drawn wrong.
    @test_throws ArgumentError plot_synthesis(result; limits = ((1, 3), (1.5, 2.5)))
    @test_throws ArgumentError plot_synthesis(result; limits = (-4, 7, 1))
    @test_throws "at least one probability" plot_synthesis(result; probs = Float64[])
    # One range for two variables: the error says what is expected. It said "`limits` must be
    # (low, high); got -4".
    @test_throws "for each of the 2 variables" plot_synthesis(result; limits = (-4, 7))
    # The range chosen by itself holds them: wider for a region of 95 percent, in the joint
    # panel and in those of each variable.
    narrow, wide = axes_of(plot_synthesis(result)), axes_of(plot_synthesis(result; probs = (0.5, 0.95)))
    @test wide[3].limits[][1][1] < narrow[3].limits[][1][1] && wide[1].limits[][1] == wide[3].limits[][1]
    @test renders(plot_scenarios(result; probs = (0.95,)))

    # The scenarios over the baseline, each headed by its weight.
    fig = plot_scenarios(result; ncols = 3)
    panels = axes_of(fig)
    @test [ax.title[] for ax in panels] == ["Recession", "Boom", "Stagflation"]
    @test all(ax -> count_of(Contour, ax) == 2, panels)
    @test startswith(panels[1].subtitle[], "weight ")
    @test panels[1].ylabel[] == "Inflation" && panels[2].xlabel[] == "Growth"
    @test renders(fig)
    fig = plot_scenarios(baseline, scenarios[1:2])
    @test [ax.title[] for ax in axes_of(fig)] == ["Recession", "Boom"]
    @test axes_of(fig)[1].ylabel[] == "Variable 2"
    @test renders(fig)
    @test_throws ArgumentError plot_scenarios(baseline, Scenario[])

    # Without a baseline: the reference and the two syntheses for each variable, the reference
    # and the synthesis in the joint panel; every scenario over the reference.
    free = synthesize(reference, [location_shift(baseline, [-0.5, 1.6]), location_shift(baseline, [3.2, 2.4])];
                      variables = ["Growth", "Inflation"])
    fig = plot_synthesis(free)
    panels = axes_of(fig)
    @test [ax.title[] for ax in panels] == ["Growth", "Inflation", "Joint density"]
    @test count_of(Lines, panels[1]) == 3 && count_of(Lines, panels[2]) == 3
    @test count_of(Contour, panels[3]) == 2
    @test legends(fig) == 1
    @test renders(fig)
    fig = plot_scenarios(free)
    panels = axes_of(fig)
    @test [ax.title[] for ax in panels] == ["Scenario 1", "Scenario 2"]
    @test all(ax -> count_of(Contour, ax) == 2, panels)
    @test startswith(panels[2].subtitle[], "weight ")
    @test renders(fig)

    # Three variables: the densities of each, and no joint panel.
    R = [1.0 0.3 -0.2; 0.3 1.0 0.4; -0.2 0.4 1.0]
    three = GaussianCopulaDistribution([Normal(), Normal(), Normal()], R)
    using StableRNGs
    wide = synthesize(GaussianCopulaDistribution([Normal(0.2, 1.3), Normal(), Normal(0, 1.2)], R), three,
                      [Scenario("Up"; median = [1.0, 0.5, 0.0], method = :shift)]; backstop = false,
                      method = MonteCarlo(5000; rng = StableRNG(1)))
    fig = plot_synthesis(wide)
    panels = axes_of(fig)
    @test length(panels) == 3 && all(ax -> count_of(Lines, ax) == 4, panels)
    @test [ax.title[] for ax in panels] == ["Variable 1", "Variable 2", "Variable 3"]
    @test renders(fig)
    @test_throws ArgumentError plot_scenarios(wide)
end

@testitem "Plots: the figures of the paper" tags = [:plots, :replication] begin
    # scripts/paper_figures.jl is not part of the package. It is loaded into a module of its own
    # and run: every figure must be built and written.
    using CairoMakie
    script = joinpath(pkgdir(ScenarioSynthesis), "scripts", "paper_figures.jl")
    @test isfile(script)
    paper = Module(:PaperFigures)
    Base.include(paper, script)

    directory = mktempdir()
    output = IOBuffer()
    Core.eval(paper, :(main([$directory]; io = $output)))
    names = ["figure1", "figure2", "figure3_dec2007", "figure3_dec2018", "figure4", "figure5"]
    @test readdir(directory) == names .* ".png"
    @test all(name -> filesize(joinpath(directory, name * ".png")) > 10_000, names)
    @test split(String(take!(output)), '\n'; keepempty = false) == joinpath.(directory, names .* ".png")
end

@testitem "Plots: the figures of the second paper" tags = [:plots, :replication, :risks] begin
    # scripts/risks_figures.jl redraws the figures of the case study of the second paper. Like
    # the script for the first, it is loaded into a module of its own and run.
    using CairoMakie
    using Distributions
    script = joinpath(pkgdir(ScenarioSynthesis), "scripts", "risks_figures.jl")
    @test isfile(script)
    paper = Module(:RisksFigures)
    Base.include(paper, script)

    # The synthesis is drawn with the maximum-likelihood weights, as in the paper's figures
    # (methodology §14, item 13). Against the Tealbook reference of 2018 they are all on the
    # baseline, and the synthesis drawn in Figure 6 is the baseline.
    d = Core.eval(paper, :(densities_2018()))
    result = synthesize(d.tealbook, d.baseline, ScenarioSynthesis.RisksAndUncertainty.dec2018.scenarios;
                        backstop = false)
    drawn = Core.eval(paper, :synthesis_density)(result)
    @test probs(drawn) == result.mle.weights
    @test result.mle.weights[1] == 1
    @test probs(drawn) != result.mode.weights

    directory = mktempdir()
    output = IOBuffer()
    Core.eval(paper, :(main([$directory]; io = $output)))
    names = "risks_figure" .* string.(3:9)
    @test readdir(directory) == names .* ".png"
    @test all(name -> filesize(joinpath(directory, name * ".png")) > 10_000, names)
    @test split(String(take!(output)), '\n'; keepempty = false) == joinpath.(directory, names .* ".png")
end
