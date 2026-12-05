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
    @test _density_grid(mvn, xs[1:40:end], ys[1:40:end]) ≈ density[1:40:end, 1:40:end] rtol = 1e-10
    correlated = GaussianCopulaDistribution([Normal(0, 1), Normal(0, 2)], 0.5)
    @test _density_grid(correlated, [0.3, -1.0], [0.5]) ≈
          [pdf(MvNormal(zeros(2), [1.0 1.0; 1.0 4.0]), [x, 0.5]) for x in [0.3, -1.0], _ in 1:1] rtol = 1e-10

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
    using ScenarioSynthesis: _contour_data, _contour_grid, _contour_limits, _grid_mass_bounds,
                             _joint_limits

    # The probability of the region above `level`, on draws.
    function held(d, level)
        draws = rand(StableRNG(1), d, 100_000)
        return count(i -> pdf(d, draws[:, i]) >= level, axes(draws, 2)) / size(draws, 2)
    end
    width(span, k) = span[k][2] - span[k][1]
    heavy(ν, ρ) = GaussianCopulaDistribution([SkewT(0.0, 1.0, 0.0, ν), SkewT(0.0, 1.0, 3.0, ν)], ρ)

    # Cauchy marginals: the region of 99 percent reaches hundreds of scales out. The default
    # range was widened to ±161 on 200 points, cells of 1.6 over a peak of width 1, and the level
    # drawn was 900 times too high: an outline that held 82 percent. The range is now widened
    # with as many more points as it is wider, to four times the default width, and refused
    # beyond.
    cauchy = heavy(1.0, 0.0)
    err = try _contour_limits([cauchy], nothing, (0.99,), 200) catch e; e end
    @test err isa ArgumentError && occursin("4 times as wide", err.msg)
    # That range given, its grid is refused: the cells add up to 117 percent of the
    # distribution. On 400 points they miss the peak and find 97 percent where the range holds
    # more than 99; the error says so, not that the range holds 97 percent.
    wide = ((-161.1, 161.1), (-130.9, 191.3))
    err = try _contour_data(cauchy, wide, (0.99,), 200) catch e; e end
    @test err isa ArgumentError && occursin("too coarse", err.msg)
    err = try _contour_data(cauchy, wide, (0.99,), 400) catch e; e end
    @test err isa ArgumentError && occursin("too coarse", err.msg)
    @test !occursin("range of the plot holds", err.msg)
    # The same for a grid of 200 points on ±1200 that finds 3 percent of a distribution.
    err = try _contour_data(heavy(1.5, 0.3), ((-1200.0, 1200.0), (-1200.0, 1200.0)), (0.995,), 200) catch e; e end
    @test err isa ArgumentError && occursin("too coarse", err.msg)
    # 1.5 degrees of freedom: drawn at 98.7 percent for 99, now refused.
    @test_throws ArgumentError _contour_limits([heavy(1.5, 0.0)], nothing, (0.99,), 200)

    # Where the regions fit in four times the default range, they are drawn right, on cells no
    # larger than those of the default range. With 2 degrees of freedom the first variable
    # stops at four times its default width.
    for (ν, p) in ((1.0, 0.95), (2.0, 0.99))
        joint = heavy(ν, 0.3)
        default = _joint_limits([joint], nothing)
        widened, points = _contour_limits([joint], nothing, (p,), 200)
        @test points > 200
        @test all(k -> width(widened, k) / (points - 1) <= width(default, k) / 199, 1:2)
        @test all(k -> width(widened, k) <= 4 * width(default, k) * (1 + 1e-12), 1:2)
        @test held(joint, only(_contour_data(joint, widened, (p,), points)[4])) ≈ p atol = 0.002
    end
    d = heavy(2.0, 0.3)
    span, _ = _contour_limits([d], nothing, (0.99,), 200)
    @test width(span, 1) ≈ 4 * width(_joint_limits([d], nothing), 1) rtol = 1e-12

    # A jump puts up to half a cell times its size into the sum of a grid, more than half a
    # percent for a tilt as strong as the credit crunch: not taken for a coarse grid. Nor is the
    # jump of an exponential density at 0.
    crunch = tilt(SkewT(1.3, 1.146, 0.0, 50.0), 0.5 => -0.35)
    h = 7 / 199
    for (joint, limits, points) in ((GaussianCopulaDistribution([crunch, Normal()], 0.0), ((-4.0, 5.5), (-3.5, 3.5)), 300),
                                    (GaussianCopulaDistribution([Exponential(1.0), Normal()], 0.3),
                                     ((-1.0 + h / 2, 6.0 + h / 2), (-3.5, 3.5)), 200))
        _, _, density, cell = _contour_grid(joint, limits, points)
        least, _ = _grid_mass_bounds(joint, limits, points)
        sum_of_cells = sum(density) * cell
        @test sum_of_cells > 1.005 || sum_of_cells < least - 0.005
        @test length(_contour_data(joint, limits, (0.5, 0.9), points)[4]) == 2
    end
    # The allowance: half a cell times the jump, 1 for the exponential at 0. None next to a
    # density unbounded at a point, as a gamma with shape 1/2 is at 0.
    box = ((-1.0, 4.0), (-3.0, 3.0))
    exponential = GaussianCopulaDistribution([Exponential(1.0), Normal()], 0.0)
    @test _grid_mass_bounds(exponential, box, 200)[2] ≈ 0.005 + 5 / 199 / 2 rtol = 1e-12
    @test _grid_mass_bounds(GaussianCopulaDistribution([Gamma(0.5), Normal()], 0.0), box, 200)[2] == 0.005
end

@testitem "Plots: the Makie extension" tags = [:plots] begin
    # Before a backend is loaded the functions have no methods, and the error says what to do.
    if Base.get_extension(ScenarioSynthesis, :ScenarioSynthesisMakieExt) === nothing
        err = try plot_synthesis(nothing) catch e; e end
        @test err isa MethodError
        @test occursin("Makie backend", sprint(showerror, err))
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
    @test_throws ArgumentError plot_scenarios(result; ncols = 0)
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
