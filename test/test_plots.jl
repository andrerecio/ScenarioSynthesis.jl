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
