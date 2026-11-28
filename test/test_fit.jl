#! format: off
# Skew-t from a few percentiles: docs/method/methodology.md §5.2.

@testsnippet FitSetup begin
    using Distributions

    TB = ScenarioSynthesis.Tealbook
    within(a, b, tol) = size(a) == size(b) && all(abs.(a .- b) .<= tol)
    rmse_of(d, targets) = sqrt(sum(abs2, quantile.(d, first(targets)) .- last(targets)) / length(first(targets)))
end

@testitem "Fit: recovery of a known skew-t" tags = [:fit] setup = [FitSetup] begin
    probs = [0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95]
    for truth in (SkewT(0.5, 1.2, -1.5, 5.0), SkewT(2.0, 0.7, 2.0, 8.0), SkewT(-1.0, 3.0, 0.4, 3.0), SkewT(0.0, 1.0, 0.0, 4.0))
        fit = fit_skewt(probs => quantile.(truth, probs))
        @test fit isa SkewTFit
        @test fit.converged
        @test fit.rmse < 1e-8
        @test within(collect(params(fit.distribution)), collect(params(truth)), 1e-4)
        @test fit.fitted ≈ quantile.(fit.distribution, probs)
        @test within(fit.residuals, fit.targets .- fit.fitted, 1e-12)
        @test isempty(fit.fixed) && isempty(fit.at_bound)
        # Seven exact percentiles pin the tails down.
        @test fit.dof_interval[2] < 1.5 * fit.dof_interval[1]
    end

    # Any order of the percentiles, and either way of passing them.
    truth = SkewT(0.5, 1.2, -1.5, 5.0)
    q = quantile.(truth, probs)
    shuffled = [4, 1, 7, 2, 6, 3, 5]
    a = fit_skewt(probs[shuffled] => q[shuffled])
    b = fit_skewt(probs, q)
    @test a.probs == probs && a.targets == q
    @test params(a.distribution) == params(b.distribution)
end

@testitem "Fit: the densities of the paper" tags = [:fit, :replication] setup = [FitSetup] begin
    # Table 3 of the paper prints the fitted parameters to one decimal. The fit must reproduce the
    # percentiles at least as well as the published parameters do, and agree with them to that
    # decimal. (location, scale, shape, dof)
    cases = [(TB.dec2007.outlook_at_risk, (;),            TB.dec2007.published.reference),
             (TB.dec2007.baseline,        (dof = 50,),    TB.dec2007.published.baseline),
             (TB.dec2018.outlook_at_risk, (;),            TB.dec2018.published.reference),
             (TB.dec2018.tealbook_risk,   (;),            TB.dec2018.published.tealbook_reference),
             (TB.dec2018.baseline,        (dof = 50,),    TB.dec2018.published.baseline)]
    for (targets, fixed, published) in cases
        fit = fit_skewt(targets; fixed)
        @test fit.converged
        @test fit.rmse <= rmse_of(published, targets)
        @test within(collect(params(fit.distribution)), collect(params(published)), 0.051)
        @test fit.rmse ≈ rmse_of(fit.distribution, targets) atol = 1e-12
    end

    # References from five Outlook-at-Risk percentiles given to two decimals: reproduced to a
    # thousandth, with degrees of freedom between 3 and 3.5.
    for tb in (TB.dec2007, TB.dec2018, TB.dec2019)
        fit = fit_skewt(tb.outlook_at_risk)
        @test fit.rmse < 0.002
        @test 2.9 < dof(fit.distribution) < 3.5
        @test shape(fit.distribution) < 0                         # downside risk
        @test isempty(fit.at_bound)
        # The profile over the degrees of freedom has its minimum there, and neighbouring values
        # do visibly worse: these tails are identified by the percentiles.
        @test fit.profile.dof[argmin(fit.profile.rmse)] == 3.0
        @test fit.dof_interval[1] > 2.9 && fit.dof_interval[2] < 3.5
        @test length(fit.profile.dof) == length(fit.profile.rmse) == length(fit.profile.shape) == 11
        @test !occursin("weakly identified", sprint(show, MIME"text/plain"(), fit))
    end

    # The Tealbook's own risk assessment (one decimal) is light-tailed: the fit runs into the
    # bound of 50 degrees of freedom, and almost any tail weight fits as well.
    light = fit_skewt(TB.dec2018.tealbook_risk; tolerance = 0.05)
    @test dof(light.distribution) == 50 && light.at_bound == [:dof]
    @test light.dof_interval == (8.0, 50.0)
    @test occursin("weakly identified", sprint(show, MIME"text/plain"(), light))
    @test issorted(light.profile.rmse; rev = true)               # the more normal the better

    # Baselines: three percentiles, degrees of freedom fixed at 50, so the fit is exact.
    for tb in (TB.dec2007, TB.dec2018, TB.dec2019)
        exact = fit_skewt(tb.baseline; fixed = (dof = 50,))
        @test exact.rmse < 1e-10
        @test within(quantile.(exact.distribution, first(tb.baseline)), last(tb.baseline), 1e-10)
        @test exact.fixed == [:dof] && isempty(exact.profile.dof) && isempty(exact.at_bound)
        @test exact.dof_interval == (50.0, 50.0)
    end
    # A symmetric interval gives the closed form (5.7): no skewness, scale (P85 - P15) / (2 t).
    symmetric = fit_skewt(TB.dec2007.baseline; fixed = (dof = 50,)).distribution
    @test within(collect(params(symmetric)), [1.3, 1.2 / quantile(TDist(50), 0.85), 0.0, 50.0], 1e-6)
    # An asymmetric one a skewed density, here to the right.
    @test shape(fit_skewt(TB.dec2018.baseline; fixed = (dof = 50,)).distribution) > 2
end

@testitem "Fit: fixed parameters and bounds" tags = [:fit] setup = [FitSetup] begin
    probs = [0.1, 0.25, 0.5, 0.75, 0.9]

    # A normal distribution: no skewness, infinite degrees of freedom.
    normal = fit_skewt(probs => quantile.(Normal(1.5, 2.0), probs); fixed = (shape = 0, dof = Inf))
    @test within(collect(params(normal.distribution))[1:3], [1.5, 2.0, 0.0], 1e-9)
    @test dof(normal.distribution) == Inf
    @test normal.fixed == [:shape, :dof] && normal.rmse < 1e-10

    # Each parameter can be held fixed; the others adapt.
    truth = SkewT(0.5, 1.2, -1.5, 5.0)
    q = quantile.(truth, probs)
    for fixed in ((location = 0.5,), (scale = 1.2,), (shape = -1.5,), (dof = 5,), (location = 0.5, scale = 1.2),
                  (shape = -1.5, dof = 5.0), (location = 0.5, scale = 1.2, shape = -1.5, dof = 5))
        fit = fit_skewt(probs => q; fixed)
        @test fit.rmse < 1e-7
        @test fit.fixed == collect(keys(fixed))
        @test all(getfield(fit.distribution, f) == v for (f, v) in zip((:ξ, :ω, :α, :ν), (get(fixed, :location, NaN), get(fixed, :scale, NaN), get(fixed, :shape, NaN), get(fixed, :dof, NaN))) if !isnan(v))
    end
    # Held at a wrong value, the fit does what it can, and worse.
    wrong = fit_skewt(probs => q; fixed = (shape = 0,))
    @test shape(wrong.distribution) == 0 && wrong.rmse > 0.01

    # Bounds: a free parameter that would leave them stops there, and the result says so.
    bounded = fit_skewt(probs => q; lower = (shape = -1.0,))
    @test shape(bounded.distribution) == -1.0 && :shape in bounded.at_bound
    @test bounded.rmse > fit_skewt(probs => q).rmse
    capped = fit_skewt(probs => q; upper = (dof = 3,))
    @test dof(capped.distribution) == 3.0 && :dof in capped.at_bound
    @test maximum(capped.profile.dof) == 3.0
    tight = fit_skewt(probs => q; lower = (scale = 2.0,), upper = (location = 0.0,))
    @test scale(tight.distribution) >= 2.0 && location(tight.distribution) <= 0.0

    # Without an upper bound on the degrees of freedom the fit can reach the skew-normal.
    skewnormal = SkewT(0.0, 1.0, 2.0)
    free = fit_skewt(probs => quantile.(skewnormal, probs); upper = (dof = Inf,))
    @test free.rmse < 1e-6
    @test dof(free.distribution) > 50
    @test quantile.(free.distribution, probs) ≈ quantile.(skewnormal, probs) atol = 1e-5

    # Arguments.
    @test_throws ArgumentError fit_skewt([0.2, 0.5, 0.8] => [0.0, 1.0, 2.0])                 # three for four
    @test fit_skewt([0.2, 0.5, 0.8] => [0.0, 1.0, 2.5]; fixed = (dof = 10,)).rmse < 1e-10
    @test_throws ArgumentError fit_skewt(probs => q; fixed = (nu = 5,))
    @test_throws ArgumentError fit_skewt(probs => q; lower = (df = 1,))
    @test_throws ArgumentError fit_skewt(probs => q; lower = (shape = 2,), upper = (shape = 1,))
    @test_throws ArgumentError fit_skewt(probs => q; fixed = (scale = 0,))
    @test_throws ArgumentError fit_skewt(probs => q; fixed = (dof = -1,))
    @test_throws ArgumentError fit_skewt(probs => reverse(q))
    @test_throws ArgumentError fit_skewt(probs => fill(1.0, 5))
    @test_throws ArgumentError fit_skewt([0.0, 0.25, 0.5, 0.75, 0.9] => q)
    @test_throws ArgumentError fit_skewt([0.1, 0.1, 0.5, 0.75, 0.9] => q)
    @test_throws ArgumentError fit_skewt(probs => q; tolerance = -1)
    @test_throws DimensionMismatch fit_skewt(probs => q[1:4])

    plain = fit_skewt(probs => q)
    @test occursin("SkewTFit(SkewT(", sprint(show, plain))
    text = sprint(show, MIME"text/plain"(), plain)
    @test occursin("P10, P25, P50, P75, P90", text) && occursin("root-mean-square residual", text)
    @test !occursin("at a bound", text) && !occursin("NOT converged", text)
    @test occursin("held fixed: dof", sprint(show, MIME"text/plain"(), fit_skewt(probs => q; fixed = (dof = 5,))))
end
