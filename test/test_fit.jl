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

@testitem "Fit: the origin and the units of the percentiles" tags = [:fit] setup = [FitSetup] begin
    # The fit of percentiles moved or stretched is their fit, moved or stretched. The tolerances
    # of the search were absolute: a shape of 3 came out 0, with a residual of 0.118 spreads, once
    # the percentiles were 3e9 spreads from the origin or their spread was below 1e-10.
    probs = [0.1, 0.25, 0.5, 0.75, 0.9]
    q = quantile.(SkewT(0, 1, 3, 5), probs)
    for (offset, unit) in ((1e10, 1.0), (-1e10, 1.0), (0.0, 1e-12), (0.0, 1e12), (1e-2, 1e-12))
        targets = offset .+ unit .* q
        fit = fit_skewt(probs, targets; fixed = (dof = 5,))
        # Away from the origin the targets carry their rounding: 1e-6 of the spread at 1e10.
        precision = eps(maximum(abs, targets)) / unit
        @test fit.converged
        @test fit.distribution.α ≈ 3 atol = 100 * precision + 1e-8
        @test fit.distribution.ω ≈ unit rtol = 100 * precision + 1e-8
        @test fit.distribution.ξ ≈ offset atol = (100 * precision + 1e-8) * unit
        @test fit.rmse <= 10 * eps(maximum(abs, targets)) + 1e-14 * unit
        @test isempty(fit.at_bound)
    end
    # Symmetric percentiles still give a shape of exactly 0, wherever they are.
    symmetric = quantile.(SkewT(0, 1, 0, 5), probs)
    for (offset, unit) in ((1e10, 1.0), (0.0, 1e-12), (0.0, 1e12))
        @test fit_skewt(probs, offset .+ unit .* symmetric; fixed = (dof = 5,)).distribution.α == 0
    end
    # The residuals, the fitted percentiles and the rmse are those of the distribution returned.
    # Those of the search, scaled back, missed the rounding of its location: an rmse of 1.7e-7
    # was reported at 1e10 for the 8.5e-7 of the distribution.
    for offset in (1e10, -1e10, 0.0)
        targets = offset .+ q
        fit = fit_skewt(probs, targets; fixed = (dof = 5,))
        d = fit.distribution
        z = quantile.(SkewT(0.0, 1.0, d.α, d.ν), probs)
        @test fit.residuals == (targets .- d.ξ) .- d.ω .* z
        @test fit.fitted == quantile.(d, probs)
        @test fit.rmse ≈ sqrt(sum(abs2, fit.residuals) / 5) rtol = 1e-15
        @test maximum(abs, fit.residuals .- (targets .- fit.fitted)) <= 2 * eps(maximum(abs, targets))
    end
    # One percentile has no spread. The unit of the search is then the fixed scale, or, with the
    # scale free, the distance of the percentile from the fixed location. With a unit of 1 a
    # shape of 3 came out 0 at a scale of 1e-11 (from 2.99996 at 1e-8), and a scale of 1e-11 was
    # reported on its bound.
    for s in (1e-11, 1e-8, 1.0, 1e11)
        target = median(SkewT(0.0, s, 3.0, 5.0))
        fit = fit_skewt([0.5], [target]; fixed = (location = 0, scale = s, dof = 5))
        @test fit.distribution.α ≈ 3 rtol = 1e-8
        @test abs(fit.residuals[1]) <= 1e-10 * s
        @test isempty(fit.at_bound)
        free = fit_skewt([0.75], [quantile(SkewT(0.0, 1.0, 0.0, 5.0), 0.75) * s];
                         fixed = (location = 0, shape = 0, dof = 5))
        @test free.distribution.ω ≈ s rtol = 1e-12
        @test isempty(free.at_bound)
    end
    # The rmse in any units. Squared one by one, residuals of 1e-201 gave an rmse of 0, and
    # residuals of 1e199 one of Inf, which also put every degree of freedom of the profile within
    # the tolerance of the best fit: an interval of (1, 50) where at unit scale it is (5, 6).
    standard = fit_skewt(probs, q)
    for s in (1e-200, 1e200)
        held = fit_skewt([0.25, 0.5, 0.75], s .* [-1.0, 0.1, 1.0];
                         fixed = (location = 0.0, scale = s, shape = 0.0, dof = 5.0))
        @test held.rmse ≈ s * sqrt(sum(abs2, held.residuals ./ s) / 3) rtol = 1e-15
        @test held.rmse / s ≈ 0.230506805903534 rtol = 1e-13
        free = fit_skewt(probs, s .* q; tolerance = 0.005 * s)
        @test free.rmse <= 1e-13 * s
        @test all(isapprox.(free.dof_interval, standard.dof_interval; rtol = 1e-9))
    end
    # A parameter held fixed comes back as it was given.
    targets = [0.15, 0.5, 0.85] => [1.2, 2.4, 3.9]
    @test fit_skewt(targets; fixed = (location = 2.4, shape = 0, dof = 50)).distribution.ξ == 2.4
    @test fit_skewt(targets; fixed = (scale = 1.3, dof = 50)).distribution.ω == 1.3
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
    # At the default tolerance the best fit misses it (0.0268), and the interval holds the
    # degrees of freedom within the tolerance of the best fit. It collapsed to (50, 50), which
    # read as sharp identification of a flat profile (0.0268 at 50, 0.0286 at 30).
    default = fit_skewt(TB.dec2018.tealbook_risk)
    @test default.rmse > 0.005
    @test default.dof_interval == (20.0, 50.0)
    @test occursin("weakly identified", sprint(show, MIME"text/plain"(), default))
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
    # Exactly 0, not a shape of 1e-8 that fits as well: a shift of it then puts the location
    # exactly at the forecast, and a scenario at the baseline's forecast is the baseline itself.
    @test shape(symmetric) === 0.0
    # An asymmetric one a skewed density, here to the right.
    @test shape(fit_skewt(TB.dec2018.baseline; fixed = (dof = 50,)).distribution) > 2
end

@testitem "Fit: the search, on a bound and with large residuals" tags = [:fit] begin
    using ScenarioSynthesis: _levenberg_marquardt
    # A variable on a bound whose gradient points out of the box is held there, and the step is
    # solved for the other. Solved for both and cut back to the bound, the step stopped at 1.0001
    # here, with nothing said, and in the mirror image at -0.37 without converging.
    x, ok = _levenberg_marquardt(x -> [x[1] - 2 + 0.9 * x[2], x[2] - 1], [0.0, 0.0], [-Inf, -Inf], [0.0, Inf])
    @test ok
    @test x[1] == 0
    @test x[2] ≈ 2.8 / 1.81 atol = 1e-9
    x, ok = _levenberg_marquardt(x -> [-x[1] - 2 - 0.9 * x[2], x[2] - 1], [0.0, 0.0], [0.0, -Inf], [Inf, Inf])
    @test ok
    @test x[1] == 0
    @test x[2] ≈ -0.8 / 1.81 atol = 1e-9
    # Large residuals: (sin a − 1/2)² + (cos a + 2)² has its minimum at π − atan(1/4), where
    # Gauss–Newton's step is twice too long. The search stalled at 2.47 before its length was
    # corrected.
    x, ok = _levenberg_marquardt(x -> [sin(x[1]) - 0.5, cos(x[1]) + 2], [0.0], [-10.0], [10.0])
    @test ok
    @test x[1] ≈ π - atan(0.25) atol = 1e-8
end

@testitem "Fit: percentiles that a skew-t fits badly" tags = [:fit] setup = [FitSetup] begin
    # Noisy percentiles of the review of December 2026. The optima are those of a search of its
    # own (a grid in the shape and in log 1/ν, refined by golden sections).
    probs = [0.10, 0.25, 0.50, 0.75, 0.90]

    # At the optimum, and said to be. The search over the shape at ν = 30 zigzagged and did not
    # converge in 100 iterations: it marked the whole fit NOT converged, though that point of the
    # profile is far from the optimum, and with ν held at 30 the shape was 0.005 short.
    q = [-1.9993571452774135, -1.1491409238396815, -0.21118020060989096, 0.06058601263304657, 0.5968072159442059]
    fit = fit_skewt(probs => q)
    @test fit.converged
    @test fit.rmse ≈ 0.0884553752359 rtol = 1e-10
    @test within(collect(params(fit.distribution))[3:4], [-2.512633, 3.809642], 1e-5)
    held = fit_skewt(probs => q; fixed = (dof = 30,))
    @test held.converged
    @test shape(held.distribution) ≈ -5.3840373 atol = 1e-5
    @test held.rmse ≈ 0.0979911742373 rtol = 1e-10
    @test fit.profile.shape[findfirst(==(30.0), fit.profile.dof)] ≈ -5.3840373 atol = 1e-5

    # With the shape on its bound, the degrees of freedom of the constrained optimum. They were
    # 5.15 against 5.01, flagged; and in the second set 2.65 against 2.50 with converged = true
    # and a residual 17 percent too high.
    for (q, ν, rmse) in (([-2.560859688252959, -1.3289609378214158, -0.42570012142424596, 0.41234116926686, 0.5865434774734798],
                          5.011238, 0.0639138044052),
                         ([-5.063322339927093, -2.173590139700779, -0.14354096120851556, 1.0191615852872609, 1.553496205455673],
                          2.497863, 0.0343372856743))
        bound = fit_skewt(probs => q)
        @test bound.converged
        @test shape(bound.distribution) == -30 && bound.at_bound == [:shape]
        @test dof(bound.distribution) ≈ ν atol = 1e-5
        @test bound.rmse ≈ rmse rtol = 1e-10
        @test bound.rmse <= fit_skewt(probs => q; fixed = (shape = -30,)).rmse * (1 + 1e-12)
    end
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
    # Next to a bound the objective can be flat to rounding: this search stopped at
    # -29.999997749 with nothing in `at_bound`, though the sum of squares at -30 is no larger.
    near = fit_skewt([0.1, 0.25, 0.5, 0.75, 0.9] => [-5.410084132375122, -4.275750527656872, -2.8231126704819958,
                                                     -2.241082402888504, -1.7096735707032475])
    @test shape(near.distribution) == -30.0 && near.at_bound == [:shape]
    capped = fit_skewt(probs => q; upper = (dof = 3,))
    @test dof(capped.distribution) == 3.0 && :dof in capped.at_bound
    @test maximum(capped.profile.dof) == 3.0
    tight = fit_skewt(probs => q; lower = (scale = 2.0,), upper = (location = 0.0,))
    @test scale(tight.distribution) >= 2.0 && location(tight.distribution) <= 0.0

    # Bounds that meet hold the parameter there, as `fixed` does. The search took a step in it,
    # 0 / 0, and threw: "the shape α must be finite", or "matrix contains Infs or NaNs".
    for (name, value) in ((:shape, -1.5), (:dof, 5.0))
        bound = NamedTuple{(name,)}((value,))
        met = fit_skewt(probs => q; lower = bound, upper = bound)
        @test met.fixed == [name]
        @test met.rmse < 1e-7
        @test met.distribution == fit_skewt(probs => q; fixed = bound).distribution
    end
    # So does one bound at the other's default: no more than 1 degree of freedom.
    @test fit_skewt(probs => q; upper = (dof = 1,)).fixed == [:dof]
    @test dof(fit_skewt(probs => q; lower = (dof = 50,)).distribution) == 50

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
    # Only the median of a symmetric skew-t, at a given location: the scale is not determined.
    # The fit said "no skew-t with a positive scale fits", when every scale did.
    @test_throws "every scale fits" fit_skewt(0.5 => 1.0; fixed = (location = 1.0, shape = 0, dof = 50))
    @test_throws "no scale fits" fit_skewt([0.5] => [2.0]; fixed = (location = 1.0, shape = 0, dof = 50))
    @test fit_skewt(0.5 => 0.3; fixed = (location = 0.0, dof = 50, scale = 1.0)).rmse < 1e-10   # one number each
    @test_throws ArgumentError fit_skewt(probs => q; tolerance = -1)
    @test_throws DimensionMismatch fit_skewt(probs => q[1:4])

    plain = fit_skewt(probs => q)
    @test occursin("SkewTFit(SkewT(", sprint(show, plain))
    text = sprint(show, MIME"text/plain"(), plain)
    @test occursin("P10, P25, P50, P75, P90", text) && occursin("root-mean-square residual", text)
    @test !occursin("at a bound", text) && !occursin("NOT converged", text)
    @test occursin("held fixed: dof", sprint(show, MIME"text/plain"(), fit_skewt(probs => q; fixed = (dof = 5,))))
end
