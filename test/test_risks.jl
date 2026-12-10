#! format: off
# The case study of the second paper, Adrian, Giannone, Luciani and West (2026): methodology §13.
# Scenarios are the baseline moved to their forecasts, the baseline is symmetric, there is no
# backstop.

@testsnippet RisksSetup begin
    using Distributions
    using StableRNGs

    RU = ScenarioSynthesis.RisksAndUncertainty
    within(a, b, tol) = size(a) == size(b) && all(abs.(a .- b) .<= tol)

    # The baseline of the paper: symmetric around the staff forecast, 50 degrees of freedom, the
    # scale from the 70 percent interval.
    symmetric(target) = fit_skewt(target; fixed = (location = last(target)[2], shape = 0, dof = 50)).distribution
    moved(pairs) = [Scenario(name; median = forecast, method = :shift) for (name, forecast) in pairs]

    # Published tables (methodology §13.4), one row per component: ESS%, EMR, weight. The last
    # row is the synthesis.
    BLACKBOOK_2007 = [57.9 0.396 0.238
                      54.0 0.383 0.009
                      37.1 0.313 0.238
                      61.5 0.407 0.238
                      62.7 0.410 0.238
                      56.9 0.393 0.011
                      60.3 0.404 0.027]
    SPF_2007 = [61.1 0.419 0.313
                47.4 0.379 0.007
                14.3 0.221 0.013
                76.7 0.456 0.313
                83.2 0.469 0.313
                57.1 0.408 0.009
                71.0 0.443 0.031]
    OAR_2018 = [90.6 0.481 0.476
                15.5 0.229 0.069
                62.7 0.434 0.153
                79.2 0.465 0.133
                83.0 0.471 0.169]
    TVMR_2018 = [91.8 0.493 0.871
                  0.2 0.137 0.003
                 62.9 0.464 0.086
                 33.3 0.426 0.018
                 39.9 0.438 0.022]
    JOINT_2018 = [69.5 0.459 0.376
                  13.1 0.225 0.060
                  48.2 0.415 0.152
                  17.3 0.347 0.006
                  60.8 0.444 0.030
                  70.1 0.462 0.376]
    # ESS% and EMR of the synthesis in each table.
    SYNTHESIS = (blackbook = (69.3, 0.430), spf = (74.5, 0.452), oar = (96.0, 0.492),
                 tvmr = (88.6, 0.491), joint = (79.9, 0.477))

    # The three columns of a result, as in the tables.
    columns(result) = hcat(100 .* ess(result.design), emr(result.design), result.mode.weights)
    # Components at the weight of the baseline.
    tied(result) = result.names[findall(w -> abs(w - result.mode.weights[1]) < 1e-6, result.mode.weights)]

    # The two references of the joint analysis of December 2018.
    function joint_2018()
        ru = RU.dec2018
        probs, cpi = ru.outlook_at_risk_cpi
        core = RU.core_pce_percentiles(cpi, ru.var_quantiles.cpi, ru.var_quantiles.core_pce;
                                       shift = last(ru.baseline_inflation)[2] - ru.cpi_projection)
        growth = fit_skewt(ru.outlook_at_risk).distribution
        inflation = fit_skewt(probs => core; fixed = (dof = ru.inflation_dof,)).distribution
        reference = GaussianCopulaDistribution([growth, inflation], ru.correlation)
        baseline = GaussianCopulaDistribution([symmetric(ru.baseline), symmetric(ru.baseline_inflation)],
                                              ru.correlation)
        return reference, baseline, core
    end
end

@testitem "Risks and Uncertainty: the inputs" tags = [:risks, :shift] setup = [RisksSetup] begin
    # The baselines: location at the forecast, no skewness, and the scale in closed form from
    # the 70 percent interval, (P85 − P15) / (2 T₅₀⁻¹(0.85)).
    t85 = quantile(TDist(50), 0.85)
    for (target, scale_printed) in (RU.dec2007.baseline => 1.1, RU.dec2018.baseline => 1.3,
                                    RU.dec2018.baseline_inflation => 0.8)
        probs, values = target
        b = symmetric(target)
        @test collect(params(b))[[1, 3, 4]] == [values[2], 0.0, 50.0]
        @test scale(b) ≈ (values[3] - values[1]) / (2 * t85) rtol = 1e-8
        @test round(scale(b); digits = 1) == scale_printed
    end
    @test scale(symmetric(RU.dec2007.baseline)) ≈ 1.1458 atol = 5e-5
    # A symmetric density cannot match an interval that is not: for December 2018 growth the
    # interval is 1.2 to 3.9 around 2.4, and the fitted one is 1.05 to 3.75.
    b18 = symmetric(RU.dec2018.baseline)
    @test quantile.(b18, [0.15, 0.85]) ≈ [1.05, 3.75] atol = 1e-6

    # The scenario sets: the six and the four of the analyses of growth, the five of the joint one.
    @test length(RU.dec2007.scenarios) == 6
    @test "More room to grow" in [s.name for s in RU.dec2007.scenarios]
    @test first.(RU.dec2007.excluded) == ["With better export performance"]
    @test [s.name for s in RU.dec2018.scenarios] == ["Financial-based recession", "Stronger supply side",
                                                    "Greater interest rate sensitivity", "Foreign slowdown"]
    @test [s.name for s in RU.dec2018.joint_scenarios][3] == "Supply constraints"
    @test all(s -> s isa Scenario{ScenarioSynthesis._LocationShift}, RU.dec2007.scenarios)
    # The first paper keeps the other one of the two scenarios with the same forecast.
    @test "With better export performance" in [s.name for s in ScenarioSynthesis.Tealbook.dec2007.scenarios]

    # The references of December 2007 are the authors' fitted distributions; printed to one decimal.
    for (exact, printed) in (RU.dec2007.blackbook => RU.dec2007.published.blackbook,
                             RU.dec2007.spf => RU.dec2007.published.spf)
        @test within(collect(params(exact))[1:3], collect(params(printed))[1:3], 0.05 + 1e-9)
    end
    @test dof(RU.dec2007.spf) ≈ 8.8 atol = 0.05
    @test dof(RU.dec2007.blackbook) ≈ 14.43 atol = 0.005                 # printed as 14.3
    # What they say about a recession: the Blackbook a quarter, the survey 7 percent.
    @test cdf(RU.dec2007.blackbook, 0.0) ≈ 0.25 atol = 0.01
    @test cdf(RU.dec2007.spf, 0.0) ≈ 0.07 atol = 0.005

    # The references of December 2018 for growth, fitted from the percentiles.
    oar = fit_skewt(RU.dec2018.outlook_at_risk).distribution
    @test within(collect(params(oar)), collect(params(RU.dec2018.published.outlook_at_risk)), 0.05)
    # The Tealbook's own assessment. With the 30.8 degrees of freedom the paper prints, scale and
    # shape agree with the printed parameters, and the location, 2.147, is printed as 2.2. The
    # authors' code refits at 30 (MATLAB R2026b, methodology §13.2), where location, scale and
    # shape round to the printed ones. Left free, the degrees of freedom run to the bound.
    printed = collect(params(RU.dec2018.published.tealbook_risk))
    tvmr = fit_skewt(RU.dec2018.tealbook_risk; fixed = (dof = RU.dec2018.tealbook_risk_dof,)).distribution
    @test within(collect(params(tvmr))[2:4], printed[2:4], 0.05)
    @test params(tvmr)[1] ≈ 2.1466 atol = 1e-4
    refit = fit_skewt(RU.dec2018.tealbook_risk; fixed = (dof = 30.0,)).distribution
    @test within(collect(params(refit))[1:3], [2.150385, 1.114335, 0.382388], 1e-4)
    @test within(collect(params(refit))[1:3], printed[1:3], 0.05)
    @test dof(fit_skewt(RU.dec2018.tealbook_risk).distribution) == 50.0

    # From CPI to core PCE inflation: the median stays, the range shrinks by the ratio of the
    # ranges in the model, the asymmetry of each pair of percentiles is kept.
    ru = RU.dec2018
    probs, cpi = ru.outlook_at_risk_cpi
    core = RU.core_pce_percentiles(cpi, ru.var_quantiles.cpi, ru.var_quantiles.core_pce)
    @test within(core, [0.9485, 1.3097, 1.72, 2.1511, 2.5645], 5e-5)
    @test core[3] == cpi[3]
    for (lower, upper) in ((1, 5), (2, 4))
        ratio = (ru.var_quantiles.core_pce[upper] - ru.var_quantiles.core_pce[lower]) /
                (ru.var_quantiles.cpi[upper] - ru.var_quantiles.cpi[lower])
        @test core[upper] - core[lower] ≈ ratio * (cpi[upper] - cpi[lower]) rtol = 1e-12
        @test (core[upper] + core[lower] - 2core[3]) / (core[upper] - core[lower]) ≈
              (cpi[upper] + cpi[lower] - 2cpi[3]) / (cpi[upper] - cpi[lower]) rtol = 1e-10
    end
    # The same model quantiles for both: nothing changes; a shift moves everything.
    @test RU.core_pce_percentiles(cpi, ru.var_quantiles.cpi, ru.var_quantiles.cpi) ≈ cpi
    @test RU.core_pce_percentiles(cpi, ru.var_quantiles.cpi, ru.var_quantiles.core_pce; shift = 0.3) ≈ core .+ 0.3
    @test_throws ArgumentError RU.core_pce_percentiles(cpi[1:4], ru.var_quantiles.cpi[1:4], ru.var_quantiles.core_pce[1:4])
    @test_throws DimensionMismatch RU.core_pce_percentiles(cpi, ru.var_quantiles.cpi[1:3], ru.var_quantiles.core_pce)
    # Quantiles that are not quantiles.
    @test_throws "`cpi` must be" RU.core_pce_percentiles(cpi[[2, 1, 3, 4, 5]], ru.var_quantiles.cpi, ru.var_quantiles.core_pce)
    @test_throws "`var_cpi` must be" RU.core_pce_percentiles(cpi, ru.var_quantiles.cpi[[1, 1, 3, 4, 5]], ru.var_quantiles.core_pce)
    @test_throws "`var_core` must be" RU.core_pce_percentiles(cpi, ru.var_quantiles.cpi, [NaN; ru.var_quantiles.core_pce[2:5]])
    @test_throws "`shift` must be" RU.core_pce_percentiles(cpi, ru.var_quantiles.cpi, ru.var_quantiles.core_pce; shift = Inf)
    # Each pair has its own ratio, 0.1 for the outer one and 0.9 for the inner one here, and the
    # outer pair falls inside the inner one: these percentiles were returned as
    # [-0.2, -0.9, 0.0, 0.9, 0.2].
    crossing = ([-2, -1, 0, 1, 2], [-10, -1, 0, 1, 10], [-1.0, -0.9, 0.0, 0.9, 1.0])
    @test_throws "cross at positions 1 and 2, 4 and 5" RU.core_pce_percentiles(crossing...)
    @test_throws "0.1 for positions 1 and 5, 0.9 for positions 2 and 4" RU.core_pce_percentiles(crossing...)
    # The arithmetic is in Float64 whatever the inputs: in Int8, 90 + 110 overflowed, and these
    # percentiles, which equal model quantiles leave as they are, were refused as crossed.
    small = Int8[90, 100, 110]
    @test RU.core_pce_percentiles(small, small, small) == [90.0, 100.0, 110.0]
    # Inputs at which it overflows. NaN passed the test of the order: [NaN, 0.0, NaN].
    huge = [-1e308, 0.0, 1e308]
    @test_throws "not finite" RU.core_pce_percentiles(huge, huge, huge)
    @test_throws "not finite" RU.core_pce_percentiles([-1.0, 0.0, 1.0], [-1e-300, 0.0, 1e-300], huge)
    # The fitted reference for inflation, and the parameters printed in the paper's figure,
    # which are those of the CPI percentiles before the conversion (methodology §14).
    inflation = fit_skewt(probs => core; fixed = (dof = ru.inflation_dof,)).distribution
    @test collect(params(inflation)) ≈ [1.308, 0.747, 1.007, 30.0] atol = 2e-3
    unconverted = fit_skewt(probs => cpi; fixed = (dof = ru.inflation_dof,)).distribution
    @test round.(collect(params(unconverted)); digits = 1) == [0.9, 1.4, 1.0, 30.0]
    @test abs(ru.correlation) < 0.01
end

@testitem "Risks and Uncertainty: the histograms of December 2007" tags = [:risks] setup = [RisksSetup] begin
    RU = ScenarioSynthesis.RisksAndUncertainty
    h = RU.dec2007.annual_average
    @test length(h.edges) == 9
    @test sum(h.blackbook) ≈ 100
    @test sum(h.spf) ≈ 100

    # The probability of being below each edge. The Blackbook has nothing above 6: that edge
    # carries a probability of one and is left out.
    probs, values = RU.histogram_percentiles(h.edges, h.blackbook)
    @test probs ≈ [0.045, 0.08, 0.165, 0.345, 0.585, 0.79, 0.94, 0.995]
    @test values == collect(-2.0:5.0)
    probs, values = RU.histogram_percentiles(h.edges, h.spf)
    @test length(probs) == 9
    @test probs[[1, 5, 9]] ≈ [0.0022, 0.3507, 0.9984]
    @test values == h.edges
    @test first(RU.histogram_percentiles([0.0, 1.0], [0, 40, 60])) == [0.4]          # an empty bin below, too
    @test first(RU.histogram_percentiles([0.0, 1.0], [10, 30, 60.2])) ≈ [10, 40] ./ 100.2   # rounded percentages
    # An empty bin between two others: its edges have one probability, and become one percentile
    # at their middle. Both were kept, and `fit_skewt` refused the repeated probability.
    @test RU.histogram_percentiles([0, 1, 2, 3], [5, 40, 0, 40, 15]) == ([0.05, 0.45, 0.85] => [0.0, 1.5, 3.0])
    @test RU.histogram_percentiles([0, 1, 2, 3, 4], [5, 40, 0, 0, 40, 15]) == ([0.05, 0.45, 0.85] => [0.0, 2.0, 4.0])
    @test fit_skewt(RU.histogram_percentiles([0, 1, 2, 3], [5, 40, 0, 40, 15]); fixed = (dof = 50,)).rmse < 0.5
    @test_throws DimensionMismatch RU.histogram_percentiles(h.edges, h.spf[1:9])
    @test_throws ArgumentError RU.histogram_percentiles([0.0, 0.0], [10, 30, 60])
    @test_throws ArgumentError RU.histogram_percentiles([0.0, 1.0], [0.1, 0.3, 0.6])       # not in percent
    @test_throws ArgumentError RU.histogram_percentiles([0.0, 1.0], [-10, 50, 60])
    # Edges that are not finite: `issorted` let NaN through, and [NaN, 1.0] and [-Inf, Inf]
    # became the percentile values.
    @test_throws "must be finite" RU.histogram_percentiles([NaN, 1.0], [30, 40, 30])
    @test_throws "must be finite" RU.histogram_percentiles([-Inf, Inf], [30, 40, 30])

    # A skew-t for each: the first step of the conversion of [P2, appendix D]. The fit follows
    # the histogram to a tenth of a point of growth or so.
    blackbook = fit_skewt(RU.histogram_percentiles(h.edges, h.blackbook))
    spf = fit_skewt(RU.histogram_percentiles(h.edges, h.spf))
    @test blackbook.rmse < 0.15
    @test spf.rmse < 0.10
    @test cdf(blackbook.distribution, 0.0) ≈ 0.165 atol = 0.02
    @test cdf(spf.distribution, 0.0) ≈ 0.0279 atol = 0.01
    @test shape(blackbook.distribution) < -1                    # the Blackbook's risks are to the downside
    # Both are for growth in annual averages, part of which is decided by where the year
    # before ended: narrower than the references for growth over the four quarters that the
    # paper derives from them, and with less probability of a fall.
    spread(d) = quantile(d, 0.85) - quantile(d, 0.15)
    @test spread(blackbook.distribution) < 0.75 * spread(RU.dec2007.blackbook)
    @test spread(spf.distribution) < 0.75 * spread(RU.dec2007.spf)
    @test cdf(blackbook.distribution, 0.0) < cdf(RU.dec2007.blackbook, 0.0) - 0.05
end

@testitem "Risks and Uncertainty: December 2007, two references" tags = [:risks, :shift, :replication] setup = [RisksSetup] begin
    ru = RU.dec2007
    baseline = symmetric(ru.baseline)

    blackbook = synthesize(ru.blackbook, baseline, ru.scenarios; backstop = false)
    @test !blackbook.has_backstop && length(blackbook.names) == 7
    exact = columns(blackbook)
    @test within(exact[:, 1], BLACKBOOK_2007[:, 1], 0.1)
    @test within(exact[:, 2], BLACKBOOK_2007[:, 2], 0.001)
    @test within(exact[:, 3], BLACKBOOK_2007[:, 3], 0.001)
    @test 100 * blackbook.mode.ess ≈ SYNTHESIS.blackbook[1] atol = 0.1
    @test blackbook.mode.emr ≈ SYNTHESIS.blackbook[2] atol = 0.001
    # Three scenarios are held at the weight of the baseline; maximum likelihood puts a quarter
    # on each of the four and nothing on the rest.
    @test tied(blackbook) == ["Baseline", "Credit crunch", "Stronger domestic demand", "More room to grow"]
    @test within(blackbook.mle.weights, [0.25, 0, 0.25, 0.25, 0.25, 0, 0], 1e-6)
    # What the paper says of it: residual divergence 0.070, and 30.7 percent of the reference
    # not covered.
    @test residual_divergence(blackbook) ≈ 0.070 atol = 0.0005
    @test 100 * (1 - blackbook.mode.ess) ≈ 30.7 atol = 0.1

    spf = synthesize(ru.spf, baseline, ru.scenarios; backstop = false)
    exact = columns(spf)
    @test within(exact[:, 1], SPF_2007[:, 1], 0.1)
    @test within(exact[:, 2], SPF_2007[:, 2], 0.001)
    @test within(exact[:, 3], SPF_2007[:, 3], 0.001)
    @test 100 * spf.mode.ess ≈ SYNTHESIS.spf[1] atol = 0.1
    @test spf.mode.emr ≈ SYNTHESIS.spf[2] atol = 0.001
    @test tied(spf) == ["Baseline", "Stronger domestic demand", "More room to grow"]
    @test residual_divergence(spf) ≈ 0.048 atol = 0.0005
    @test 100 * (1 - spf.mode.ess) ≈ 25.5 atol = 0.1
    # The survey gives the credit crunch almost nothing, the Blackbook as much as the baseline.
    @test spf.mode.weights[3] < 0.02 < 0.2 < blackbook.mode.weights[3]

    # The percentiles of a scenario are those of the baseline, moved: the half-width is 1.2.
    table = summary_table(blackbook)
    @test table.P50[1:7] ≈ [1.3, 0.95, -0.35, 1.7, 1.9, 1.2, 1.55] atol = 1e-9
    @test all(i -> isapprox(table.P85[i] - table.P15[i], 2.4; atol = 1e-6), 1:7)

    # The text of the paper gives ε = 0.05; its tables are computed with 0.005 / K, the default
    # here. With 0.05 no weight can be below ε / (1 + K ε) = 0.037, and the table has 0.009.
    large = synthesize(ru.blackbook, baseline, ru.scenarios; backstop = false, epsilon = 0.05)
    @test minimum(large.mode.weights) > 0.05 / (1 + 7 * 0.05)
    @test minimum(BLACKBOOK_2007[:, 3]) < 0.05 / (1 + 7 * 0.05)
    @test blackbook.mode.epsilon == 0.005 / 7

    # On draws from the reference, as in the paper.
    sampled = synthesize(ru.blackbook, baseline, ru.scenarios; backstop = false,
                         method = MonteCarlo(100_000; rng = StableRNG(2026)))
    @test within(sampled.mode.weights, blackbook.mode.weights, 0.01)
    @test within(emr(sampled.design), emr(blackbook.design), 0.003)

    # The published one-decimal parameters do not reproduce the table: the effective sample
    # sizes move by more than a point.
    rounded = synthesize(ru.published.blackbook, ru.published.baseline, ru.scenarios; backstop = false)
    @test maximum(abs, columns(rounded)[:, 1] .- BLACKBOOK_2007[:, 1]) > 0.5
end

@testitem "Risks and Uncertainty: December 2018, growth" tags = [:risks, :shift, :replication] setup = [RisksSetup] begin
    ru = RU.dec2018
    baseline = symmetric(ru.baseline)

    oar = synthesize(fit_skewt(ru.outlook_at_risk).distribution, baseline, ru.scenarios; backstop = false)
    exact = columns(oar)
    @test within(exact[:, 1], OAR_2018[:, 1], 0.1)
    @test within(exact[:, 2], OAR_2018[:, 2], 0.001)
    @test within(exact[:, 3], OAR_2018[:, 3], 0.0015)
    @test 100 * oar.mode.ess ≈ SYNTHESIS.oar[1] atol = 0.1
    @test oar.mode.emr ≈ SYNTHESIS.oar[2] atol = 0.001
    @test tied(oar) == ["Baseline"]
    @test argmax(oar.mode.weights) == 1

    # The Tealbook's own assessment as reference, with the degrees of freedom of the paper. The
    # published effective sample sizes are estimates on draws: they agree to half a point.
    reference = fit_skewt(ru.tealbook_risk; fixed = (dof = ru.tealbook_risk_dof,)).distribution
    tvmr = synthesize(reference, baseline, ru.scenarios; backstop = false)
    exact = columns(tvmr)
    @test within(exact[:, 1], TVMR_2018[:, 1], 0.3)
    @test within(exact[:, 2], TVMR_2018[:, 2], 0.0015)
    @test within(exact[:, 3], TVMR_2018[:, 3], 0.0015)
    @test 100 * tvmr.mode.ess ≈ SYNTHESIS.tvmr[1] atol = 0.5
    @test tvmr.mode.emr ≈ SYNTHESIS.tvmr[2] atol = 0.001
    # Against it the baseline is enough: maximum likelihood gives it everything, and the
    # synthesis is no closer to the reference than the baseline alone.
    @test within(tvmr.mle.weights, [1.0, 0, 0, 0, 0], 1e-6)
    @test tvmr.mode.emr < emr(tvmr.design, 1)
    @test tvmr.mode.ess < ess(tvmr.design, 1)

    # The two scenarios left out have the forecast of the baseline: moved to it, they are the
    # baseline.
    pairs = redundant(baseline, [ru.scenarios; moved(ru.excluded)])
    @test Set((p.first, p.second) for p in pairs) ==
          Set([("Baseline", "Supply constraints"), ("Baseline", "Lower oil prices"),
               ("Supply constraints", "Lower oil prices")])
end

@testitem "Risks and Uncertainty: December 2018, growth and inflation" tags = [:risks, :copula, :joint, :replication] setup = [RisksSetup] begin
    ru = RU.dec2018
    reference, baseline, core = joint_2018()

    # By quadrature in two variables. The published table is computed on a million draws.
    result = synthesize(reference, baseline, ru.joint_scenarios; backstop = false, variables = ru.variables)
    @test result.design.converged
    exact = columns(result)
    @test within(exact[:, 1], JOINT_2018[:, 1], 0.2)
    @test within(exact[:, 2], JOINT_2018[:, 2], 0.001)
    @test within(exact[:, 3], JOINT_2018[:, 3], 0.001)
    @test 100 * result.mode.ess ≈ SYNTHESIS.joint[1] atol = 0.2
    @test result.mode.emr ≈ SYNTHESIS.joint[2] atol = 0.001
    @test tied(result) == ["Baseline", "Foreign slowdown"]
    # Supply constraints is the scenario that the analysis of growth alone could not use: it has
    # the growth of the baseline. With inflation it is a scenario of its own, and gets almost
    # nothing.
    @test result.names[4] == "Supply constraints" && result.mode.weights[4] < 0.01
    table = summary_table(result)
    @test table[Symbol("P50_GDP growth")][1:6] ≈ [2.4, -0.7, 3.1, 2.4, 1.5, 1.6] atol = 1e-9
    @test table[Symbol("P50_Core PCE inflation")][1:6] ≈ [2.0, 1.9, 2.0, 2.6, 2.0, 1.7] atol = 1e-9

    # On draws from the reference, as in the paper.
    sampled = synthesize(reference, baseline, ru.joint_scenarios; backstop = false,
                         method = MonteCarlo(20_000; rng = StableRNG(2026)))
    @test within(sampled.mode.weights, result.mode.weights, 0.01)
    @test within(emr(sampled.design), emr(result.design), 0.004)
    @test sampled.mode.emr ≈ result.mode.emr atol = 0.002

    # The parameters printed in the paper for the inflation reference are those of the CPI
    # percentiles before the conversion. They do not give the published table: the reference is
    # then twice as wide, and Supply constraints gets fourteen percent.
    probs, cpi = ru.outlook_at_risk_cpi
    wide = GaussianCopulaDistribution(
        [reference.marginals[1], fit_skewt(probs => cpi; fixed = (dof = ru.inflation_dof,)).distribution],
        ru.correlation)
    other = synthesize(wide, baseline, ru.joint_scenarios; backstop = false)
    @test other.mode.weights[4] > 0.1
    @test abs(emr(other.design, 1) - JOINT_2018[1, 2]) > 0.02

    # The scenario left out differs from the baseline by a tenth of a point of inflation: not
    # the same density, but close to it.
    pairs = redundant(baseline, [ru.joint_scenarios; moved(ru.joint_excluded)]; atol = 5e-3)
    @test [(p.first, p.second) for p in pairs] == [("Baseline", "Lower oil prices")]
    @test isempty(redundant(baseline, [ru.joint_scenarios; moved(ru.joint_excluded)]; atol = 1e-3))
end

@testitem "Risks and Uncertainty: the replication script" tags = [:risks, :replication, :montecarlo] begin
    # scripts/replicate_risks.jl is not part of the package. It is loaded into a module of its own
    # and run on small samples: the published tables next to the exact ones and to those computed
    # on draws from the reference, as the paper does.
    script = joinpath(pkgdir(ScenarioSynthesis), "scripts", "replicate_risks.jl")
    @test isfile(script)
    replication = Module(:RisksReplication)
    Base.include(replication, script)

    n, runs = 20_000, 2
    result = Core.eval(replication, :(replicate(cases()[1]; n = $n, runs = $runs)))
    rows = 8                                                           # seven components, the synthesis
    @test size(result.published) == size(result.exact) == (rows, 3)
    @test size(result.sampled) == (rows, 3, runs)
    @test result.names[[1, 3, rows]] == ["Baseline", "Credit crunch", "Synthesis"]
    # Two different samples. Not `!=`: the synthesis has no weight (NaN), and NaN != NaN, so
    # `!=` would hold for two identical tables. `isequal` takes NaN as equal to NaN.
    @test !isequal(result.sampled[:, :, 1], result.sampled[:, :, 2])
    @test result.sampled[:, 1:2, 1] != result.sampled[:, 1:2, 2]        # no blanks there
    @test result.residual ≈ 0.5 - result.exact[rows, 2]
    @test sum(result.mle) ≈ 1

    # Effective sample size in percent, misclassification rate, weight.
    # Cells blank in the second table are skipped; a NaN in the first where the second has a
    # number makes the distance NaN, and the test fail.
    distance(a, b) = [maximum(i -> isnan(b[i, c]) ? 0.0 : abs(a[i, c] - b[i, c]), axes(a, 1)) for c in 1:3]
    @test all(distance(result.exact, result.published) .< [0.11, 0.001, 0.001])
    for r in 1:runs
        @test all(distance(result.sampled[:, :, r], result.exact) .< [2.0, 0.01, 0.03])
        @test isnan(result.sampled[rows, 3, r])                         # the synthesis has no weight
        @test sum(result.sampled[1:(rows - 1), 3, r]) ≈ 1
    end
    @test Core.eval(replication, :(agreement($(result.published), $(result.published)))) == [23, 0, 0]
    @test Core.eval(replication, :(agreement($(result.published), $(result.exact)))) == [22, 1, 0]
    # The rule: the distance between the published number and the unrounded value, half a unit
    # of the last printed digit or less, one unit or less, more. 33.16 is 1.4 units from 33.3,
    # although it rounds to 33.2. The script for the first paper counts in the same way.
    @test Core.eval(replication, :(agreement([33.3 0.137 0.238], [33.16 0.1359 0.2384]))) == [1, 0, 2]
    @test Core.eval(replication, :(agreement([33.3 0.137 0.238], [33.21 0.1361 0.2375]))) == [1, 2, 0]
    @test Core.eval(replication, :(agreement([33.3 0.137 NaN], [33.25 0.1375 0.5]))) == [2, 0, 0]

    # The whole report, on very few draws: the five panels, and how close the exact computation
    # is to the hundred numbers the paper prints. The counts are those the documentation states.
    output = IOBuffer()
    Core.eval(replication, :(main(["2000", "2"]; io = $output)))
    report = String(take!(output))
    titles = Core.eval(replication, :([case.title for case in cases()]))
    @test length(titles) == 5
    @test all(title -> occursin(title, report), titles)
    @test occursin("Skew-t parameters: printed in the paper, and used here", report)
    @test occursin("of the 100 published numbers, the exact computation gives 80 to the printed digit, " *
                   "12 within one unit of the last digit, 8 further away", report)
    counts = Core.eval(replication, :([agreement(case.published, table(synthesis(case))) for case in cases()]))
    @test counts == [[22, 1, 0], [20, 3, 0], [15, 2, 0], [10, 2, 5], [13, 4, 3]]
end
