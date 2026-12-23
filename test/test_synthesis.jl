#! format: off
# The synthesis in one call, its results, and the tables of the paper: methodology §10.

@testsnippet SynthesisSetup begin
    using Distributions

    TB = ScenarioSynthesis.Tealbook
    within(a, b, tol) = size(a) == size(b) && all(abs.(a .- b) .<= tol)

    # December 2007 baseline: location and scale from the published percentiles by the closed
    # form (5.7). (Table 3 prints the scale as 1.1; it is 1.146.)
    BASELINE07 = SkewT(1.3, 1.2 / quantile(TDist(50), 0.85), 0.0, 50.0)

    # The densities of the paper from the raw percentiles: the reference from five percentiles of
    # a risk assessment, the baseline from the point forecast and the 70 percent interval with 50
    # degrees of freedom (methodology §5.2).
    fitted_reference(targets) = fit_skewt(targets).distribution
    fitted_baseline(tb) = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution

    # Published tables (methodology §10.4), one row per component:
    # P15, P50, P85, ET%, IS%, EMR, maximum-likelihood weight, posterior-mode weight.
    TABLE4_2007 = [ 0.1  1.3  2.5  100.0  62.6  0.41  0.31  0.27
                   -0.1  0.9  2.3   94.3  57.4  0.40  0.00  0.02
                   -1.0 -0.4  2.0   28.7  30.9  0.36  0.08  0.08
                    0.3  1.7  2.7   92.6  65.4  0.42  0.00  0.04
                    0.4  1.9  2.9   84.3  65.2  0.42  0.31  0.27
                    0.0  1.2  2.5   99.5  61.3  0.41  0.00  0.02
                    0.2  1.6  2.6   97.1  64.8  0.41  0.00  0.03
                   -1.0  1.4  2.9   56.4  67.2  0.43  0.31  0.27]
    TABLE6_2007 = [ 0.1  1.3  2.5  100.0  62.6  0.41  0.30  0.26
                   -0.2  1.0  2.2   92.3  57.2  0.39  0.00  0.01
                   -1.5 -0.3  0.9   20.0  31.6  0.32  0.10  0.11
                    0.5  1.7  2.9   90.1  65.9  0.42  0.00  0.07
                    0.7  1.9  3.1   79.3  66.1  0.42  0.30  0.26
                    0.0  1.2  2.4   99.4  61.2  0.40  0.00  0.01
                    0.4  1.6  2.8   96.0  65.0  0.42  0.00  0.03
                   -1.5  1.4  3.1   27.7  62.4  0.43  0.30  0.26]
    TABLE4_2018 = [ 1.2  2.4  3.9  100.0  88.5  0.47  0.74  0.64
                   -1.0 -0.6  3.1    0.6   8.4  0.35  0.04  0.04
                    1.4  3.1  4.4   84.6  67.5  0.45  0.00  0.04
                    0.7  1.5  3.4   69.4  70.3  0.45  0.13  0.11
                    0.8  1.6  3.5   75.3  74.5  0.46  0.02  0.10
                   -1.0  1.6  4.4    2.1  37.9  0.43  0.07  0.08]
    TABLE5_2018 = [ 1.2  2.4  3.9  100.0  77.7  0.49  1.00  0.89
                   -1.0 -0.6  3.1    0.6   0.8  0.33  0.00  0.01
                    1.4  3.1  4.4   84.7  51.0  0.47  0.00  0.05
                    0.7  1.5  3.4   69.6  56.3  0.44  0.00  0.02
                    0.8  1.6  3.5   75.4  61.3  0.45  0.00  0.02
                   -1.0  1.6  4.4    2.1   3.2  0.40  0.00  0.01]

    # Largest difference between a result and a published table, column by column. The published
    # figures are rounded and come from a Monte Carlo sample of 10⁶, with percentiles by resampling.
    function differences(result, published)
        t = summary_table(result)
        K = size(published, 1)
        gap(x, column) = maximum(abs.(x[1:K] .- published[:, column]))
        return (percentiles = maximum(abs.(hcat(t.P15, t.P50, t.P85)[1:K, :] .- published[:, 1:3])),
                et = gap(100 .* t.tilting_ess, 4), is = gap(100 .* t.ess, 5), emr = gap(t.emr, 6),
                mle = gap(t.mle, 7), mode = gap(t.mode, 8))
    end
end

@testitem "Synthesis: Table 4 of the paper, December 2007" tags = [:synthesis, :replication] setup = [SynthesisSetup] begin
    tb = TB.dec2007
    reference, baseline = fitted_reference(tb.outlook_at_risk), fitted_baseline(tb)
    result = synthesize(reference, baseline, tb.scenarios)

    @test result isa SynthesisResult
    @test result.names == ["Baseline"; [s.name for s in tb.scenarios]; "Backstop"]
    @test result.has_backstop && length(result.densities) == 8
    @test result.design.converged && result.mode.converged && result.mle.converged

    # Every column, to about the last published digit: of the 74 numbers, 67 to the printed
    # digit, 6 within one unit of the last digit, and the backstop's IS% (67.07 against 67.2)
    # 1.3 units away. The test of scripts/replicate_paper.jl pins these counts.
    gaps = differences(result, TABLE4_2007)
    @test gaps.percentiles < 0.06
    @test gaps.et < 0.15
    @test gaps.is < 0.2
    @test gaps.emr < 0.006
    @test gaps.mle < 0.006
    @test gaps.mode < 0.006
    @test round.(result.mle.weights; digits = 2) == TABLE4_2007[:, 7]
    @test round.(result.mode.weights; digits = 2) == TABLE4_2007[:, 8]
    # The package's own weights, to 1e-6: the comparisons above let most of them move by up to
    # 0.009 without failing. A change that moves these has changed a result.
    @test within(result.mle.weights, [0.308040, 0, 0.075880, 0, 0.308040, 0, 0, 0.308040], 1e-6)
    @test within(result.mode.weights, [0.271552, 0.015436, 0.083439, 0.043370, 0.271552, 0.016750, 0.026350, 0.271552],
                 1e-6)

    # Structure: export performance and the backstop are held at the weight of the baseline; four
    # scenarios get exactly nothing under maximum likelihood, none under the prior.
    @test result.mode.epsilon == 0.005 / 8
    @test findall(result.mle.tied) == findall(result.mode.tied) == [5, 8]
    @test findall(result.mle.zero) == [2, 4, 6, 7]
    @test all(>(0), result.mode.weights)
    @test within(result.densities[8].values, [-1.04, 1.375, 2.85], 0.006)        # backstop targets (7.1)
    # The constraint costs some concordance: the backstop alone does better than the constrained
    # synthesis, and the unconstrained synthesis better than any single component.
    free = synthesize(reference, baseline, tb.scenarios; modal_baseline = false)
    @test free.mle.emr > maximum(emr(result.design)) > result.mle.emr
    @test maximum(free.mle.weights) > free.mle.weights[1]

    # The synthesis rows: percentiles -0.2, 1.4, 2.7; EMR 0.43; ESS 71.5% and 71.2%, so the
    # scenario set is nearly 30% incomplete.
    t = summary_table(result)
    @test within(hcat(t.P15, t.P50, t.P85)[9:10, :], [-0.2 1.4 2.7; -0.2 1.4 2.7], 0.06)
    @test within(t.emr[9:10], [0.43, 0.43], 0.005)
    @test within(100 .* t.ess[9:10], [71.5, 71.2], 0.1)
    @test 1 - result.mode.ess ≈ 0.288 atol = 0.002

    # With the parameters as printed in the paper (one decimal) instead of the fitted ones, the
    # effective sample sizes come out a point or two lower and the weights barely move.
    printed = synthesize(tb.published.reference, tb.published.baseline, tb.scenarios)
    @test within(printed.mode.weights, result.mode.weights, 0.01)
    @test all(0.005 .< ess(result.design) .- ess(printed.design) .< 0.04)
end

@testitem "Synthesis: Table 6 of the paper, three percentiles" tags = [:synthesis, :replication] setup = [SynthesisSetup] begin
    tb = TB.dec2007
    reference, baseline = fitted_reference(tb.outlook_at_risk), fitted_baseline(tb)
    # Each scenario: its median with the baseline's 70 percent band around it, (6.5).
    scenarios = [Scenario(s.name; median = s.spec.values[1], band = (0.15, 0.85)) for s in tb.scenarios]
    result = synthesize(reference, baseline, scenarios)

    gaps = differences(result, TABLE6_2007)
    @test gaps.percentiles < 0.06
    @test gaps.et < 0.5              # the backstop: 27.3 for 27.7; its targets are sample percentiles in the paper
    @test gaps.is < 1.0              # the backstop again; the others within 0.2
    @test gaps.emr < 0.008
    @test gaps.mle < 0.006
    @test gaps.mode < 0.006
    @test round.(result.mle.weights; digits = 2) == TABLE6_2007[:, 7]
    @test findall(result.mle.tied) == findall(result.mode.tied) == [5, 8]
    @test findall(result.mle.zero) == [2, 4, 6, 7]
    @test within(result.densities[8].values, [-1.55, 1.375, 3.10], 1e-6)

    t = summary_table(result)
    @test within(hcat(t.P15, t.P50, t.P85)[9:10, :], [-0.3 1.4 2.8; -0.3 1.4 2.8], 0.06)
    @test within(t.emr[9:10], [0.44, 0.44], 0.006)
    @test within(100 .* t.ess[9:10], [73.0, 72.7], 0.3)

    # More information on the scenarios moves the answer little: the paper's point in §6.5.
    medians = synthesize(reference, baseline, tb.scenarios)
    @test within(result.mode.weights, medians.mode.weights, 0.03)
    @test result.mode.emr > medians.mode.emr
end

@testitem "Synthesis: Tables 4 and 5 of the paper, December 2018" tags = [:synthesis, :replication] setup = [SynthesisSetup] begin
    tb = TB.dec2018
    baseline = fitted_baseline(tb)                    # skewed to the right: the interval is asymmetric
    @test quantile.(baseline, [0.15, 0.5, 0.85]) ≈ [1.2, 2.4, 3.9] atol = 1e-10

    # --- Table 4: the NY Fed reference.
    result = synthesize(fitted_reference(tb.outlook_at_risk), baseline, tb.scenarios)
    @test result.names == ["Baseline", "Financial-based recession", "Stronger supply side",
                           "Greater interest rate sensitivity", "Foreign slowdown", "Backstop"]
    t = summary_table(result)
    gaps = differences(result, TABLE4_2018)
    # Percentiles: the recession scenario is printed with P50 = -0.6 for a median of -0.7, the
    # resampling noise of a tilt with an effective sample size of 0.6%.
    @test gaps.percentiles < 0.11
    @test within(hcat(t.P15, t.P50, t.P85)[[1, 3, 4, 5], :], TABLE4_2018[[1, 3, 4, 5], 1:3], 0.06)
    @test gaps.et < 0.15
    @test within(100 .* t.ess[1:5], TABLE4_2018[1:5, 5], 0.2)
    @test 100 * t.ess[6] ≈ 37.9 atol = 2.5            # the backstop, built on that noisy tilt
    @test gaps.emr < 0.006
    @test gaps.mle < 0.008
    @test gaps.mode < 0.006
    @test round.(result.mode.weights; digits = 2) == TABLE4_2018[:, 8]
    @test findall(result.mle.zero) == [3] && !any(result.mle.tied) && !any(result.mode.tied)
    @test within(hcat(t.P15, t.P50, t.P85)[7:8, :], [0.9 2.2 3.8; 0.9 2.2 3.8], 0.06)
    @test within(t.emr[7:8], [0.48, 0.48], 0.005)
    @test within(100 .* t.ess[7:8], [91.4, 90.9], 0.1)

    # --- Table 5: the Tealbook's own risk assessment as reference. The baseline dominates.
    result = synthesize(fitted_reference(tb.tealbook_risk), baseline, tb.scenarios)
    t = summary_table(result)
    gaps = differences(result, TABLE5_2018)
    @test gaps.percentiles < 0.11
    @test gaps.et < 0.15
    @test gaps.emr < 0.006
    @test gaps.mle < 0.006
    @test gaps.mode < 0.008
    @test round.(result.mle.weights; digits = 2) == TABLE5_2018[:, 7]
    @test within(t.emr[7:8], [0.49, 0.49], 0.005)
    # IS% is the one column that does not agree, and should not: this reference has a lighter
    # right tail than the baseline, a tenth of ∫ p₀²/p lies beyond its one-in-a-million quantile,
    # and the Monte Carlo estimate of the paper overstates the effective sample size. The exact
    # values are lower, by ten points for the baseline (methodology §10.5).
    exact, published = 100 .* t.ess[1:6], TABLE5_2018[:, 5]
    @test all(exact .<= published .+ 0.2)
    @test exact[1] ≈ 67.8 atol = 0.3
    @test published[1] - exact[1] > 9
    @test within(exact[[2, 6]], published[[2, 6]], 0.2)           # the two that are tiny anyway
end

@testitem "Synthesis: December 2019, not in the paper" tags = [:synthesis] setup = [SynthesisSetup] begin
    # The inputs are in the authors' replication files; there are no published results. The
    # analysis runs from the raw percentiles like the others.
    tb = TB.dec2019
    result = synthesize(fitted_reference(tb.outlook_at_risk), fitted_baseline(tb), tb.scenarios)
    t = summary_table(result)
    @test length(result.densities) == 8 && result.mode.converged && result.mle.converged
    @test t.P50[1:7] ≈ [2.1, 1.8, 2.3, 1.9, 3.1, 1.4, 2.5] atol = 1e-9
    @test sum(result.mode.weights) ≈ 1 && all(>(0), result.mode.weights)
    @test all(result.mode.weights .<= result.mode.weights[1])
    @test 0.4 < result.mode.emr < 0.5 && 0 < result.mode.ess < 1
    @test result.mode.emr >= maximum(t.emr[1:1])                  # at least as good as the baseline alone
end

@testitem "Synthesis: December 2019, what the documentation says" tags = [:synthesis] setup = [SynthesisSetup] begin
    # docs/src/tealbook_2019.md reads these results in words. Each statement there is pinned here.
    using Distributions
    tb = TB.dec2019
    baseline = fitted_baseline(tb)
    reference = fitted_reference(tb.outlook_at_risk)
    own = fitted_reference(tb.tealbook_risk)
    # Order: baseline, weaker labor demand, positive hysteresis, lower r*, stronger demand,
    # foreign slowdown, easing of trade tensions, backstop.
    below, above = [2, 6], [3, 5, 7]

    # The references disagree with the baseline in opposite directions.
    @test median(reference) < median(baseline) - 0.5 && std(reference) > 1.5 * std(baseline)
    @test median(own) > median(baseline) && std(own) < std(baseline)
    @test cdf(reference, 0) ≈ 0.16 atol = 0.005
    @test cdf(baseline, 0) ≈ 0.043 atol = 0.002
    @test cdf(own, 0) < 0.02

    # One pair is nearly the same density, and nothing is identical.
    @test isempty(redundant(baseline, tb.scenarios))
    pairs = redundant(baseline, tb.scenarios; atol = 1e-3)
    @test [(p.first, p.second) for p in pairs] ==
          [("Weaker labor demand", "Lower long-run equilibrium federal funds rate")]
    @test pairs[1].emr ≈ 0.4992 atol = 1e-4

    # Against the Outlook-at-Risk the weight goes below the baseline.
    result = synthesize(reference, baseline, tb.scenarios)
    for w in (result.mode.weights, result.mle.weights)
        @test within(w[below], fill(w[1], 2), 1e-8)               # held at the weight of the baseline
    end
    @test all(<(0.03), result.mode.weights[above])
    @test all(==(0), result.mle.weights[[3, 4, 5, 7]])            # the twin of scenario 1 among them
    @test result.mle.weights[2] ≈ 0.33 atol = 0.005
    @test result.mode.weights[2] ≈ 0.25 atol = 0.005
    @test result.mode.weights[4] ≈ 0.12 atol = 0.01
    @test result.mode.weights[8] ≈ 0.07 atol = 0.01               # the backstop does not help
    @test 1 - result.mode.ess ≈ 0.13 atol = 0.005
    @test cdf(mixture(result), 0) ≈ 0.055 atol = 0.003

    # Against the Tealbook's own assessment the reading reverses.
    result_own = synthesize(own, baseline, tb.scenarios)
    @test result_own.mode.weights[3] ≈ result_own.mode.weights[1] atol = 1e-8
    @test result_own.mode.weights[7] ≈ 0.25 atol = 0.01
    @test all(<(0.06), result_own.mode.weights[[2, 4, 6]])
    # Within the rounding of that reference the effective sample size moves and the weights do not.
    probs, values = tb.tealbook_risk
    moved = map((-0.04, 0.04)) do widening
        synthesize(fit_skewt(probs => values .+ widening .* [-1, -1, 0, 1, 1]).distribution, baseline, tb.scenarios)
    end
    @test moved[1].mode.ess ≈ 0.78 atol = 0.005
    @test moved[2].mode.ess ≈ 0.87 atol = 0.005
    for r in moved
        @test r.mode.weights[3] ≈ r.mode.weights[1] atol = 1e-8
        @test r.mode.weights[7] ≈ 0.25 atol = 0.03
    end

    # Without the constraint the baseline gets nothing under maximum likelihood, for little gain.
    free = synthesize(reference, baseline, tb.scenarios; modal_baseline = false)
    @test free.mle.weights[1] == 0
    @test 0 < free.mle.emr - result.mle.emr < 0.002

    # A recession scenario fills part of the gap.
    recession = Scenario("Recession"; score = y -> y < 0, target = 0.8)
    wider = synthesize(reference, baseline, [tb.scenarios; recession])
    @test wider.names[8] == "Recession"
    @test wider.mode.weights[8] ≈ 0.07 atol = 0.01
    @test wider.mode.weights[9] ≈ 0.14 atol = 0.01
    @test cdf(mixture(wider), 0) ≈ 0.12 atol = 0.005
    @test 1 - wider.mode.ess ≈ 0.10 atol = 0.006
    @test wider.mode.emr ≈ 0.482 atol = 0.001
    @test result.mode.emr ≈ 0.474 atol = 0.001
end

@testitem "Synthesis: the result" tags = [:synthesis] setup = [SynthesisSetup] begin
    reference = SkewT(2.7, 2.2, -0.5, 3.4)
    scenarios = [Scenario("Down"; median = -0.35), Scenario("Up"; median = 1.9), Scenario("Model B", Normal(1.0, 1.6))]
    result = synthesize(reference, BASELINE07, scenarios)
    K = 5

    # The parts are what the lower-level functions give.
    @test result.reference === reference
    @test result.densities[1] === BASELINE07
    @test result.densities[2] isa PercentileTilt && result.densities[4] === Normal(1.0, 1.6)
    @test result.densities[5].values == backstop(BASELINE07, scenarios).values
    again = synthesis_weights(result.design)
    @test result.mode.weights == again.weights && result.mode.epsilon == default_epsilon(K)
    @test result.mle.weights == synthesis_weights(result.design; epsilon = 0).weights
    @test result.tilting_ess[1] == 1
    @test result.tilting_ess[2] == tilting_ess(result.densities[2])
    @test result.tilting_ess[4] ≈ ess(BASELINE07, Normal(1.0, 1.6)) rtol = 1e-9     # no tilt: by quadrature

    # The synthesis as a distribution: a second route to its EMR and ESS, and its percentiles.
    for kind in (:mode, :mle)
        w = getfield(result, kind)
        f = mixture(result; weights = kind)
        @test f isa MixtureModel
        @test emr(reference, f) ≈ w.emr atol = 1e-8
        @test ess(reference, f) ≈ w.ess atol = 1e-8
        @test pdf(f, 0.3) ≈ sum(w.weights .* pdf.(result.densities, 0.3))
    end
    @test mixture(result).prior.p == result.mode.weights
    @test_throws ArgumentError mixture(result; weights = :other)

    # The table: one row per component and two for the synthesis.
    t = summary_table(result)
    @test keys(t) == (:name, :P15, :P50, :P85, :tilting_ess, :ess, :emr, :mle, :mode)
    @test all(c -> length(c) == K + 2, t)
    @test t.name == ["Baseline", "Down", "Up", "Model B", "Backstop", "Synthesis (maximum likelihood)", "Synthesis (posterior mode)"]
    @test t.P50[1:3] ≈ [1.3, -0.35, 1.9] atol = 1e-10
    @test t.P15[1] ≈ 0.1 atol = 1e-10
    @test t.P85[1] ≈ 2.5 atol = 1e-10
    @test all(ismissing, t.tilting_ess[K+1:end]) && all(ismissing, t.mle[K+1:end]) && all(ismissing, t.mode[K+1:end])
    @test t.ess[1:K] == ess(result.design) && t.emr[1:K] == emr(result.design)
    @test (t.ess[K+1], t.ess[K+2]) == (result.mle.ess, result.mode.ess)
    @test sum(skipmissing(t.mle)) ≈ 1 && sum(skipmissing(t.mode)) ≈ 1
    f = mixture(result)
    @test cdf.(f, [t.P15[K+2], t.P50[K+2], t.P85[K+2]]) ≈ [0.15, 0.5, 0.85] atol = 1e-8

    # Display.
    @test occursin("SynthesisResult(5 components", sprint(show, result))
    text = sprint(show, MIME"text/plain"(), result)
    for piece in ("Scenario synthesis: 5 components", "P15", "ET%", "IS%", "EMR", "Mode", " 0  Baseline",
                  " 4  Backstop", "Synthesis (posterior mode)", "Scenario-set incompleteness")
        @test occursin(piece, text)
    end
    @test !occursin("NOT", text) && !occursin("-0.00", text)

    # Options.
    bare = synthesize(reference, BASELINE07, scenarios; backstop = false)
    @test !bare.has_backstop && bare.names == ["Baseline", "Down", "Up", "Model B"]
    @test bare.mode.epsilon == default_epsilon(4)
    @test bare.mode.emr <= result.mode.emr + 1e-3                       # fewer components to work with
    custom = synthesize(reference, BASELINE07, scenarios; backstop = Normal(1.3, 3.0))
    @test custom.has_backstop && custom.densities[end] === Normal(1.3, 3.0) && custom.names[end] == "Backstop"
    free = synthesize(reference, BASELINE07, scenarios; modal_baseline = false)
    @test !free.mode.modal_baseline && free.mle.emr >= result.mle.emr
    strong = synthesize(reference, BASELINE07, scenarios; epsilon = 10)
    @test strong.mode.epsilon == 10 && within(strong.mode.weights, fill(0.2, 5), 0.01)
    @test strong.mle.weights == result.mle.weights                      # maximum likelihood ignores it
    other = synthesize(reference, BASELINE07, scenarios; probs = (0.05, 0.25, 0.5, 0.975), baseline_name = "Staff forecast")
    @test keys(summary_table(other))[1:5] == (:name, :P5, :P25, :P50, Symbol("P97.5"))
    @test summary_table(other).name[1] == "Staff forecast"
    @test other.mode.weights == result.mode.weights
    coarse = synthesize(reference, BASELINE07, scenarios; method = Quadrature(; rtol = 1e-6))
    @test length(coarse.design.β) < length(result.design.β)
    @test within(coarse.mode.weights, result.mode.weights, 1e-5)

    # Distributions without names, and any collection of scenarios.
    plain = synthesize(reference, BASELINE07, (Normal(0.0, 1.5), Scenario("Up"; median = 1.9)); backstop = false)
    @test plain.names == ["Baseline", "Scenario 1", "Up"]

    @test_throws ArgumentError synthesize(reference, BASELINE07, Scenario[])                # backstop of nothing
    @test synthesize(reference, BASELINE07, Scenario[]; backstop = false).mode.weights == [1.0]
    # A backstop given as a distribution needs no scenario: it is the same mixture as with that
    # distribution as the one scenario. It was refused ("a backstop needs at least one scenario").
    lone = synthesize(reference, BASELINE07, Scenario[]; backstop = Normal(1.3, 3.0))
    @test lone.names == ["Baseline", "Backstop"]
    @test lone.mode.weights == synthesize(reference, BASELINE07, [Normal(1.3, 3.0)]; backstop = false).mode.weights

    # One scenario, or one distribution, in the place of a collection failed inside, with a
    # MethodError for `iterate` or `length`.
    @test_throws "takes a collection of scenarios; got a single Scenario" synthesize(reference, BASELINE07, scenarios[1])
    @test_throws "takes a collection of scenarios; got a single distribution" synthesize(reference, BASELINE07, Normal())
    @test_throws "takes a collection of scenarios" backstop(BASELINE07, scenarios[1])
    @test_throws "takes a collection of scenarios" redundant(BASELINE07, scenarios[1])
    # A baseline that gives no probability to where a scenario is has no backstop. The refusal was
    # the tilt's, of percentiles the user never gave, and did not name the backstop.
    remote = [Scenario("Far", Normal(60, 1)), Scenario("Near", Normal(1, 1))]
    @test_throws "the backstop" synthesize(reference, Normal(), remote)
    @test_throws "`backstop = false`" synthesize(reference, Normal(), remote)
    @test synthesize(reference, Normal(), remote; backstop = false).names == ["Baseline", "Far", "Near"]
    @test_throws "strictly increasing" backstop(BASELINE07, scenarios; probs = (0.5, 0.15))
    # Two components of the same name are kept, with a warning: they were told apart by nothing.
    twice = [Scenario("Up"; median = 1.9), Scenario("Up"; median = 2.4)]
    pair = @test_logs (:warn, r"more than one component has the name \"Up\""i) synthesize(reference, BASELINE07, twice; backstop = false)
    @test pair.names == ["Baseline", "Up", "Up"]
    @test_logs (:warn, r"the name \"Baseline\"") synthesize(reference, BASELINE07, [Scenario("Baseline"; median = 1.9)]; backstop = false)
    @test_logs (:warn, r"the name \"A\"") synthesize(reference, [Scenario("A", Normal(1, 2)), Scenario("A", Normal(3, 2))])

    # Two percentile columns of one name are refused before anything is computed: the table and
    # the display of the result threw afterwards ("duplicate field name in NamedTuple").
    @test_throws "P50" synthesize(reference, BASELINE07, scenarios; probs = (0.15, 0.5, 0.5))
    @test_throws "same name" synthesize(reference, BASELINE07, scenarios; probs = (1e-9, 2e-9))   # both P0
    @test keys(summary_table(synthesize(reference, BASELINE07, scenarios; probs = 0.5)))[2] == :P50
    @test_throws ArgumentError synthesize(reference, BASELINE07, scenarios; probs = (0.5, 1.0))
    @test_throws ArgumentError synthesize(reference, BASELINE07, [1.0, 2.0])
    @test_throws ArgumentError synthesize(reference, BASELINE07, scenarios; epsilon = -1)
end

@testitem "Synthesis: the Tealbook inputs" tags = [:synthesis] setup = [SynthesisSetup] begin
    for tb in (TB.dec2007, TB.dec2018, TB.dec2019)
        @test tb.description isa String
        @test first(tb.baseline) == [0.15, 0.5, 0.85] && issorted(last(tb.baseline))
        @test all(s -> s isa Scenario, tb.scenarios)
        @test first(tb.outlook_at_risk) == [0.10, 0.25, 0.50, 0.75, 0.90] && issorted(last(tb.outlook_at_risk))
        @test allunique(s.name for s in tb.scenarios)
    end
    @test length.((TB.dec2007.scenarios, TB.dec2018.scenarios, TB.dec2019.scenarios)) == (6, 4, 6)
    @test [s.spec.values[1] for s in TB.dec2007.scenarios] == [0.95, -0.35, 1.70, 1.90, 1.20, 1.55]   # unrounded
    @test TB.dec2007.excluded == ["More room to grow" => 1.90]
    @test last.(TB.dec2018.excluded) == [2.4, 2.4] == fill(last(TB.dec2018.baseline)[2], 2)
    @test TB.dec2007.tealbook_risk === nothing && TB.dec2019.published === nothing
    # The Tealbook's own risk percentiles are forecast errors added to the point forecast.
    @test last(TB.dec2018.tealbook_risk) ≈ 2.4 .+ [-1.7, -1.1, 0.1, 1.2, 1.9]
    @test last(TB.dec2019.tealbook_risk) ≈ 2.1 .+ [-1.5, -0.9, 0.2, 1.4, 2.1]

    # The published skew-t distributions give back the percentiles they were fitted to, to the
    # one decimal of their parameters.
    p = TB.dec2007.published
    @test params(p.reference) == (2.7, 2.2, -0.5, 3.4) && params(p.baseline) == (1.3, 1.1, 0.0, 50.0)
    @test within(quantile.(p.reference, first(TB.dec2007.outlook_at_risk)), last(TB.dec2007.outlook_at_risk), 0.15)
    p = TB.dec2018.published
    @test within(quantile.(p.reference, first(TB.dec2018.outlook_at_risk)), last(TB.dec2018.outlook_at_risk), 0.15)
    @test within(quantile.(p.tealbook_reference, first(TB.dec2018.tealbook_risk)), last(TB.dec2018.tealbook_risk), 0.15)
    @test within(quantile.(p.baseline, first(TB.dec2018.baseline)), last(TB.dec2018.baseline), 0.1)

    # The published parameters give a synthesis too. (The example in the documentation of the
    # data fits the densities to the percentiles, as the replication of Table 4 above does.)
    tb = TB.dec2007
    @test synthesize(tb.published.reference, tb.published.baseline, tb.scenarios) isa SynthesisResult
end

@testitem "Synthesis: a backstop that copies a scenario" tags = [:synthesis] setup = [SynthesisSetup] begin
    # The backstop of a single median tilt is that tilt again: the baseline tilted to the
    # scenario's own 15th, 50th and 85th percentiles. The two share a weight, each held below the
    # baseline's, and a weight on the backstop says nothing about what the scenarios miss.
    tb = TB.dec2007
    reference, baseline = fitted_reference(tb.outlook_at_risk), fitted_baseline(tb)
    single = [Scenario("Credit crunch"; median = -0.35)]
    copied = @test_logs (:warn, r"backstop is the same density as the scenario \"Credit crunch\"") match_mode = :any synthesize(reference, baseline, single)
    alone = synthesize(reference, baseline, single; backstop = false)
    @test copied.mle.weights[2] + copied.mle.weights[3] ≈ alone.mle.weights[2] atol = 1e-6
    @test copied.mle.emr ≈ alone.mle.emr atol = 1e-10
    # With a second scenario the backstop is a density of its own, and nothing is said.
    pair = [single; Scenario("More room to grow"; median = 1.9)]
    @test (@test_logs synthesize(reference, baseline, pair)).has_backstop
end

@testitem "Synthesis: scenarios without a baseline" tags = [:synthesis, :joint] setup = [SynthesisSetup] begin
    using StableRNGs

    # Three scenarios and no central projection among them; the numbers are invented. The one
    # given first is the one the reference favours least: called the baseline, it would be held
    # at the weight of the heaviest.
    reference = fit_skewt([0.10, 0.25, 0.50, 0.75, 0.90] => [2.0, 2.6, 3.2, 3.9, 4.8]).distribution
    A, B, C = SkewT(2.6, 0.6, 0.0, 50.0), SkewT(3.3, 0.6, 0.0, 50.0), SkewT(4.2, 0.8, 0.0, 50.0)
    scenarios = [Scenario("C", C), Scenario("A", A), Scenario("B", B)]
    result = synthesize(reference, scenarios)
    K = 3

    # The result: the scenarios and nothing else, no component set apart.
    @test result isa SynthesisResult
    @test !result.has_baseline && !result.has_backstop
    @test result.names == ["C", "A", "B"]
    @test result.reference === reference && all(result.densities .=== [C, A, B])
    @test isempty(result.tilting_ess)
    @test !result.mode.modal_baseline && !result.mle.modal_baseline && !any(result.mode.tied)
    @test result.mode.epsilon == default_epsilon(K) && result.mle.epsilon == 0
    @test result.mode.weights == synthesis_weights(result.design; modal_baseline = false).weights
    @test result.mle.weights == synthesis_weights(result.design; epsilon = 0, modal_baseline = false).weights
    @test result.mode.converged && result.mle.converged && result.mode.unique

    # No scenario is favoured: the first is outweighed by the two others.
    @test result.mode.weights[1] < result.mode.weights[3] < result.mode.weights[2]
    @test within(result.mode.weights, [0.2833, 0.4026, 0.3140], 1e-4)
    # The weights are the maximum over the whole simplex: no point of a grid of it does better.
    objective(α) = log(emr(result.design, α)) + result.mode.epsilon * sum(log, α)
    grid = [[i, j, 100 - i - j] ./ 100 for i in 1:98 for j in 1:(99 - i)]
    @test all(α -> objective(α) <= objective(result.mode.weights), grid)
    @test within(argmax(objective, grid), result.mode.weights, 0.01)

    # With the first scenario called the baseline: the same weights once the constraint is off,
    # and other weights with it on, the first held at the weight of the heaviest, at a lower EMR.
    free = synthesize(reference, C, scenarios[2:3]; backstop = false, modal_baseline = false)
    @test free.mode.weights == result.mode.weights && free.mle.weights == result.mle.weights
    held = synthesize(reference, C, scenarios[2:3]; backstop = false)
    @test held.mode.weights[1] == maximum(held.mode.weights) && held.mode.tied == [false, true, false]
    @test held.mode.emr < result.mode.emr - 1e-3

    # In any order.
    for order in ([2, 3, 1], [3, 1, 2], [3, 2, 1], [1, 3, 2])
        again = synthesize(reference, scenarios[order])
        @test again.names == result.names[order]
        @test within(again.mode.weights, result.mode.weights[order], 1e-10)
        @test within(again.mle.weights, result.mle.weights[order], 1e-10)
    end

    # A reference that is a mixture of the scenarios gives its weights back, whichever is the
    # largest (methodology §2).
    spanned = synthesize(MixtureModel([A, B, C], [0.2, 0.5, 0.3]), [A, B, C])
    @test spanned.names == ["Scenario 1", "Scenario 2", "Scenario 3"]
    @test within(spanned.mle.weights, [0.2, 0.5, 0.3], 1e-8)
    @test spanned.mle.emr ≈ 0.5 atol = 1e-12
    @test spanned.mle.ess ≈ 1 atol = 1e-10

    # The synthesis as a distribution, its distance from the reference, and copies among the
    # scenarios.
    f = mixture(result)
    @test f isa MixtureModel
    @test emr(reference, f) ≈ result.mode.emr atol = 1e-8
    @test residual_divergence(result) == 0.5 - result.mode.emr
    @test isempty(redundant(result))
    copies = [Scenario("A", A), Scenario("A again", A), Scenario("B", B)]
    doubled = @test_logs (:warn, r"not unique") match_mode = :any synthesize(reference, copies)
    @test only(redundant(doubled)).first == "A" && only(redundant(doubled)).second == "A again"
    @test doubled.mode.weights[1] ≈ doubled.mode.weights[2] atol = 1e-9
    @test occursin("Not distinguishable", sprint(show, MIME"text/plain"(), doubled))

    # The table: the columns of a synthesis with a baseline, the distance from it empty.
    t = summary_table(result)
    @test keys(t) == (:name, :P15, :P50, :P85, :tilting_ess, :ess, :emr, :mle, :mode)
    @test all(c -> length(c) == K + 2, t)
    @test t.name == ["C", "A", "B", "Synthesis (maximum likelihood)", "Synthesis (posterior mode)"]
    @test t.tilting_ess isa Vector{Union{Missing,Float64}} && all(ismissing, t.tilting_ess)
    @test t.P50[1:K] ≈ [4.2, 2.6, 3.3] atol = 1e-10
    @test t.ess[1:K] == ess(result.design) && t.emr[1:K] == emr(result.design)
    @test collect(skipmissing(t.mode)) == result.mode.weights
    @test cdf.(f, [t.P15[K+2], t.P50[K+2], t.P85[K+2]]) ≈ [0.15, 0.5, 0.85] atol = 1e-8

    # Display: numbered from 1, and no column of distances from a baseline.
    @test occursin("SynthesisResult(3 components without a baseline", sprint(show, result))
    text = sprint(show, MIME"text/plain"(), result)
    for piece in ("Scenario synthesis without a baseline: 3 components", "P15", "IS%", "EMR", "Mode", "\n 1  C",
                  "\n 3  B", "Synthesis (posterior mode)", "Scenario-set incompleteness")
        @test occursin(piece, text)
    end
    for piece in ("ET%", "\n 0  ", "Held at", "NOT", "-0.00")
        @test !occursin(piece, text)
    end

    # Options, and any collection of scenarios.
    strong = synthesize(reference, scenarios; epsilon = 10)
    @test strong.mode.epsilon == 10 && within(strong.mode.weights, fill(1 / 3, 3), 0.01)
    @test strong.mle.weights == result.mle.weights                      # maximum likelihood ignores it
    other = synthesize(reference, scenarios; probs = (0.05, 0.5), variables = :inflation)
    @test keys(summary_table(other))[1:3] == (:name, :P5, :P50) && other.variables == ["inflation"]
    @test other.mode.weights == result.mode.weights
    @test synthesize(reference, (A, B, C)).names == ["Scenario 1", "Scenario 2", "Scenario 3"]
    @test synthesize(reference, (d for d in (A, Scenario("B", B)))).names == ["Scenario 1", "B"]
    @test synthesize(reference, [A]).mode.weights == [1.0]
    sampled = synthesize(reference, scenarios; method = MonteCarlo(50_000; rng = StableRNG(1)))
    @test within(sampled.mode.weights, result.mode.weights, 0.02)
    @test sampled.mode.emr ≈ result.mode.emr atol = 5e-3

    # What needs a baseline is refused, with the reason. A scenario known by its median, passed
    # on with the reference in the baseline's place, would have come out as a tilt of the
    # reference.
    @test_throws "only on a baseline" synthesize(reference, [Scenario("A", A), Scenario("Down"; median = 1.0)])
    @test_throws "only on a baseline" synthesize(reference, TB.dec2007.scenarios)
    @test_throws "takes a collection of scenarios" synthesize(reference, A)        # a baseline, its scenarios left out
    @test_throws "takes a collection of scenarios" synthesize(reference, scenarios[1])
    @test_throws "at least one scenario" synthesize(reference, Scenario[])
    @test_throws "same variables as the reference" synthesize(reference, [MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])])
    @test_throws "expected a continuous distribution" synthesize(reference, [1.0, 2.0])
    @test_throws ArgumentError synthesize(reference, scenarios; probs = (0.5, 1.0))
    @test_throws ArgumentError synthesize(reference, scenarios; epsilon = -1)
    # No backstop to build, no constraint to lift, no baseline to name.
    @test_throws MethodError synthesize(reference, scenarios; backstop = false)
    @test_throws MethodError synthesize(reference, scenarios; modal_baseline = false)
    @test_throws MethodError synthesize(reference, scenarios; baseline_name = "Central")

    # Two variables: joint distributions, on the grid.
    joint = GaussianCopulaDistribution([SkewT(1.8, 1.4, -0.6, 6.0), Normal(2.1, 0.9)], 0.3)
    centre = GaussianCopulaDistribution([Normal(2.0, 1.0), Normal(2.0, 0.7)], 0.3)
    moved = [Scenario("Recession", location_shift(centre, [-0.5, 1.6])), Scenario("Boom", location_shift(centre, [3.2, 2.4])),
             Scenario("Stagflation", location_shift(centre, [1.0, 3.0]))]
    two = synthesize(joint, moved; variables = ["Growth", "Inflation"])
    @test two.variables == ["Growth", "Inflation"] && !two.has_baseline && two.design.converged
    @test keys(summary_table(two))[2:7] == (:P15_Growth, :P50_Growth, :P85_Growth, :P15_Inflation, :P50_Inflation, :P85_Inflation)
    @test summary_table(two).P50_Growth[1:3] ≈ [-0.5, 3.2, 1.0] atol = 1e-10
    with = synthesize(joint, moved[1].spec, moved[2:3]; backstop = false, modal_baseline = false)
    @test two.mode.weights == with.mode.weights
    @test_throws "same variables as the reference" synthesize(joint, [Normal()])
    @test_throws "same variables as the reference" synthesize(joint, [MvNormal(zeros(3), [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0])])
    # One variable in a multivariate type, on draws.
    single = synthesize(MvNormal([0.0], ones(1, 1)), [MvNormal([0.5], ones(1, 1)), MvNormal([-0.5], ones(1, 1))];
                        method = MonteCarlo(2000; rng = StableRNG(1)))
    @test single.variables == [""] && within(single.mode.weights, [0.5, 0.5], 0.05)
end
