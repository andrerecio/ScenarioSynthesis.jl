#! format: off
# The synthesis in one call, its results, and the tables of the paper: methodology §10.

@testsnippet SynthesisSetup begin
    using Distributions

    TB = ScenarioSynthesis.Tealbook
    within(a, b, tol) = size(a) == size(b) && all(abs.(a .- b) .<= tol)

    # December 2007 baseline: location and scale from the published percentiles by the closed
    # form (5.7). (Table 3 prints the scale as 1.1; it is 1.146.)
    BASELINE07 = SkewT(1.3, 1.2 / quantile(TDist(50), 0.85), 0.0, 50.0)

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

    # Compare a result with a published table. Tolerances: percentiles are printed to one decimal
    # (and resampled in the paper); IS% runs about one point low because the reference enters
    # with one-decimal parameters; weights and EMR have two decimals.
    function compare(result, published; percentile = 0.1, et = 0.5, is = 1.5, emr = 0.011, weight = 0.011)
        t = summary_table(result)
        K = size(published, 1)
        return (percentiles = within(hcat(t.P15, t.P50, t.P85)[1:K, :], published[:, 1:3], percentile),
                et = within(100 .* t.tilting_ess[1:K], published[:, 4], et),
                is = within(100 .* t.ess[1:K], published[:, 5], is),
                emr = within(t.emr[1:K], published[:, 6], emr),
                mle = within(t.mle[1:K], published[:, 7], weight),
                mode = within(t.mode[1:K], published[:, 8], weight))
    end
end

@testitem "Synthesis: Table 4 of the paper, December 2007" tags = [:synthesis, :replication] setup = [SynthesisSetup] begin
    tb = TB.dec2007
    result = synthesize(tb.published.reference, BASELINE07, tb.scenarios)

    @test result isa SynthesisResult
    @test result.names == ["Baseline"; [s.name for s in tb.scenarios]; "Backstop"]
    @test result.has_backstop && length(result.densities) == 8
    @test result.design.converged && result.mode.converged && result.mle.converged
    columns = compare(result, TABLE4_2007)
    @test columns.percentiles
    @test columns.et
    @test columns.is
    @test columns.emr
    @test columns.mle
    @test columns.mode

    # Weights: maximum likelihood equal to the published two decimals; structure as published.
    @test round.(result.mle.weights; digits = 2) == TABLE4_2007[:, 7]
    @test result.mode.epsilon == 0.005 / 8
    @test findall(result.mle.tied) == findall(result.mode.tied) == [5, 8]
    @test findall(result.mle.zero) == [2, 4, 6, 7]
    @test all(>(0), result.mode.weights)
    # The backstop: targets (7.1), and the heaviest weight a non-baseline component can have.
    @test within(result.densities[8].values, [-1.04, 1.375, 2.85], 0.006)
    @test result.mode.weights[8] == result.mode.weights[1]
    # The constraint costs some concordance: the backstop alone does better than the constrained
    # synthesis, and the unconstrained synthesis better than any single component.
    free = synthesize(tb.published.reference, BASELINE07, tb.scenarios; modal_baseline = false)
    @test free.mle.emr > maximum(emr(result.design)) > result.mle.emr
    @test maximum(free.mle.weights) > free.mle.weights[1]

    # The synthesis rows: percentiles -0.2, 1.4, 2.7; EMR 0.43; ESS 71.5% and 71.2%, so the
    # scenario set is nearly 30% incomplete.
    t = summary_table(result)
    @test within(hcat(t.P15, t.P50, t.P85)[9:10, :], [-0.2 1.4 2.7; -0.2 1.4 2.7], 0.06)
    @test within(t.emr[9:10], [0.43, 0.43], 0.005)
    @test within(100 .* t.ess[9:10], [71.5, 71.2], 1.5)
    @test 1 - result.mode.ess ≈ 0.29 atol = 0.02

    # Same numbers as the quadrature check recorded in the methodology (§10.5), tightly.
    @test within(100 .* t.ess[1:8], [61.5, 56.5, 30.7, 64.3, 64.2, 60.3, 63.7, 66.3], 0.06)
    @test within(100 .* t.ess[9:10], [70.4, 70.1], 0.06)
end

@testitem "Synthesis: Table 6 of the paper, three percentiles" tags = [:synthesis, :replication] setup = [SynthesisSetup] begin
    tb = TB.dec2007
    # Each scenario: its median with the baseline's 70 percent band around it, (6.5).
    scenarios = [Scenario(s.name; median = s.spec.values[1], band = (0.15, 0.85)) for s in tb.scenarios]
    result = synthesize(tb.published.reference, BASELINE07, scenarios)

    columns = compare(result, TABLE6_2007)
    @test columns.percentiles
    @test columns.et
    @test columns.is
    @test columns.emr
    @test columns.mle
    @test columns.mode
    @test round.(result.mle.weights; digits = 2) == TABLE6_2007[:, 7]
    @test findall(result.mle.tied) == findall(result.mode.tied) == [5, 8]
    @test findall(result.mle.zero) == [2, 4, 6, 7]
    @test within(result.densities[8].values, [-1.55, 1.375, 3.10], 1e-9)

    t = summary_table(result)
    @test within(hcat(t.P15, t.P50, t.P85)[9:10, :], [-0.3 1.4 2.8; -0.3 1.4 2.8], 0.06)
    @test within(t.emr[9:10], [0.44, 0.44], 0.008)
    @test within(100 .* t.ess[9:10], [73.0, 72.7], 1.5)

    # More information on the scenarios moves the answer little: the paper's point in §6.5.
    medians = synthesize(tb.published.reference, BASELINE07, tb.scenarios)
    @test within(result.mode.weights, medians.mode.weights, 0.03)
    @test result.mode.emr > medians.mode.emr
end

@testitem "Synthesis: December 2018, both references" tags = [:synthesis, :replication] setup = [SynthesisSetup] begin
    # With the published one-decimal parameters of the skewed baseline, which do not reproduce its
    # percentiles exactly (1.24, 2.46, 3.98 for 1.2, 2.4, 3.9): weights and EMR are compared,
    # loosely; percentiles and ET% wait for the fitted baseline.
    tb = TB.dec2018

    # Table 4, NY Fed reference.
    result = synthesize(tb.published.reference, tb.published.baseline, tb.scenarios)
    t = summary_table(result)
    @test result.names == ["Baseline", "Financial-based recession", "Stronger supply side",
                           "Greater interest rate sensitivity", "Foreign slowdown", "Backstop"]
    @test within(t.emr[1:6], [0.47, 0.35, 0.45, 0.45, 0.46, 0.43], 0.006)
    @test within(result.mle.weights, [0.74, 0.04, 0.00, 0.13, 0.02, 0.07], 0.015)
    @test within(result.mode.weights, [0.64, 0.04, 0.04, 0.11, 0.10, 0.08], 0.012)
    @test findall(result.mle.zero) == [3] && !any(result.mle.tied) && !any(result.mode.tied)
    @test within(t.emr[7:8], [0.48, 0.48], 0.005)
    @test within(100 .* t.ess[7:8], [91.4, 90.9], 1.0)
    @test 100 * t.ess[1] ≈ 88.5 atol = 0.5
    @test within(100 .* t.tilting_ess[[2, 6]], [0.6, 2.1], 0.06)      # the two extreme tilts

    # Table 5, Tealbook reference: the baseline takes everything. IS% is not compared: the
    # published Monte Carlo values are biased upwards for this reference (methodology §10.5).
    result = synthesize(tb.published.tealbook_reference, tb.published.baseline, tb.scenarios)
    t = summary_table(result)
    @test result.mle.weights == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    @test within(result.mode.weights, [0.89, 0.01, 0.05, 0.02, 0.02, 0.01], 0.025)
    @test within(t.emr[1:6], [0.49, 0.33, 0.47, 0.44, 0.45, 0.40], 0.015)
    @test within(t.emr[7:8], [0.49, 0.49], 0.006)
    @test t.ess[7] == t.ess[1]                                        # that synthesis is the baseline
    @test within([t.P15[7], t.P50[7], t.P85[7]], [t.P15[1], t.P50[1], t.P85[1]], 1e-8)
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

    # The example in the documentation of the data runs.
    tb = TB.dec2007
    @test synthesize(tb.published.reference, tb.published.baseline, tb.scenarios) isa SynthesisResult
end
