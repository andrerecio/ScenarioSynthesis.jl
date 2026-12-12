#! format: off
# Monte Carlo evaluator: docs/method/methodology.md §8.1–8.3.

@testsnippet MonteCarloSetup begin
    using Distributions
    using StableRNGs

    # Largest difference between two collections, element by element.
    gap(a, b) = maximum(abs, a .- b)

    # Standard error of the expected misclassification rate of component `j`, from a design with
    # weights that are not normalised: the estimate is an average of r / (1 + r) over the draws.
    function emr_stderr(design, j)
        n = length(design.β)
        r = n .* design.M[:, j]
        return std(r ./ (1 .+ r)) / sqrt(n)
    end
end

@testitem "Monte Carlo: the sample formulas of the paper" tags = [:montecarlo, :evaluation] setup = [MonteCarloSetup] begin
    p, f1, f2 = SkewT(2.7, 2.2, -0.5, 3.4), Normal(1.3, 1.1), SkewT(0.5, 1.5, 1.0, 8.0)
    n = 20_000
    design = discretize(p, [f1, f2], MonteCarlo(n; rng = StableRNG(11)))
    y = design.nodes
    @test y == rand(StableRNG(11), p, n)                # the nodes are the draws, in order
    @test design.β == fill(1 / n, n)
    @test design.refmass == 1
    @test design.converged

    # Self-normalised importance weights, (8.1) and (8.2).
    ratios = hcat(pdf.(f1, y) ./ pdf.(p, y), pdf.(f2, y) ./ pdf.(p, y))
    W = ratios ./ sum(ratios; dims = 1)
    @test gap(design.M, W) < 1e-15
    @test gap(design.mass, [1.0, 1.0]) < 1e-12
    @test gap(captured_mass(design), vec(mean(ratios; dims = 1))) < 1e-12
    α = [0.3, 0.7]
    w = W * α
    @test emr(design, α) ≈ mean(w ./ (w .+ 1 / n)) rtol = 1e-12
    @test ess(design, α) ≈ 1 / (n * sum(abs2, w)) rtol = 1e-12
    @test ess(design, 2) ≈ 1 / (n * sum(abs2, W[:, 2])) rtol = 1e-12
    @test emr(design, 1) ≈ mean(W[:, 1] ./ (W[:, 1] .+ 1 / n)) rtol = 1e-12

    # Without normalisation the weights are the density ratios over n.
    raw = discretize(p, [f1, f2], MonteCarlo(n; rng = StableRNG(11), normalize = false))
    @test raw.nodes == y
    @test gap(raw.M, ratios ./ n) < 1e-15
    @test gap(raw.mass, captured_mass(raw)) < 1e-12
    @test gap(captured_mass(raw), captured_mass(design)) < 1e-12
    @test emr(raw, 1) ≈ mean(ratios[:, 1] ./ (1 .+ ratios[:, 1])) rtol = 1e-12
    @test ess(raw, 1) ≈ mean(ratios[:, 1])^2 / mean(abs2, ratios[:, 1]) rtol = 1e-12
    # The effective sample size does not depend on the normalisation.
    @test ess(raw, 1) ≈ ess(design, 1) rtol = 1e-12

    # The estimate of the EMR is at most 0.5 on every sample with normalised weights, as the rate
    # itself is. Without normalisation each draw adds a number between 0 and 1, and a small sample
    # can give more: two draws below 0.5 give 2/3 for Uniform(0, 0.5) against Uniform(0, 1).
    @test all(seed -> emr(discretize(p, [f1, f2], MonteCarlo(3; rng = StableRNG(seed))), [0.5, 0.5]) <= 0.5, 1:200)
    seed = findfirst(s -> all(<(0.5), rand(StableRNG(s), Uniform(0, 1), 2)), 1:100)
    small = discretize(Uniform(0, 1), [Uniform(0, 0.5)], MonteCarlo(2; rng = StableRNG(seed), normalize = false))
    @test emr(small, 1) ≈ 2 / 3 rtol = 1e-15
end

@testitem "Monte Carlo: agreement with quadrature" tags = [:montecarlo, :evaluation] setup = [MonteCarloSetup] begin
    cases = [(Normal(), [Normal(1, 1), Normal(-0.3, 0.8)]),
             (SkewT(2.7, 2.2, -0.5, 3.4), [SkewT(1.3, 1.146, 0.0, 50.0), SkewT(1.9, 1.146, 0.0, 50.0)]),
             (TDist(5), [Normal(0.2, 1.3), SkewT(0.0, 1.0, 2.0, 12.0)]),
             (LogNormal(0, 0.6), [LogNormal(-0.1, 0.45), LogNormal(0.2, 0.5)])]
    n = 200_000
    for (c, (p, components)) in enumerate(cases)
        exact = discretize(p, components)
        raw = discretize(p, components, MonteCarlo(n; rng = StableRNG(100 + c), normalize = false))
        normalised = discretize(p, components, MonteCarlo(n; rng = StableRNG(200 + c)))
        for j in 1:2
            se = emr_stderr(raw, j)
            @test 1e-4 < se < 2e-3
            @test abs(emr(raw, j) - emr(exact, j)) < 4se
            @test abs(emr(normalised, j) - emr(exact, j)) < 5se
            @test ess(raw, j) ≈ ess(exact, j) atol = 0.01
            @test ess(normalised, j) ≈ ess(exact, j) atol = 0.01
        end
        @test gap(captured_mass(raw), [1.0, 1.0]) < 0.01
        @test gap(captured_mass(normalised), [1.0, 1.0]) < 0.01
        α = [0.35, 0.65]
        @test emr(normalised, α) ≈ emr(exact, α) atol = 2e-3
        @test ess(normalised, α) ≈ ess(exact, α) atol = 0.01
        # Weights found on the sample are close to those found by quadrature.
        @test gap(synthesis_weights(normalised).weights, synthesis_weights(exact).weights) < 0.02
    end

    # The Gaussian example of the paper: EMR 0.398 and ESS exp(-1) at a distance of one.
    @test emr(Normal(), Normal(1, 1); method = MonteCarlo(n; rng = StableRNG(5))) ≈ 0.3982 atol = 2e-3
    @test ess(Normal(), Normal(1, 1); method = MonteCarlo(n; rng = StableRNG(5))) ≈ exp(-1) atol = 0.01

    # The error falls like 1 / √n: a hundred times the draws, a tenth of the standard error.
    p, f = Normal(), Normal(1, 1)
    small = emr_stderr(discretize(p, (f,), MonteCarlo(4_000; rng = StableRNG(6), normalize = false)), 1)
    large = emr_stderr(discretize(p, (f,), MonteCarlo(400_000; rng = StableRNG(7), normalize = false)), 1)
    @test small / large ≈ 10 rtol = 0.05
end

@testitem "Monte Carlo: what a sample cannot see" tags = [:montecarlo, :evaluation] setup = [MonteCarloSetup] begin
    n = 50_000

    # A sample from U(0,1) sees half of U(0,2) (methodology §8.2). Normalised weights then report
    # perfect concordance; the captured mass is what gives it away. Here every draw has the same
    # density ratio, so there is no sampling error at all.
    normalised = discretize(Uniform(0, 1), (Uniform(0, 2),), MonteCarlo(n; rng = StableRNG(1)))
    @test emr(normalised, 1) ≈ 0.5 rtol = 1e-12
    @test ess(normalised, 1) ≈ 1 rtol = 1e-12
    @test captured_mass(normalised)[1] ≈ 0.5 rtol = 1e-12
    @test normalised.mass[1] ≈ 1 rtol = 1e-12
    raw = discretize(Uniform(0, 1), (Uniform(0, 2),), MonteCarlo(n; rng = StableRNG(1), normalize = false))
    @test emr(raw, 1) ≈ 1 / 3 rtol = 1e-10
    @test captured_mass(raw)[1] ≈ 0.5 rtol = 1e-12
    @test emr(Uniform(0, 1), Uniform(0, 2)) ≈ 1 / 3 atol = 1e-10       # quadrature: the truth
    @test ess(Uniform(0, 1), Uniform(0, 2)) == 0

    # The other way round nothing is missed, and half the draws carry no weight.
    covered = discretize(Uniform(0, 2), (Uniform(0, 1),), MonteCarlo(n; rng = StableRNG(2)))
    @test captured_mass(covered)[1] ≈ 1 atol = 0.02
    @test emr(covered, 1) ≈ 1 / 3 atol = 5e-3
    @test ess(covered, 1) ≈ 1 / 2 atol = 0.01
    @test count(iszero, covered.M) ≈ n / 2 rtol = 0.03

    # A component with much heavier tails than the reference: the effective sample size is zero,
    # and the sample estimate is a positive number that means nothing.
    @test ess(TDist(6), TDist(2)) == 0
    heavy = discretize(TDist(6), (TDist(2),), MonteCarlo(n; rng = StableRNG(3)))
    @test 1e-3 < ess(heavy, 1) < 1
    # The expected misclassification rate has a bounded integrand and is estimated as usual.
    @test emr(heavy, 1) ≈ emr(TDist(6), TDist(2)) atol = 5e-3

    # The same near the end of a support: close to zero a log-normal density vanishes faster
    # than any power, a gamma density does not, and ∫ f² / p diverges there. The sample reports
    # an effective sample size of 85%, with nothing to suggest that it is wrong.
    p, f = LogNormal(0, 0.6), Gamma(3.0, 0.4)
    @test ess(p, f) < 1e-100
    blind = discretize(p, (f,), MonteCarlo(200_000; rng = StableRNG(5)))
    @test 0.7 < ess(blind, 1) < 0.95
    @test captured_mass(blind)[1] ≈ 1 atol = 0.01
    @test emr(blind, 1) ≈ emr(p, f) atol = 3e-3

    # A component that no draw reaches cannot be normalised; without normalisation it is a
    # column of zeros.
    far = Uniform(10, 11)
    @test_throws ArgumentError discretize(Uniform(0, 1), (far,), MonteCarlo(100; rng = StableRNG(4)))
    empty = discretize(Uniform(0, 1), (Uniform(0, 2), far), MonteCarlo(100; rng = StableRNG(4), normalize = false))
    @test captured_mass(empty)[2] == 0
    @test all(iszero, empty.M[:, 2])
    @test emr(empty, 2) == 0
    @test emr(empty, [0.5, 0.5]) ≈ 0.2 rtol = 1e-12       # (1/4) / (1 + 1/4)
end

@testitem "Monte Carlo: tilted components" tags = [:montecarlo, :evaluation, :tilting] setup = [MonteCarloSetup] begin
    reference = SkewT(2.7, 2.2, -0.5, 3.4)
    baseline = SkewT(1.3, 1.146, 0.0, 50.0)
    low = tilt(baseline, 0.5 => -0.35)
    band = tilt(baseline, [0.15, 0.5, 0.85] => [-0.2, 1.0, 2.2])
    nested = tilt(low, 0.9 => 2.0)                       # a tilt of a tilt
    components = [baseline, low, band, nested, baseline]
    n = 20_000

    # The baseline's density is shared between the components; the result is the same as
    # evaluating each density on its own.
    design = discretize(reference, components, MonteCarlo(n; rng = StableRNG(21), normalize = false))
    y = design.nodes
    for (j, d) in enumerate(components)
        direct = exp.(logpdf.(d, y) .- logpdf.(reference, y)) ./ n
        @test gap(design.M[:, j], direct) < 1e-14 * maximum(direct)
    end
    @test design.M[:, 1] == design.M[:, 5]

    exact = discretize(reference, components)
    for j in 1:4
        @test emr(design, j) ≈ emr(exact, j) atol = 0.01
        @test captured_mass(design)[j] ≈ 1 atol = 0.03
    end

    # A draw exactly on a target belongs to the interval below it, as for the density.
    edge = tilt(Normal(), 0.5 => 0.4)
    @test logpdf(edge, 0.4) ≈ logpdf(Normal(), 0.4) + log(edge.scale[1])
end

@testitem "Monte Carlo: arguments and reproducibility" tags = [:montecarlo, :evaluation] setup = [MonteCarloSetup] begin
    using Random

    p, components = Normal(), [Normal(0.5, 1), Normal(-0.3, 0.8)]
    a = discretize(p, components, MonteCarlo(1000; rng = StableRNG(9)))
    b = discretize(p, components, MonteCarlo(1000; rng = StableRNG(9)))
    @test a.nodes == b.nodes
    @test a.M == b.M
    @test a.C == b.C

    # The generator is advanced: the same method object gives a new sample each time.
    method = MonteCarlo(1000; rng = StableRNG(9))
    first_design = discretize(p, components, method)
    second_design = discretize(p, components, method)
    @test first_design.nodes == a.nodes
    @test second_design.nodes != a.nodes

    @test MonteCarlo(10) isa EvaluationMethod
    @test MonteCarlo(10).rng === Random.default_rng()
    @test MonteCarlo(10).normalize
    @test discretize(p, components, MonteCarlo(10; rng = StableRNG(1))) isa EvaluationDesign{Float64}
    @test discretize(p, (components[1],), MonteCarlo(10; rng = StableRNG(2))) isa EvaluationDesign      # a tuple
    @test_throws ArgumentError MonteCarlo(1)
    @test_throws ArgumentError discretize(p, [], MonteCarlo(10))
    # Weights that are not normalised overflow when a density ratio over the number of draws
    # exceeds about e^709.78: here a spike of width 1e-310 on the farthest of the draws.
    # Normalised, they do not.
    draws = rand(StableRNG(3), Normal(), 10^4)
    far = draws[argmax(abs.(draws))]
    spike = Normal(far, 1e-310)
    @test logpdf(spike, far) - logpdf(Normal(), far) - log(10^4) > 710
    @test_throws "use `normalize = true`" discretize(Normal(), [spike], MonteCarlo(10^4; rng = StableRNG(3), normalize = false))
    @test discretize(Normal(), [spike], MonteCarlo(10^4; rng = StableRNG(3))).mass ≈ [1.0]
    # A ratio above e^709.78 that the number of draws brings below it: the exponential of the
    # largest log ratio overflowed first. The weights were refused as overflowing without
    # normalisation, and the captured mass was Inf with it. A spike of width 1e-306.
    narrow = Normal(far, 1e-306)
    top = logpdf(narrow, far) - logpdf(Normal(), far)
    @test 709.78 < top < 709.78 + log(10^4)
    for normalize in (true, false)
        design = discretize(Normal(), [narrow], MonteCarlo(10^4; rng = StableRNG(3), normalize))
        @test captured_mass(design)[1] ≈ exp(top - log(10^4)) rtol = 1e-12
    end
    @test discretize(Normal(), [narrow], MonteCarlo(10^4; rng = StableRNG(3), normalize = false)).M[argmax(abs.(draws)), 1] ≈
          exp(top - log(10^4)) rtol = 1e-12
    # The same from log ratios given directly.
    ratios = [vcat([712.0], zeros(99))]
    for normalize in (true, false)
        design = ScenarioSynthesis._importance_design(collect(1.0:100.0), zeros(100), ratios, MonteCarlo(100; normalize))
        @test captured_mass(design)[1] ≈ exp(712 - log(100)) + 0.99 rtol = 1e-12
    end
    # Without normalisation the mass there is 1.65e307, and its cross moment beyond the largest
    # number: the ESS is 0, as the docstring of `ess` says. It was NaN.
    spiked = ScenarioSynthesis._importance_design(collect(1.0:100.0), zeros(100), [vcat([712.0], fill(-1000.0, 99))],
                                                  MonteCarlo(100; normalize = false))
    @test captured_mass(spiked)[1] ≈ exp(712 - log(100)) rtol = 1e-12
    @test ess(spiked, 1) === ess(spiked, [1.0]) === 0.0
    # Weights that do not overflow one by one but add up beyond the largest number: a hundred
    # log ratios of 710 gave weights of 2.5e306, a mass and a captured mass of Inf, and an ESS of
    # NaN. They are refused as the weights that overflow are; normalised, they are 1/100 each.
    level = [fill(710.0, 100)]
    @test_throws "use `normalize = true`" ScenarioSynthesis._importance_design(collect(1.0:100.0), zeros(100), level,
                                                                              MonteCarlo(100; normalize = false))
    @test ScenarioSynthesis._importance_design(collect(1.0:100.0), zeros(100), level, MonteCarlo(100)).M == fill(0.01, 100, 1)
    @test sprint(show, MonteCarlo(500; rng = StableRNG(1))) == "MonteCarlo(500 draws, self-normalised weights)"
    @test sprint(show, MonteCarlo(500; normalize = false)) == "MonteCarlo(500 draws, weights not normalised)"

    # Masses computed elsewhere, with the masses before normalisation recorded.
    kept = EvaluationDesign(1:2, [0.5, 0.5], [0.5 0.25; 0.5 0.75]; captured = [0.8, 1.0])
    @test captured_mass(kept) == [0.8, 1.0]
    @test kept.mass == [1.0, 1.0]
    @test occursin("[0.8, 1.0]", sprint(show, MIME("text/plain"), kept))
    @test_throws DimensionMismatch EvaluationDesign(1:2, [0.5, 0.5], [0.5 0.25; 0.5 0.75]; captured = [0.8])

    # Components of another kind than the reference are refused with a reason, as by quadrature;
    # they gave a MethodError (a joint distribution) or a DomainError (a Poisson).
    joint = GaussianCopulaDistribution([Normal(), Normal()], 0.0)
    @test_throws "continuous univariate" discretize(p, [joint], MonteCarlo(100; rng = StableRNG(1)))
    @test_throws "continuous univariate" discretize(p, [Poisson(2.0)], MonteCarlo(100; rng = StableRNG(1)))

    # Without normalisation a component can have no mass on the draws. Its ESS is 0: no draw of
    # the reference stands for it. It was 0 / 0, NaN, and so was that of the reference as well.
    empty = discretize(Uniform(0, 1), [Uniform(2, 3), Uniform(0, 1)], MonteCarlo(100; rng = StableRNG(1), normalize = false))
    @test empty.mass[1] == 0
    @test ess(empty) == [0.0, ess(empty, 2)]
    @test ess(empty, 2) ≈ 1
    @test ess(empty, [0.5, 0.5]) ≈ ess(empty, 2)                                   # it adds nothing
    @test ess(empty, [1.0, 0.0]) == 0
    # A tiny positive mass still gives a sample ESS of at least one draw in 1000.
    # Its square underflows. Check against the sample formula in higher precision.
    far = discretize(Normal(), [Normal(40, 1)], MonteCarlo(1000; rng = StableRNG(1), normalize = false))
    w = big.(far.M[:, 1])
    expected = Float64(sum(w)^2 / (1000 * sum(abs2, w)))
    @test expected >= 1 / 1000
    @test ess(far, 1) ≈ expected rtol = 1e-12
    @test ess(far, [1.0]) ≈ expected rtol = 1e-12
end

@testitem "Monte Carlo: synthesis of the case study" tags = [:montecarlo, :synthesis, :replication] setup = [MonteCarloSetup] begin
    tb = ScenarioSynthesis.Tealbook.dec2007
    reference = fit_skewt(tb.outlook_at_risk).distribution
    baseline = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution
    exact = synthesize(reference, baseline, tb.scenarios)
    sampled = synthesize(reference, baseline, tb.scenarios; method = MonteCarlo(200_000; rng = StableRNG(2007)))

    @test length(sampled.design.β) == 200_000
    @test sampled.mode.converged
    @test sampled.mle.converged
    @test sampled.mode.emr ≈ exact.mode.emr atol = 2e-3
    @test sampled.mode.ess ≈ exact.mode.ess atol = 6e-3
    @test gap(emr(sampled.design), emr(exact.design)) < 2e-3
    @test gap(ess(sampled.design), ess(exact.design)) < 6e-3
    @test gap(sampled.mode.weights, exact.mode.weights) < 5e-3
    @test gap(sampled.mle.weights, exact.mle.weights) < 5e-3
    # The same components are held at the weight of the baseline, and the same ones are left out.
    @test sampled.mode.tied == exact.mode.tied
    @test sampled.mle.tied == exact.mle.tied
    @test sampled.mle.zero == exact.mle.zero
    @test gap(captured_mass(sampled.design), ones(8)) < 0.01

    # What does not depend on the sample is unchanged: the densities, their percentiles and the
    # distance of each scenario from the baseline.
    @test sampled.tilting_ess == exact.tilting_ess
    table, reference_table = summary_table(sampled), summary_table(exact)
    @test table.P50[1:8] == reference_table.P50[1:8]
    @test table.P15[9] ≈ reference_table.P15[9] atol = 0.02
    @test occursin("Scenario synthesis: 8 components", sprint(show, MIME("text/plain"), sampled))
end

@testitem "Monte Carlo: the replication script" tags = [:montecarlo, :replication] begin
    # scripts/replicate_paper.jl is not part of the package. It is loaded into a module of its
    # own and run on a small sample: the authors' procedure — tilts estimated on a sample from
    # the baseline, percentiles by resampling — must agree with the exact results within its
    # sampling error.
    script = joinpath(pkgdir(ScenarioSynthesis), "scripts", "replicate_paper.jl")
    @test isfile(script)
    replication = Module(:Replication)
    Base.include(replication, script)
    n, runs = 50_000, 2
    result = Core.eval(replication, :(replicate(cases()[1]; n = $n, runs = $runs)))

    rows, K = 10, 8
    @test size(result.published) == size(result.exact) == size(result.sampled) == (rows, 8)
    @test size(result.authors) == (rows, 8, runs)
    @test result.names[[1, K, rows]] == ["Baseline", "Backstop", "Synthesis (posterior mode)"]
    # Two different samples. Not `!=`: the tables have blanks (NaN), and NaN != NaN, so `!=`
    # would hold for two identical tables. `isequal` takes NaN as equal to NaN.
    @test !isequal(result.authors[:, :, 1], result.authors[:, :, 2])
    @test result.authors[1:K, :, 1] != result.authors[1:K, :, 2]        # no blanks there

    # Tolerances by column: percentiles, ET%, IS%, EMR and the two sets of weights. They are
    # several times the largest error seen over thirty runs of this size.
    tolerance = [0.25, 0.25, 0.25, 3.0, 3.0, 0.01, 0.02, 0.02]
    # Cells blank in the second table are skipped; a NaN in the first where the second has a
    # number makes the distance NaN, and the test fail.
    distance(a, b) = [maximum(i -> isnan(b[i, c]) ? 0.0 : abs(a[i, c] - b[i, c]), axes(a, 1)) for c in 1:8]
    for r in 1:runs
        @test all(distance(result.authors[:, :, r], result.exact) .< tolerance)
        @test all(isnan, result.authors[(K + 1):rows, [4, 7, 8], r])     # blank in the paper
        @test !any(isnan, result.authors[1:K, :, r])
        @test sum(result.authors[1:K, 7, r]) ≈ 1
        @test sum(result.authors[1:K, 8, r]) ≈ 1
    end
    @test all(distance(result.sampled, result.exact) .< tolerance)
    # The exact table against the published one: within 0.6 units of the last printed digit for
    # the percentiles, the EMR and the weights, 1.5 for ET% and 2 for IS%. The counts below are
    # what pins the agreement to the printed digit.
    @test all(distance(result.exact, result.published) .< [0.06, 0.06, 0.06, 0.15, 0.2, 0.006, 0.006, 0.006])

    text = Core.eval(replication, :(sprint(io -> report(io, $result; n = $n, runs = $runs))))
    @test occursin("Table 4, December 2007", text)
    @test occursin("Authors' procedure, average of 2 runs of 50000 draws", text)
    @test occursin("Largest difference from the published table", text)
    @test occursin("Of the 74 published numbers, the exact computation gives 67 to the printed digit, " *
                   "6 within one unit of the last digit, 1 further away.", text)
    @test length(Core.eval(replication, :(cases()))) == 4

    # How close the exact computation is to the 264 numbers the paper prints in Tables 4 to 6.
    # The counts are those the documentation states, by the rule of `agreement`: the distance
    # between the published number and the unrounded value, in units of the last printed digit.
    counts = Core.eval(replication, :([agreement(case.published,
                                                 table(synthesize(case.reference, case.baseline, scenarios(case))))
                                       for case in cases()]))
    @test counts == [[67, 6, 1], [47, 8, 3], [46, 6, 6], [66, 6, 2]]
    @test sum(counts) == [226, 26, 12]
    # The README and the home page of the documentation print the first panel and state its counts.
    squash(text) = replace(text, r"\s+" => " ")
    same, close, far = counts[1]
    for page in ("README.md", joinpath("docs", "src", "index.md"))
        words = squash(read(joinpath(pkgdir(ScenarioSynthesis), page), String))
        @test occursin("Of its $(same + close + far) numbers, $same are here to the printed digit, " *
                       "$close within one unit of the last digit, and one", words)
    end
    @test Core.eval(replication, :(agreement([0.4 1.3 2.5 28.7 62.6 0.41 0.31 0.27],
                                             [0.35 1.36 2.61 28.7 62.6 0.41 0.31 0.27]))) == [6, 1, 1]

    # A sample with no draw where a target puts probability cannot be tilted to it: an error that
    # names the interval. The factor of the interval was Inf, and on these 50 draws a scenario
    # with a median of -3 came out with a median of +0.14, an ET% of 0 and 0.375 of the
    # maximum-likelihood weights; a reference draw in such an interval stopped the design.
    using StableRNGs
    @test_throws "none of the 50 baseline draws is at or below -3.0" Core.eval(replication, :(
        authors_procedure((reference = Normal(), baseline = Normal(), medians = [-3.0], band = false);
                          n = 50, rng = $(StableRNG(1)))))
    @test_throws "is in (0.0, 2.0]" Core.eval(replication, :(sample_tilt([-1.0, 3.0], [0.25, 0.75], [0.0, 2.0])))
    @test_throws "is above 0.0" Core.eval(replication, :(sample_tilt([-1.0], [0.5], [0.0])))
    factor, tilting_ess = Core.eval(replication, :(sample_tilt([-1.0, 1.0, 3.0, 5.0], [0.5], [2.0])))
    @test factor == [1.0, 1.0] && tilting_ess == 1.0
end
