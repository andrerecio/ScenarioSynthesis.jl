#! format: off
# Several variables: joint distributions from marginals and a Gaussian copula, their evaluation
# on a grid and on draws, and the synthesis: methodology §12.4 and §12.6.

@testsnippet JointSetup begin
    using Distributions
    using LinearAlgebra
    using StableRNGs

    within(a, b, tol) = size(a) == size(b) && all(abs.(a .- b) .<= tol)
    # Two normal variables with standard deviations 1 and 2 and correlation 0.5: the copula
    # distribution is then the bivariate normal, for which everything is known.
    COVARIANCE = [1.0 1.0; 1.0 4.0]
    NORMALS = GaussianCopulaDistribution([Normal(0, 1), Normal(0, 2)], 0.5)
    # Skewed and heavy-tailed marginals.
    SKEWED = GaussianCopulaDistribution([SkewT(0.0, 1.0, -0.8, 8.0), SkewT(1.0, 0.5, 1.5, 12.0)], 0.6)
    # Distance between two normal distributions with the same covariance, in standard deviations.
    mahalanobis(δ, Σ) = sqrt(dot(δ, Σ \ δ))
end

@testitem "Copula: the distribution" tags = [:copula] setup = [JointSetup] begin
    using ScenarioSynthesis: _normal_score

    @test NORMALS isa ContinuousMultivariateDistribution
    @test length(NORMALS) == 2
    @test NORMALS.correlation == [1.0 0.5; 0.5 1.0]
    @test params(NORMALS) == (NORMALS.marginals, NORMALS.correlation)
    @test mean(SKEWED) == [mean(m) for m in SKEWED.marginals]
    @test var(SKEWED) == [var(m) for m in SKEWED.marginals]
    @test occursin("correlation = 0.5", sprint(show, NORMALS))
    # At the prompt: the marginals and the correlation, not what the constructor derived.
    shown = sprint(show, MIME"text/plain"(), NORMALS)
    @test occursin("of 2 variables", shown)
    @test occursin("correlation: 0.5", shown)
    @test !occursin("logdet", shown)

    # With normal marginals it is the multivariate normal, far tails included.
    mvn = MvNormal(zeros(2), COVARIANCE)
    for x in ([0.0, 0.0], [0.3, -1.2], [-2.5, 4.0], [8.0, -7.0], [30.0, -30.0])
        @test logpdf(NORMALS, x) ≈ logpdf(mvn, x) rtol = 1e-11
    end
    @test pdf(NORMALS, [0.3, -1.2]) ≈ pdf(mvn, [0.3, -1.2]) rtol = 1e-11
    # Three variables, a correlation matrix.
    R = [1.0 0.3 -0.2; 0.3 1.0 0.4; -0.2 0.4 1.0]
    three = GaussianCopulaDistribution([Normal(1, 2), Normal(0, 1), Normal(-1, 0.5)], R)
    σ = [2.0, 1.0, 0.5]
    @test logpdf(three, [0.5, 0.2, -1.3]) ≈ logpdf(MvNormal([1.0, 0.0, -1.0], R .* (σ * σ')), [0.5, 0.2, -1.3]) rtol = 1e-11
    @test occursin("3 variables", sprint(show, three))

    # Without correlation the variables are independent: the density is the product.
    independent = GaussianCopulaDistribution(SKEWED.marginals, 0.0)
    x = [-0.7, 1.4]
    @test logpdf(independent, x) ≈ logpdf(SKEWED.marginals[1], x[1]) + logpdf(SKEWED.marginals[2], x[2]) rtol = 1e-13
    @test logpdf(SKEWED, x) != logpdf(independent, x)
    # Far in the tails the density is still finite and consistent.
    @test logpdf(independent, [-60.0, 45.0]) ≈ logpdf(SKEWED.marginals[1], -60.0) + logpdf(SKEWED.marginals[2], 45.0) rtol = 1e-12
    @test isfinite(logpdf(SKEWED, [-60.0, 45.0]))
    # And correct there with correlation, where the normal scores matter: the points are built
    # from the scores through the marginals' quantiles, a route independent of the density. A
    # clamp of the scores at ±8, as in the authors' code, moves the three by 19, 20 and 2 nats.
    for z in ([-9.0, 8.5], [-12.0, -10.0], [7.5, -8.2])
        point = [z[k] < 0 ? quantile(SKEWED.marginals[k], cdf(Normal(), z[k])) :
                 cquantile(SKEWED.marginals[k], ccdf(Normal(), z[k])) for k in 1:2]
        joint = sum(logpdf(SKEWED.marginals[k], point[k]) for k in 1:2) +
                logpdf(MvNormal(zeros(2), SKEWED.correlation), z) - sum(logpdf.(Normal(), z))
        @test logpdf(SKEWED, point) ≈ joint rtol = 1e-12
    end
    # Columns of a matrix are outcomes.
    X = [0.0 -0.7; 1.0 1.4]
    @test logpdf(SKEWED, X) ≈ [logpdf(SKEWED, X[:, 1]), logpdf(SKEWED, X[:, 2])]

    # Marginals with a bounded support: no density outside it.
    bounded = GaussianCopulaDistribution([Gamma(2.0, 1.0), Normal()], 0.3)
    @test logpdf(bounded, [-1.0, 0.0]) == -Inf
    @test isfinite(logpdf(bounded, [1.0, 0.0]))
    @test insupport(bounded, [1.0, 0.0]) && !insupport(bounded, [-1.0, 0.0])
    # On an end of a bounded support the normal score is infinite. The density of the copula is
    # then 0 for a variable correlated with another, and does not depend on the score for one
    # that is not: independent uniforms had a log density of -Inf on the edges of the square,
    # for 0, and so had one uniform alone.
    square = GaussianCopulaDistribution([Uniform(0, 1), Uniform(0, 1)], 0.0)
    for x in ([0.0, 0.5], [0.5, 1.0], [0.0, 1.0], [1.0, 1.0])
        @test logpdf(square, x) == 0
    end
    @test logpdf(GaussianCopulaDistribution([Uniform(0, 1)], ones(1, 1)), [0.0]) == 0
    @test logpdf(GaussianCopulaDistribution([Uniform(0, 1), Uniform(0, 1)], 0.5), [0.0, 0.5]) == -Inf
    # Three variables, the first independent of the other two: on the end of its support the
    # density is that of the other two.
    block = [1.0 0.0 0.0; 0.0 1.0 0.4; 0.0 0.4 1.0]
    partial = GaussianCopulaDistribution([Uniform(0, 1), Normal(), SkewT(0.0, 1.0, 1.0, 5.0)], block)
    @test logpdf(partial, [0.0, 0.3, -0.2]) ≈ logpdf(partial, [0.5, 0.3, -0.2]) rtol = 1e-14
    @test isfinite(logpdf(partial, [0.5, 0.3, -0.2]))
    # An outcome that is not a number has a log density that is not a number, as for MvNormal;
    # it was -Inf.
    @test isnan(logpdf(NORMALS, [NaN, 0.0]))
    @test isnan(logpdf(NORMALS, [0.0, NaN]))
    @test isnan(logpdf(bounded, [-1.0, NaN]))
    @test isnan(logpdf(MvNormal(zeros(2), COVARIANCE), [NaN, 0.0]))

    # Draws: each variable has its marginal (its distribution function at the draws is uniform)
    # and the normal scores have the correlation of the copula.
    rng = StableRNG(11)
    @test length(rand(rng, SKEWED)) == 2
    n = 4000
    Y = rand(rng, SKEWED, n)
    @test size(Y) == (2, n)
    for k in 1:2
        u = cdf.(SKEWED.marginals[k], Y[k, :])
        @test mean(u) ≈ 0.5 atol = 0.015
        @test var(u) ≈ 1 / 12 atol = 0.006
    end
    scores = [_normal_score(SKEWED.marginals[k], Y[k, i]) for k in 1:2, i in 1:n]
    @test cor(scores[1, :], scores[2, :]) ≈ 0.6 atol = 0.03
    # The same generator gives the same draws.
    @test rand(StableRNG(5), SKEWED, 3) == rand(StableRNG(5), SKEWED, 3)

    # Moved: every marginal to its new median, the dependence unchanged.
    moved = location_shift(SKEWED, [0.5, -1.0])
    @test [median(m) for m in moved.marginals] ≈ [0.5, -1.0] atol = 1e-10
    @test moved.correlation == SKEWED.correlation
    @test [scale(m) for m in moved.marginals] == [1.0, 0.5]
    δ = [0.5, -1.0] .- median.(SKEWED.marginals)
    @test logpdf(moved, [0.2, 0.3]) ≈ logpdf(SKEWED, [0.2, 0.3] .- δ) rtol = 1e-10
    @test_throws DimensionMismatch location_shift(SKEWED, [0.5])
    @test_throws ArgumentError location_shift(SKEWED, 0.5)

    # Arguments.
    @test_throws ArgumentError GaussianCopulaDistribution([Normal(), Normal()], 1.0)
    @test_throws ArgumentError GaussianCopulaDistribution([Normal(), Normal(), Normal()], 0.5)
    @test_throws DimensionMismatch GaussianCopulaDistribution([Normal(), Normal()], R)
    @test_throws ArgumentError GaussianCopulaDistribution([Normal(), Normal()], [1.0 0.5; 0.4 1.0])
    @test_throws ArgumentError GaussianCopulaDistribution([Normal(), Normal()], [2.0 0.5; 0.5 1.0])
    @test_throws ArgumentError GaussianCopulaDistribution([Normal(), Normal()], [1.0 1.0; 1.0 1.0])
    @test_throws ArgumentError GaussianCopulaDistribution([Normal(), Poisson(2.0)], 0.5)
    @test_throws ArgumentError GaussianCopulaDistribution(Normal[], zeros(0, 0))

    # Correlations of three variables that depend on two: rounding let about half of them through
    # a Cholesky factor, with a density of +14.6 at the origin. None passes the smallest
    # eigenvalue, whatever the rounding; in two variables the margin is |ρ| ≤ 1 - 1e-10.
    rng = StableRNG(18)
    singular = map(1:100) do _
        A = randn(rng, 3, 2)
        S = A * A'
        return S ./ sqrt.(diag(S) * diag(S)')
    end
    refused(ρ) = try
        GaussianCopulaDistribution([Normal(), Normal(), Normal()], ρ)
        false
    catch err
        err isa ArgumentError && occursin("smallest eigenvalue", err.msg)
    end
    @test all(refused, singular)
    @test_throws "linearly dependent" GaussianCopulaDistribution([Normal(), Normal()], 1 - 1e-11)
    @test GaussianCopulaDistribution([Normal(), Normal()], 1 - 1e-9).correlation[1, 2] == 1 - 1e-9
    @test GaussianCopulaDistribution([Normal(), Normal()], -0.9999).logdet ≈ log(1 - 0.9999^2)
end

@testitem "Joint: quadrature in two variables against closed forms" tags = [:copula, :joint, :evaluation] setup = [JointSetup] begin
    using ScenarioSynthesis: _normal_score

    # Two normal distributions with the same covariance, a distance Δ apart (in standard
    # deviations): the effective sample size is exp(−Δ²), and the misclassification rate is that
    # of two normal distributions of one variable the same distance apart.
    δ = [0.8, -0.5]
    Δ = mahalanobis(δ, COVARIANCE)
    moved = location_shift(NORMALS, δ)
    design = discretize(NORMALS, [moved])
    @test design.converged
    @test eltype(design.nodes) == Vector{Float64} && length(first(design.nodes)) == 2
    @test design.refmass ≈ 1 atol = 1e-8
    @test captured_mass(design) ≈ [1.0] atol = 1e-8
    @test ess(design, 1) ≈ exp(-Δ^2) rtol = 1e-7
    @test emr(design, 1) ≈ emr(Normal(), Normal(Δ, 1)) rtol = 1e-8
    # Far apart: the integral behind the effective sample size lies out in the tails, beyond
    # where either density has any mass to speak of, and is found there.
    far = [-2.5, 1.0]
    @test ess(NORMALS, location_shift(NORMALS, far)) ≈ exp(-mahalanobis(far, COVARIANCE)^2) rtol = 1e-8
    # A component with heavier tails than the reference in one variable has no effective sample
    # size, as for that variable alone; the other way round it has one.
    thin = GaussianCopulaDistribution([Normal(), Normal()], 0.3)
    heavy = GaussianCopulaDistribution([Normal(), TDist(3)], 0.3)
    @test ess(Normal(), TDist(3)) == 0
    @test ess(thin, heavy) == 0
    @test 0.3 < emr(thin, heavy) < 0.5
    @test 0.3 < ess(heavy, thin) < 1
    # A component a little wider than the reference: ∫ p_j² / p lies beyond the reference's mass,
    # and the outermost piece used for the axis held 2.9e-5 of it, a share of an integral that had
    # converged (1.2e-17 on the next piece out). The design was flagged although it was exact.
    narrow = GaussianCopulaDistribution([Normal(), Normal(0.025, 0.004)], 0.0)
    wide = GaussianCopulaDistribution([Normal(), Normal(0.027, 0.0055)], 0.0)
    exact = @test_logs discretize(narrow, [wide])
    @test exact.converged
    v = 2 * 0.004^2 - 0.0055^2
    @test exact.C[1, 1] ≈ 0.004^2 / (0.0055 * sqrt(v)) * exp(0.002^2 / v) rtol = 1e-9
    # The two-density forms take joint distributions too.
    @test ess(NORMALS, moved) == ess(design, 1)
    @test emr(NORMALS, moved) == emr(design, 1)
    @test emr(NORMALS, NORMALS) ≈ 0.5 atol = 1e-9

    # On a design of the distribution against itself: the mass is one, each variable has the mean
    # of its marginal, and the normal scores have the correlation of the copula.
    own = discretize(SKEWED, [SKEWED])
    @test sum(own.β) ≈ 1 atol = 1e-8
    @test ess(own, 1) ≈ 1 atol = 1e-8
    @test sum(own.β .* first.(own.nodes)) ≈ mean(SKEWED.marginals[1]) atol = 1e-7
    @test sum(own.β .* last.(own.nodes)) ≈ mean(SKEWED.marginals[2]) atol = 1e-7
    z1 = [_normal_score(SKEWED.marginals[1], x[1]) for x in own.nodes]
    z2 = [_normal_score(SKEWED.marginals[2], x[2]) for x in own.nodes]
    @test sum(own.β .* z1 .* z2) ≈ 0.6 atol = 1e-7

    # A reference that is a mixture of the components is matched exactly by its own weights.
    other = location_shift(SKEWED, [1.5, 0.2])
    mixed = discretize(MixtureModel([SKEWED, other], [0.3, 0.7]), [SKEWED, other])
    @test emr(mixed, [0.3, 0.7]) ≈ 0.5 atol = 1e-8
    @test ess(mixed, [0.3, 0.7]) ≈ 1 atol = 1e-7
    @test synthesis_weights(mixed; epsilon = 0, modal_baseline = false).weights ≈ [0.3, 0.7] atol = 1e-5

    # A lower order gives the same answer: the pieces of the grid are short.
    coarse = discretize(NORMALS, [moved], Quadrature(order = 5))
    @test length(coarse.β) < length(design.β)
    @test emr(coarse, 1) ≈ emr(design, 1) atol = 1e-8

    # A grid too large for memory is refused, with the ways out: 41 densities on axes of about
    # 5000 nodes each.
    many = [location_shift(NORMALS, [0.1k, -0.05k]) for k in 1:40]
    @test_throws "the grid would have" discretize(NORMALS, many)

    # A coarse `rtol` converges as the quadrature of one variable does: the grid held the
    # masses to 1 within 1e-6 whatever `rtol` was, and flagged this design at 1e-4 (its masses
    # are 3.8e-6 off). It holds them to ten times `rtol` when that is larger.
    heavy = GaussianCopulaDistribution([TDist(3.0), Normal()], 0.3)
    shifted = location_shift(heavy, [0.4, 0.2])
    coarse = @test_logs discretize(heavy, [shifted], Quadrature(rtol = 1e-4))
    @test coarse.converged
    @test emr(coarse, 1) ≈ emr(discretize(heavy, [shifted]), 1) atol = 1e-4

    # What quadrature does not cover says so, and names the method that does.
    three = GaussianCopulaDistribution([Normal(), Normal(), Normal()], Matrix(1.0I, 3, 3))
    err = try discretize(three, [three]) catch e; e end
    @test err isa ArgumentError && occursin("MonteCarlo", err.msg)
    err = try discretize(MvNormal(zeros(2), COVARIANCE), [NORMALS]) catch e; e end
    @test err isa ArgumentError && occursin("MonteCarlo", err.msg)
    @test_throws ArgumentError discretize(NORMALS, [three])
    @test_throws ArgumentError discretize(NORMALS, [Normal()])
    @test_throws ArgumentError discretize(NORMALS, GaussianCopulaDistribution[])
end

@testitem "Joint: strong correlation" tags = [:copula, :joint, :evaluation] setup = [JointSetup] begin
    using Logging

    # At correlation 0.99 two normal distributions a shift apart differ along a band about
    # 1/|Σ⁻¹δ| wide, 0.040 for the first shift here, and the cells of the grid, cut for each
    # variable alone, are many times wider. The grid had the misclassification rate 0.45 percent
    # too high for the first shift and 0.15 percent for the second, 2e-6 too low at 0.95, all
    # with `converged = true` (with unit standard deviations: 1.7, 4 and 1.1 percent too high).
    # Each cell is now compared with its four quarters and cut until they agree.
    for (ρ, δ) in ((0.99, [0.3, -0.3]), (0.99, [0.5, -0.5]), (0.99, [0.3, 0.0]), (0.95, [1.0, -1.0]),
                   (-0.99, [0.3, 0.3]))
        reference = GaussianCopulaDistribution([Normal(0, 1), Normal(0, 2)], ρ)
        Δ = mahalanobis(δ, [1.0 2ρ; 2ρ 4.0])
        design = discretize(reference, [location_shift(reference, δ)])
        @test design.converged
        @test emr(design, 1) ≈ emr(Normal(), Normal(Δ, 1)) rtol = 1e-8
        @test ess(design, 1) ≈ exp(-Δ^2) rtol = 1e-8
    end
    # Two shifts in opposite directions, mixed: along the line through them it is a problem of
    # one variable.
    reference = GaussianCopulaDistribution([Normal(0, 1), Normal(0, 2)], 0.99)
    δ = [0.3, -0.3]
    Δ = mahalanobis(δ, [1.0 1.98; 1.98 4.0])
    design = discretize(reference, [location_shift(reference, δ), location_shift(reference, -δ)])
    @test design.converged
    for w in (0.5, 0.2)
        @test emr(design, [w, 1 - w]) ≈ emr(Normal(), MixtureModel([Normal(Δ, 1), Normal(-Δ, 1)], [w, 1 - w])) rtol = 1e-8
    end
    # A component at correlation 0.99 against independent variables: ∫ p_j² / p runs out along
    # the diagonal, far beyond where the axes are cut for each variable alone. The grid does not
    # follow it there, and says so (the effective sample size is 2.5 times the exact 0.0113).
    independent = GaussianCopulaDistribution([Normal(), Normal()], 0.0)
    ridge = GaussianCopulaDistribution([Normal(0.3, 1), Normal(-0.2, 1)], 0.99)
    design = with_logger(NullLogger()) do
        discretize(independent, [ridge])
    end
    @test !design.converged
end

@testitem "Joint: integrals that diverge for the two variables together" tags = [:copula, :joint, :evaluation] setup = [JointSetup] begin
    student(ν) = SkewT(0.0, 1.0, 0.0, ν)
    pair(a, b, ρ) = GaussianCopulaDistribution([a, b], ρ)

    # ∫ p_j² / p can be infinite though it is finite for each variable, and the grid, which reaches
    # as far as the marginals need, saw it fall: this design had an ESS of 0.958 and `converged`.
    silent = @test_logs discretize(pair(student(90.0), student(5.0), 0.5), [pair(student(50.0), student(50.0), 0.5)])
    @test silent.converged
    @test ess(silent, 1) == 0
    @test ess(student(90.0), student(50.0)) > 0 && ess(student(5.0), student(50.0)) > 0

    # With the same marginals in the reference and the component only the copulas count, whatever
    # the marginals are: in the normal scores these are two normal distributions, with a closed
    # form that is finite when 2R_j⁻¹ − R_p⁻¹ is positive definite. Tails of every kind, and the
    # finite end of a gamma and of a log-normal.
    R(ρ) = [1.0 ρ; ρ 1.0]
    function copulas(ρj, ρp)
        M = 2 * inv(R(ρj)) - inv(R(ρp))
        return isposdef(Symmetric(M)) ? det(R(ρj)) * sqrt(det(M) / det(R(ρp))) : 0.0
    end
    for m in (Normal(1, 2), SkewT(0.0, 1.0, 1.5, 12.0), Laplace(), Gamma(3.0, 1.0), LogNormal(0, 0.5),
              MixtureModel([Normal(0, 1), student(6.0)], [0.7, 0.3]), tilt(student(50.0), 0.5 => 0.4))
        for (ρj, ρp) in ((0.0, 0.3), (-0.5, 0.0), (0.0, 0.51), (-0.25, 0.4))
            design = @test_logs discretize(pair(m, m, ρp), [pair(m, m, ρj)])
            @test design.converged
            @test ess(design, 1) ≈ copulas(ρj, ρp) rtol = 1e-7
        end
    end
    @test copulas(0.0, 0.3) > 0 && copulas(-0.5, 0.0) > 0 && copulas(0.0, 0.51) == 0 == copulas(-0.25, 0.4)

    # With power tails of index ν and a common correlation the integral is infinite beyond a
    # correlation that the indices give, of either sign (methodology §12.6).
    critical(νj, νp) = sqrt(prod(2 .* νj .- νp)) / abs(2 * sqrt(prod(νj)) - sqrt(prod(νp)))
    for (νj, νp) in (((50.0, 50.0), (90.0, 5.0)), ((30.0, 30.0), (3.0, 50.0)), ((20.0, 20.0), (4.0, 30.0)))
        for ρ in critical(νj, νp) .* (0.97, 1.03, -0.97, -1.03)
            design = discretize(pair(student.(νp)..., ρ), [pair(student.(νj)..., ρ)])
            @test design.converged
            @test (ess(design, 1) == 0) == (abs(ρ) > critical(νj, νp))
        end
    end
    # A tail that is not a power next to one that is: normal components, one marginal of the
    # reference a Student-t or a Laplace. The square of its score is of a lower order, and the
    # threshold is ρ² = 1/2.
    for heavy in (student(3.0), TDist(3.0), Laplace()), (ρ, finite) in ((0.70, true), (0.72, false))
        design = discretize(pair(heavy, Normal(), ρ), [pair(Normal(), Normal(), ρ)])
        @test design.converged
        @test (ess(design, 1) > 0) == finite
    end

    # Mixtures: a part of the component is enough, however small, and a part of the reference
    # that covers it, however small, makes it finite again.
    apart, together = pair(student(50.0), student(50.0), 0.0), pair(student(50.0), student(50.0), 0.6)
    @test ess(discretize(together, [MixtureModel([together, apart], [1 - 1e-6, 1e-6])]), 1) == 0
    @test ess(discretize(MixtureModel([together, apart], [1 - 1e-6, 1e-6]), [apart]), 1) > 0

    # What does not enter the ESS is as before, and a synthesis reads the infinite integral as a
    # component that no draw of the reference can stand for.
    reference = pair(student(90.0), student(5.0), 0.5)
    result = synthesize(reference, pair(student(50.0), student(50.0), 0.5), [location_shift(reference, [0.5, 0.5])]; backstop = false)
    @test result.design.converged
    @test result.mode.ess == 0
    @test 0.45 < emr(silent, 1) < 0.5
end

@testitem "Joint: misclassification rates far below the masses" tags = [:copula, :joint, :evaluation] setup = [JointSetup] begin
    using QuadGK

    # The rate of two normal distributions of one variable Δ apart, by direct integration around
    # the point where they cross: the integrand is φ(x) / (1 + exp(Δ²/2 − Δx)).
    function normal_emr(Δ)
        c = Δ / 2
        f(x) = (t = Δ^2 / 2 - Δ * x; exp(logpdf(Normal(), x) - (t > 0 ? t + log1p(exp(-t)) : log1p(exp(t)))))
        return quadgk(f, c - 60, c - 5, c - 1, c, c + 1, c + 5, c + 60; rtol = 1e-13)[1]
    end
    # At a strong correlation the rate of two shifted densities lives along the band where they
    # cross, where the cells are cut, and a node of a cell cut d times holds 4⁻ᵈ of its mass. A rule
    # on the mass at each node dropped them: rates of 1e-12, 5e-14 and 4e-17 came out 0.6 percent,
    # 33 percent and 99.9 percent low, with `converged = true`, and a smaller `rtol` made it worse.
    # The nodes are now kept with their cell, on the rates it holds as well as the masses.
    for (ρ, δ) in ((0.99, [2.0, 0.0]), (0.995, [1.0, -1.0]), (0.999, [0.5, -0.5])), rtol in (1e-10, 1e-13)
        reference = GaussianCopulaDistribution([Normal(0, 1), Normal(0, 2)], ρ)
        design = discretize(reference, [location_shift(reference, δ)], Quadrature(; rtol))
        @test design.converged
        @test emr(design, 1) ≈ normal_emr(mahalanobis(δ, [1.0 2ρ; 2ρ 4.0])) rtol = 1e-8
    end
end

@testitem "Joint: a breakpoint for one axis" tags = [:copula, :joint, :evaluation] setup = [JointSetup] begin
    # Growth in percent and an interest rate in decimals, independent, so that each quantity is
    # the product of those of the two variables. A breakpoint meant for growth applied to the
    # rate's axis as well, 5000 of its standard deviations out: the axis lost both tails of
    # ∫ p_j² / p, the effective sample size came out up to 2 percent too large, and the design
    # was flagged. An axis now takes only the breakpoints in its range.
    growth, rate = (Normal(2, 1.5), Normal(1.5, 2.0)), (Normal(0.02, 0.01), Normal(0.025, 0.013))
    reference = GaussianCopulaDistribution([growth[1], rate[1]], 0.0)
    component = GaussianCopulaDistribution([growth[2], rate[2]], 0.0)
    for points in (Float64[], [50.0], [-1e4, 1e4])
        design = discretize(reference, [component], Quadrature(; breakpoints = points))
        @test design.converged
        @test ess(design, 1) ≈ ess(growth...) * ess(rate...) rtol = 1e-8
    end
    # Where a breakpoint is in the range of an axis, the axis takes it.
    @test length(discretize(reference, [component], Quadrature(; breakpoints = [2.5])).β) >
          length(discretize(reference, [component]).β)
end

@testitem "Joint: marginals whose tail probabilities underflow" tags = [:copula, :joint, :evaluation] setup = [JointSetup] begin
    using ScenarioSynthesis: _logccdf, _logcdf, _normal_score

    # Distributions takes the upper tail of a mixture as log(1 - cdf): −Inf from about 8σ. Here
    # the normal scores come from accurate log tails, through affine transformations too.
    mix = MixtureModel([Normal(0, 1), Normal(3, 1)], [0.7, 0.3])
    @test logccdf(mix, 40.0) == -Inf
    @test _logccdf(mix, 40.0) ≈ log(0.3) + logccdf(Normal(3, 1), 40.0) rtol = 1e-12
    @test _logcdf(mix, -40.0) ≈ log(0.7) + logcdf(Normal(), -40.0) rtol = 1e-12
    @test _logccdf(mix + 1.5, 41.5) ≈ _logccdf(mix, 40.0) rtol = 1e-12
    @test _logcdf(-1.0 * mix, -40.0) ≈ _logccdf(mix, 40.0) rtol = 1e-12
    @test _logcdf(mix, 0.3) ≈ log(cdf(mix, 0.3)) rtol = 1e-12
    @test all(isfinite, [_normal_score(m, y) for m in (mix, tilt(Normal(), 0.5 => 0.1)), y in (-40.0, 40.0)])
    # Nor does it look through a truncated distribution, and StatsFuns loses the tails of a
    # Student-t: a marginal TDist(1) was refused, with a normal score that was not finite.
    half = truncated(mix; lower = 0.0)
    @test _logccdf(half, 40.0) ≈ _logccdf(mix, 40.0) - half.logtp rtol = 1e-12
    @test _logccdf(truncated(Normal(), 0.0, 9.0), 8.5) ≈ log((ccdf(Normal(), 8.5) - ccdf(Normal(), 9.0)) / (0.5 - ccdf(Normal(), 9.0))) rtol = 1e-12
    @test (_logcdf(half, 0.0), _logccdf(half, 0.0), _logccdf(truncated(Normal(); upper = 1.0), 1.0)) == (-Inf, 0.0, -Inf)
    @test _logccdf(TDist(1.0), 1e9) ≈ log(atan(1e-9) / π) rtol = 1e-14
    cauchy = [GaussianCopulaDistribution([m, Normal()], 0.3) for m in (TDist(1.0), SkewT(0.0, 1.0, 0.0, 1.0))]
    narrow = GaussianCopulaDistribution([Normal(), Normal()], 0.3)
    @test emr(cauchy[1], narrow) ≈ emr(cauchy[2], narrow) rtol = 1e-12

    # At correlation 0 the effective sample size of two variables is the product of those of
    # each, and the second is 1 here. With a mixture, a tilt on percentiles or a tilt on a score
    # as the first marginal of the reference, the grid gave 0 for every component. For the
    # mixture this happened as soon as the axis passed 8σ. For the tilts it happened past 38σ,
    # where components 1.38 times as wide as the reference take the axis. A component far wider
    # still takes it to 1e5, which a tilt on a score could not reach.
    second = Normal()
    for (first, parts) in ((mix, [Normal(0.5, 1.2), Normal(2, 1)]), (tilt(Normal(), 0.5 => 0.1), [Normal(0.1, 1.38)]),
                           (tilt(Normal(), identity => 0.5), [Normal(0.6, 1.38), Normal(0, 3e4)]))
        design = discretize(GaussianCopulaDistribution([first, second], 0.0),
                            [GaussianCopulaDistribution([p, second], 0.0) for p in parts])
        @test design.converged
        @test within(ess(design), [ess(first, p) for p in parts], 1e-8)
        @test within(emr(design), [emr(first, p) for p in parts], 1e-8)
    end
    # At correlation 0.5, against draws.
    joint = GaussianCopulaDistribution([mix, second], 0.5)
    parts = [GaussianCopulaDistribution([p, second], 0.5) for p in (Normal(0.5, 1.2), Normal(2, 1))]
    design = discretize(joint, parts)
    @test design.converged
    @test within(ess(design), ess(discretize(joint, parts, MonteCarlo(2 * 10^5; rng = StableRNG(1)))), 0.01)
    # A component with a tilted marginal, against a reference narrower than it.
    wide = tilt(Normal(), [0.15, 0.5, 0.85] => [-2.0, 0.0, 2.0])
    design = discretize(GaussianCopulaDistribution([Normal(0, 0.7075), second], 0.0),
                        [GaussianCopulaDistribution([wide, second], 0.0)])
    @test ess(design)[1] ≈ ess(Normal(0, 0.7075), wide) rtol = 1e-8
    # A tilt on a score as a component, next to a heavy-tailed reference that takes the axis out
    # to 1e5: where its density underflows its normal score must still be finite.
    event = tilt(Normal(1.5, 1.0), (y -> y > 1.0) => 0.3)
    heavy = SkewT(0.0, 1.0, 0.0, 2.2)
    design = discretize(GaussianCopulaDistribution([heavy, second], 0.0), [GaussianCopulaDistribution([event, second], 0.0)])
    @test design.converged
    @test ess(design)[1] ≈ ess(heavy, event) rtol = 1e-8

    # A marginal whose log tail probabilities are the logarithms of rounded probabilities: the
    # grid refuses it, where it took the density as zero and gave an ESS of 0 without a word.
    struct RoundedNormal <: ContinuousUnivariateDistribution end
    Distributions.pdf(::RoundedNormal, y::Real) = pdf(Normal(), y)
    Distributions.logpdf(::RoundedNormal, y::Real) = logpdf(Normal(), y)
    Distributions.cdf(::RoundedNormal, y::Real) = cdf(Normal(), y)
    Distributions.ccdf(::RoundedNormal, y::Real) = 1 - cdf(Normal(), y)          # as for a mixture
    Distributions.quantile(::RoundedNormal, u::Real) = quantile(Normal(), u)
    Distributions.cquantile(::RoundedNormal, u::Real) = cquantile(Normal(), u)
    Base.minimum(::RoundedNormal) = -Inf
    Base.maximum(::RoundedNormal) = Inf
    @test logccdf(RoundedNormal(), 10.0) == -Inf
    rounded = GaussianCopulaDistribution([RoundedNormal(), second], 0.0)
    err = try discretize(rounded, [GaussianCopulaDistribution([Normal(1, 1), second], 0.0)]) catch e; e end
    @test err isa ArgumentError && occursin("normal score of marginal 1", err.msg)
    # Within 1e-8 interquartile ranges of a finite end a tail of -Inf is taken from the density
    # ("Joint: a node on the end of a marginal's support"); further from it the marginal is
    # still refused. Truncated at 10, the rounded normal has an upper tail of -Inf from 8.3 on,
    # where ∫ p_j² / p of this component is largest.
    cut = GaussianCopulaDistribution([truncated(RoundedNormal(); upper = 10.0), second], 0.0)
    err = try discretize(cut, [GaussianCopulaDistribution([Normal(3, 1.2), second], 0.0)]) catch e; e end
    @test err isa ArgumentError && occursin("upper tail probability there is -Inf", err.msg)
    # A log tail that is finite but below -9.7e89, too small for the normal quantile function:
    # a normal 1.4e45 standard deviations out, where a Pareto with index 0.05 puts nodes. The
    # message says so, and no longer that the probability rounds to 0.
    err = try discretize(GaussianCopulaDistribution([Normal(), second], 0.0),
                         [GaussianCopulaDistribution([Pareto(0.05), second], 0.0)]) catch e; e end
    @test err isa ArgumentError && occursin("too small for the normal quantile function", err.msg)
end

@testitem "Joint: a node on the end of a marginal's support" tags = [:copula, :joint, :evaluation] setup = [JointSetup] begin
    using Logging
    quiet(f) = with_logger(f, NullLogger())

    # Beta(2, 0.6) is unbounded at 1, and the pieces of its axis go down to a unit in the last
    # place there, with nodes that round onto 1. The uniform reference has a density of 1 at 1
    # and a normal score of +Inf: at the end of its support that node has density 0. Before, the
    # grid refused it, as if its tail probabilities had underflowed.
    b = 0.6
    reference, component = Uniform(0, 1), Beta(2, b)
    second = Normal()
    # At correlation 0 the second variable drops out. In one variable as in two, the last unit
    # below 1 holds 9e-4 of ∫ p_j² / p, and the design says it has not converged.
    one = quiet(() -> discretize(reference, [component]))
    two = quiet(() -> discretize(GaussianCopulaDistribution([reference, second], 0.0),
                                 [GaussianCopulaDistribution([component, second], 0.0)]))
    @test !two.converged
    @test emr(two, 1) ≈ emr(one, 1) atol = 1e-10
    c = 2b - 1
    @test ess(two, 1) ≈ c * (c + 1) * (c + 2) / (2 * (b * (1 + b))^2) rtol = 2e-3
    @test captured_mass(two)[1] ≈ 1 atol = 1e-9
    # At correlation 0.5, against draws.
    joint = GaussianCopulaDistribution([reference, second], 0.5)
    parts = [GaussianCopulaDistribution([component, second], 0.5)]
    design = quiet(() -> discretize(joint, parts))
    @test captured_mass(design)[1] ≈ 1 atol = 1e-9
    @test emr(design, 1) ≈ emr(discretize(joint, parts, MonteCarlo(2 * 10^5; rng = StableRNG(1))), 1) atol = 3e-3

    # Moved onto 0, or truncated there, a marginal has a log tail of -Inf just inside its end too:
    # on the numbers that round onto the end of the distribution moved (5.6e-17 below 0 for
    # Beta(1, 1) - 1), or at which the two c.d.f.s whose difference is the tail are the same
    # number. Beta(2, 0.6) - 1, unbounded at 0, puts nodes there, and the grid refused them. The
    # tail there is now the density times the distance to the end: at correlation 0 the grid
    # gives what one variable gives. Density 0 would have given the uniform component, whose tail
    # does not round, an effective sample size of 0.
    beside = [Uniform(-1, 0), Beta(2, 0.6) - 1.0]
    for r in (Beta(1, 1) - 1.0, truncated(Normal(); upper = 0.0))
        flat = quiet(() -> discretize(r, beside))
        grid = quiet(() -> discretize(GaussianCopulaDistribution([r, second], 0.0),
                                      [GaussianCopulaDistribution([p, second], 0.0) for p in beside]))
        @test within(emr(grid), emr(flat), 1e-10)
        @test ess(grid, 1) ≈ ess(flat, 1) rtol = 1e-8
    end
end

@testitem "Joint: on draws, in any number of variables" tags = [:copula, :joint, :montecarlo] setup = [JointSetup] begin
    # Two variables: the sample agrees with the grid.
    δ = [0.5, -0.4]
    moved = location_shift(NORMALS, δ)
    exact = discretize(NORMALS, [moved])
    sample = discretize(NORMALS, [moved], MonteCarlo(40_000; rng = StableRNG(1)))
    @test length(sample.β) == 40_000 && length(first(sample.nodes)) == 2
    @test emr(sample, 1) ≈ emr(exact, 1) atol = 0.004
    @test ess(sample, 1) ≈ ess(exact, 1) atol = 0.02
    @test captured_mass(sample) ≈ [1.0] atol = 0.02

    # Three variables, where there is no grid: against the closed form for normal distributions.
    R = [1.0 0.3 -0.2; 0.3 1.0 0.4; -0.2 0.4 1.0]
    three = GaussianCopulaDistribution([Normal(), Normal(), Normal()], R)
    shift = [0.3, -0.2, 0.25]
    Δ = mahalanobis(shift, R)
    design = discretize(three, [location_shift(three, shift)], MonteCarlo(40_000; rng = StableRNG(2)))
    @test length(first(design.nodes)) == 3
    @test emr(design, 1) ≈ emr(Normal(), Normal(Δ, 1)) atol = 0.004
    @test ess(design, 1) ≈ exp(-Δ^2) atol = 0.02

    # Any joint distribution that can be drawn from and has a density, not only copulas.
    mvn = MvNormal(zeros(2), COVARIANCE)
    away = MvNormal(δ, COVARIANCE)
    generic = discretize(mvn, [away], MonteCarlo(40_000; rng = StableRNG(3)))
    @test emr(generic, 1) ≈ emr(exact, 1) atol = 0.004
    @test emr(mvn, away; method = MonteCarlo(40_000; rng = StableRNG(3))) == emr(generic, 1)

    @test_throws ArgumentError discretize(NORMALS, [three], MonteCarlo(100; rng = StableRNG(1)))
    @test_throws ArgumentError discretize(NORMALS, [Normal()], MonteCarlo(100; rng = StableRNG(1)))

    # `redundant` of three variables, on draws: a scenario that is the baseline is found (an EMR
    # of 0.5 to rounding on any sample), a moved one is not. It always used the grid, which is
    # for two variables, and took no `method`.
    moved3 = location_shift(three, shift)
    pairs = redundant(three, [three, moved3]; method = MonteCarlo(4000; rng = StableRNG(4)))
    @test length(pairs) == 1
    @test (pairs[1].first, pairs[1].second) == ("Baseline", "Scenario 1")
    @test pairs[1].emr ≈ 0.5 atol = 1e-12
    @test_throws "MonteCarlo" redundant(three, [moved3])                    # quadrature by default

    # One variable in a copula: quadrature is for its marginal, and the error says so. It said
    # "quadrature is for one or two variables; for 1 use `MonteCarlo`".
    single = GaussianCopulaDistribution([Normal()], ones(1, 1))
    @test_throws "marginal" emr(single, GaussianCopulaDistribution([Normal(0.1, 1)], ones(1, 1)))
end

@testitem "Joint: the synthesis of two variables" tags = [:copula, :joint, :synthesis] setup = [JointSetup] begin
    # A reference wider than the baseline and off to one side, and three scenarios around it.
    reference = GaussianCopulaDistribution([SkewT(1.8, 1.4, -0.6, 6.0), Normal(2.1, 0.9)], 0.3)
    baseline = GaussianCopulaDistribution([Normal(2.0, 1.0), Normal(2.0, 0.7)], 0.3)
    scenarios = [Scenario("Recession"; median = [-0.5, 1.6], method = :shift),
                 Scenario("Boom"; median = [3.2, 2.4], method = :shift),
                 Scenario("Stagflation"; median = [1.0, 3.0], method = :shift)]

    result = synthesize(reference, baseline, scenarios; backstop = false, variables = ["growth", "inflation"])
    @test result.names == ["Baseline", "Recession", "Boom", "Stagflation"]
    @test result.variables == ["growth", "inflation"]
    @test all(d -> d isa GaussianCopulaDistribution, result.densities)
    @test sum(result.mode.weights) ≈ 1
    @test all(result.mode.weights[1] .>= result.mode.weights .- 1e-12)
    # The synthesis is closer to the reference than any one component.
    @test result.mode.emr > maximum(emr(result.design))
    @test residual_divergence(result) == 0.5 - result.mode.emr
    # Distance from the baseline: both are normal here, so ESS = exp(−Δ²).
    Σ = [1.0 0.3 * 0.7; 0.3 * 0.7 0.49]
    @test result.tilting_ess[2] ≈ exp(-mahalanobis([-2.5, -0.4], Σ)^2) rtol = 1e-6
    @test result.tilting_ess[1] == 1.0

    # The table has the percentiles of each variable.
    table = summary_table(result)
    @test keys(table)[1:7] == (:name, :P15_growth, :P50_growth, :P85_growth, :P15_inflation, :P50_inflation, :P85_inflation)
    @test table.P50_growth[1:4] ≈ [2.0, -0.5, 3.2, 1.0] atol = 1e-10
    @test table.P50_inflation[1:4] ≈ [2.0, 1.6, 2.4, 3.0] atol = 1e-10
    @test table.P85_inflation[1] ≈ quantile(Normal(2.0, 0.7), 0.85) atol = 1e-10
    # The rows of the synthesis: percentiles of the marginal of the mixture.
    growth = MixtureModel([d.marginals[1] for d in result.densities], result.mode.weights)
    @test table.P50_growth[end] ≈ quantile(growth, 0.5) atol = 1e-8
    @test table.name[end] == "Synthesis (posterior mode)"
    # Without names the variables are numbered.
    @test keys(summary_table(synthesize(reference, baseline, scenarios; backstop = false)))[2] == :P15_1
    # Names as symbols are names; they gave a MethodError from `convert`. Two of one name are
    # refused before anything is computed: the table and the display threw afterwards.
    named = synthesize(reference, baseline, scenarios; backstop = false, variables = (:growth, :inflation))
    @test named.variables == ["growth", "inflation"]
    @test named.mode.weights == result.mode.weights
    @test_throws "P15_x" synthesize(reference, baseline, scenarios; backstop = false, variables = ["x", "x"])
    # Also without percentiles, where there are no columns to tell them apart: it was accepted.
    @test_throws "must be distinct" synthesize(reference, baseline, scenarios; backstop = false, probs = Float64[],
                                               variables = ["x", "x"])
    @test synthesize(Normal(), Normal(0.1, 1), [Scenario("a"; median = 0.5)]; variables = "growth", backstop = false).variables == ["growth"]
    printed = sprint(show, MIME"text/plain"(), result)
    @test occursin("P50_inflation", printed) && occursin("Stagflation", printed)

    # The synthesis as a distribution of both variables.
    f = mixture(result)
    @test length(f) == 2
    x = [1.5, 2.2]
    @test pdf(f, x) ≈ sum(result.mode.weights .* [pdf(d, x) for d in result.densities]) rtol = 1e-10

    # On draws: the same weights, to sampling error.
    sampled = synthesize(reference, baseline, scenarios; backstop = false,
                         method = MonteCarlo(20_000; rng = StableRNG(7)))
    @test within(sampled.mode.weights, result.mode.weights, 0.02)
    @test sampled.mode.emr ≈ result.mode.emr atol = 0.003
    @test sampled.tilting_ess ≈ result.tilting_ess                       # still by quadrature

    # The backstop: built variable by variable from the percentiles of the scenarios, with the
    # dependence of the baseline.
    with_backstop = synthesize(reference, baseline, scenarios)
    @test with_backstop.names[end] == "Backstop" && with_backstop.has_backstop
    b = with_backstop.densities[end]
    @test b isa GaussianCopulaDistribution && b.correlation == baseline.correlation
    z = quantile(Normal(), 0.85)
    @test quantile.(b.marginals[1], [0.15, 0.5, 0.85]) ≈ [-0.5 - z, 1.0, 3.2 + z] atol = 1e-8
    @test quantile.(b.marginals[2], [0.15, 0.5, 0.85]) ≈ [1.6 - 0.7z, 2.4, 3.0 + 0.7z] atol = 1e-8
    @test backstop(baseline, scenarios).marginals[1] == b.marginals[1]
    @test with_backstop.mode.emr >= result.mode.emr - 1e-9

    # Scenarios given as joint distributions; a backstop given as one.
    given = synthesize(reference, baseline, [location_shift(baseline, [-0.5, 1.6])];
                       backstop = location_shift(reference, [2.0, 2.0]))
    @test given.names == ["Baseline", "Scenario 1", "Backstop"]
    @test given.densities[2] == result.densities[2] || logpdf(given.densities[2], x) ≈ logpdf(result.densities[2], x)

    # Scenarios that cannot be told apart, in two variables.
    twins = [scenarios; Scenario("Boom again"; median = [3.2, 2.4], method = :shift)]
    pairs = redundant(baseline, twins)
    @test [(p.first, p.second) for p in pairs] == [("Boom", "Boom again")]

    # What cannot be built says why.
    @test_throws ArgumentError synthesize(reference, baseline, [Scenario("Tilt"; median = 1.0)])
    @test_throws DimensionMismatch synthesize(reference, baseline, [Scenario("One"; median = [1.0], method = :shift)])
    @test_throws ArgumentError synthesize(Normal(), baseline, scenarios)
    @test_throws ArgumentError synthesize(reference, Normal(), scenarios)
    @test_throws ArgumentError synthesize(reference, baseline, scenarios; backstop = Normal())
    @test_throws DimensionMismatch synthesize(reference, baseline, scenarios; variables = ["growth"])
    @test_throws ArgumentError synthesize(reference, baseline, [Normal()])
    # A baseline that is not built from marginals has no percentiles to build a backstop from.
    mvn = MvNormal([2.0, 2.0], [1.0 0.2; 0.2 0.5])
    @test_throws ArgumentError synthesize(mvn, mvn, [MvNormal([1.0, 2.0], [1.0 0.2; 0.2 0.5])];
                                          method = MonteCarlo(1000; rng = StableRNG(1)))
    plain = synthesize(mvn, mvn, [MvNormal([1.0, 2.0], [1.0 0.2; 0.2 0.5])]; backstop = false,
                       method = MonteCarlo(5000; rng = StableRNG(1)))
    @test plain.mode.weights[1] > 0.9
    @test summary_table(plain).P50_1[1:2] ≈ [2.0, 1.0] atol = 1e-10
    # A scenario of other variables than the baseline, refused with one message wherever it is
    # passed (`plot_scenarios` drew one of two variables against a baseline of one).
    trio = MvNormal(zeros(3), [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0])
    @test_throws "a scenario of 3 variables for a baseline of 2" synthesize(mvn, mvn, [trio]; backstop = false,
                                                                            method = MonteCarlo(1000; rng = StableRNG(1)))
    @test_throws "a scenario of 3 variables for a baseline of 2" redundant(mvn, [trio]; method = MonteCarlo(1000; rng = StableRNG(1)))
    @test_throws "a scenario of 3 variables for a baseline of 2" backstop(baseline, [trio])
    # And as a `Scenario`, which `scenario_density` returned as it was.
    @test_throws "a scenario \"Trio\" of 3 variables for a baseline of 2" synthesize(mvn, mvn, [Scenario("Trio", trio)];
                                                                                  backstop = false,
                                                                                  method = MonteCarlo(1000; rng = StableRNG(1)))
    @test_throws "a scenario \"Trio\" of 3 variables for a baseline of 2" redundant(mvn, [Scenario("Trio", trio)];
                                                                                 method = MonteCarlo(1000; rng = StableRNG(1)))
end
