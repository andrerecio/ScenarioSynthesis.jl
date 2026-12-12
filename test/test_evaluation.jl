#! format: off
# Evaluation design, quadrature evaluator, EMR and ESS: docs/method/methodology.md §3 and §8.3.

@testsnippet EvaluationSetup begin
    using Distributions
    using QuadGK

    # EMR of two densities by direct integration, cut at the points given.
    function emr_direct(p, f, cuts...)
        g(y) = (a = pdf(p, y); b = pdf(f, y); a + b > 0 ? a * b / (a + b) : 0.0)
        return quadgk(g, -Inf, cuts..., Inf; rtol = 1e-12)[1]
    end

    # ESS with p as proposal, 1 / ∫ f² / p, after y = sinh(u): tails that decay like a power of y
    # decay exponentially in u.
    function ess_direct(p, f; U = 300.0)
        g(u) = exp(2logpdf(f, sinh(u)) - logpdf(p, sinh(u)) + abs(u) + log1p(exp(-2abs(u))) - log(2))
        return 1 / quadgk(g, -U, 0, U; rtol = 1e-12)[1]
    end

    # ESS of N(0, σ²) under N(0, 1): finite only for σ² < 2.
    gaussian_scale_ess(σ) = (c = 1 / σ^2 - 1 / 2; c > 0 ? σ^2 * sqrt(2c) : 0.0)
    # ESS of N(μ, σ²) under N(0, 1), for σ² < 2. The integrand of ∫ f² / p peaks at 2μ / (2 − σ²):
    # at 50 for μ = 1 and σ = 1.4, where neither density has any mass.
    normal_ess(μ, σ) = σ * sqrt(2 - σ^2) * exp(-μ^2 / (2 - σ^2))
end

@testitem "Evaluation: identical densities and the Gaussian example" tags = [:evaluation] setup = [EvaluationSetup] begin
    for d in (Normal(), TDist(3), SkewT(2.7, 2.2, -0.5, 3.4), Uniform(-1, 2), LogNormal(0.3, 0.8))
        @test emr(d, d) ≈ 0.5 atol = 1e-9
        @test ess(d, d) ≈ 1 atol = 1e-9
    end

    # N(0,1) against N(a,1): ESS = exp(-a²), KL = a²/2 (methodology §3.4).
    p = Normal()
    shifts = (0.25, 0.5, 1.0, 2.0, 3.0)
    @test issorted([0.5; [emr(p, Normal(a, 1)) for a in shifts]]; rev = true, lt = <=)   # falls as they separate
    for a in shifts
        f = Normal(a, 1)
        π = emr(p, f)
        @test ess(p, f) ≈ exp(-a^2) rtol = 1e-9
        @test ess(f, p) ≈ exp(-a^2) rtol = 1e-9
        @test π ≈ emr_direct(p, f, 0.0, a) atol = 1e-10
        @test π ≈ emr(f, p) atol = 1e-12                               # symmetry
        # Bounds (3.4) through total variation, and the lower bound through KL (3.3).
        TV = 2cdf(Normal(), a / 2) - 1
        @test TV^2 / 2 <= 0.5 - π <= TV / 2
        @test π >= 1 / (1 + exp(a^2 / 2))
    end
    @test emr(p, Normal(1, 1)) ≈ 0.398 atol = 5e-4
    @test ess(p, Normal(1, 1)) ≈ 0.368 atol = 5e-4

    # Densities far apart: no overlap to speak of, and nothing undefined.
    @test 0 <= emr(p, Normal(40, 1)) < 1e-80
    @test ess(p, Normal(40, 1)) == 0
end

@testitem "Evaluation: effective sample size when the tails decide" tags = [:evaluation] setup = [EvaluationSetup] begin
    # Gaussian scale: f²/p is a Gaussian kernel far wider than either density as σ² approaches 2,
    # and the integral diverges from there on. The last finite cases need the reference where its
    # density underflows.
    for σ in (1e-6, 0.5, 1.2, 1.4, 1.41, 1.414)
        @test ess(Normal(), Normal(0, σ)) ≈ gaussian_scale_ess(σ) rtol = 1e-8
    end
    for σ in (sqrt(2), 1.5, 3.0)
        @test ess(Normal(), Normal(0, σ)) == 0
    end

    # Student-t: zero exactly when ν_f ≤ ν_p / 2 (methodology §8.2).
    for (νp, νf) in ((4, 50), (4, 6), (4, 2.5), (3.4, 50), (4, 2.1))
        @test ess(TDist(νp), TDist(νf)) ≈ ess_direct(TDist(νp), TDist(νf)) rtol = 1e-8
    end
    for (νp, νf) in ((4, 2), (4, 1), (50, 3), (3.4, 1.7))
        @test ess(TDist(νp), TDist(νf)) == 0
    end
    @test 0 < ess(TDist(4), TDist(2.02)) < ess(TDist(4), TDist(2.1)) < ess(TDist(4), TDist(2.5))
    # Tails that decay slowly: the pieces of the extension are each below the tolerance long
    # before their sum is. Stopping at two such pieces left ∫ f²/p 4 to 23 times the tolerance
    # short, with `converged = true`, at every tolerance; it is now within the tolerance.
    for (p, f) in ((SkewT(2.7, 2.2, -0.5, 3.4), TDist(1.8)),   # f²/p decays as y^(-1.2)
                   (TDist(3.0), TDist(1.55)),                   # as y^(-1.1)
                   (SkewT(0.0, 1.0, 0.5, 4.0), SkewT(0.3, 1.2, -0.4, 2.2)))
        exact = ess(discretize(p, [f], Quadrature(rtol = 1e-13)), 1)
        for rtol in (1e-3, 1e-4, 1e-5, 1e-6, 1e-8)
            design = discretize(p, [f], Quadrature(; rtol))
            @test design.converged
            @test ess(design, 1) ≈ exact rtol = rtol
        end
    end
    @test ess(Normal(), Cauchy()) == 0
    @test ess(Laplace(0.2, 1.3), LogNormal(0, 0.5)) == 0

    # Heavy-tailed reference, light-tailed density: the comfortable direction.
    @test ess(Cauchy(), Normal()) ≈ 1 / quadgk(y -> pdf(Normal(), y)^2 / pdf(Cauchy(), y), -Inf, 0, Inf; rtol = 1e-12)[1] rtol = 1e-9
    # (y = t⁵ removes the integrable singularity of the Gamma density at zero.)
    ratio(y) = pdf(Gamma(0.7, 1.0), y)^2 / pdf(Laplace(0.2, 1.3), y)
    @test ess(Laplace(0.2, 1.3), Gamma(0.7, 1.0)) ≈
          1 / quadgk(t -> ratio(t^5) * 5t^4, 0, 0.2^0.2, 1, 200^0.2; rtol = 1e-12)[1] rtol = 1e-8

    # The EMR is defined whatever the tails.
    @test emr(Normal(), Cauchy()) ≈ emr_direct(Normal(), Cauchy(), 0.0) atol = 1e-9
    @test emr(TDist(50), TDist(3)) ≈ emr_direct(TDist(50), TDist(3), 0.0) atol = 1e-9
end

@testitem "Evaluation: a divergence beyond where the tail extension stops" tags = [:evaluation] setup = [EvaluationSetup] begin
    using Logging

    # A component narrower than the reference in the body and heavier in the tails: p_j² / p
    # falls over the first pieces of the extension, which stopped near 15, and rises without
    # bound further out. These had an ESS between 0.67 and 0.94, with `converged = true`. The
    # first and the last are decided from the integrand far out, the other two from the tail
    # indices: 20 + 20 < 50, and 25 + 25 = 50, a logarithmic divergence.
    for (p, f) in ((Normal(), SkewT(0, 0.5, 0, 50)),
                   (TDist(50), SkewT(0, 0.5, 0, 20)),
                   (TDist(50), SkewT(0, 0.8, 0, 25)),
                   (TDist(4), MixtureModel([Normal(), TDist(2)], [1 - 1e-6, 1e-6])))
        design = discretize(p, [f])
        @test design.converged
        @test ess(design, 1) == 0
    end
    # A logarithmic divergence at a coarse tolerance: after 120 doublings each piece of the tail
    # held less than the tolerance, and the rest was dropped. The ESS was 0.067.
    coarse = discretize(TDist(4), [TDist(2)], Quadrature(; rtol = 1e-2))
    @test coarse.converged
    @test ess(coarse, 1) == 0

    # Just short of divergence the integrals stay finite, from the tail indices and from the
    # integrand far out: 2.0001 + 2.0001 > 4, and a part with a tail index of 2.01.
    near = ess(TDist(4), TDist(2 + 1e-4))
    @test near > 0
    @test near ≈ ess(discretize(TDist(4), [TDist(2 + 1e-4)], Quadrature(; rtol = 1e-13)), 1) rtol = 1e-8
    mixed = MixtureModel([Normal(), TDist(2.01)], [1 - 1e-6, 1e-6])
    @test ess(TDist(4), mixed) ≈ ess(TDist(4), Normal()) rtol = 1e-6
    # From the tail indices pair by pair. A component whose index the type does not give, here
    # a normal, sent every pair to the integrand far out, which takes a tail within 1e-6 of
    # divergence for a divergent one: TDist(2.0000001) had an ESS of 0 next to a normal, and of
    # 1.2e-6 alone.
    alone = ess(discretize(TDist(4), [TDist(2.0000001)]), 1)
    @test alone > 1e-6
    @test ess(discretize(TDist(4), [TDist(2.0000001), Normal()]), 1) ≈ alone rtol = 1e-8
    @test ess(discretize(TDist(4), [Normal(), TDist(2.0000001)]), 2) ≈ alone rtol = 1e-8
    # Closer still, the tail no longer falls after 120 doublings and holds less than the
    # tolerance: the integral is finite, about 1e9 times a piece, and cannot be computed. The
    # design says so; it was dropped, with `converged = true`.
    stalled = with_logger(NullLogger()) do
        discretize(TDist(4), [TDist(2 + 5e-10)], Quadrature(; rtol = 1e-2))
    end
    @test !stalled.converged
    # Not when the cross moment of a pair stalls in that way and comes out infinite: then the
    # integral of one of the two alone is infinite (here of N(0, 1e4)), and the cross moment
    # enters no ESS that is not 0.
    wide = discretize(Normal(), Any[Normal(0, 1.3), Normal(0, 1e4)])
    @test wide.converged
    @test isinf(wide.C[1, 2])
    @test ess(wide, 1) ≈ gaussian_scale_ess(1.3) rtol = 1e-8
end

@testitem "Evaluation: a far point in the mesh" tags = [:evaluation] setup = [EvaluationSetup] begin
    # A breakpoint far out, or a component with a very wide support, left one piece between the
    # last cut of the densities and that point. Its nodes lay beyond where ∫ f² / p dies out, the
    # piece and its halves agreed on nothing, and the tail extension started beyond the far
    # point, on both sides. The effective sample size came out up to 59 times too large, with
    # `converged = true`, and one component's depended on the others. The pieces beyond each
    # density are now graded from it, as the tails are.
    for σ in (1.3, 1.4, 1.41421)
        exact = gaussian_scale_ess(σ)
        alone = discretize(Normal(), [Normal(0, σ)])
        @test ess(alone, 1) ≈ exact rtol = 1e-8
        for points in ([-1e6, 1e6], [1e4], [-50.0])
            design = discretize(Normal(), [Normal(0, σ)], Quadrature(; breakpoints = points))
            @test design.converged
            @test ess(design, 1) ≈ exact rtol = 1e-8
        end
        for wide in (Uniform(-1e6, 1e6), Normal(0, 1e4), MixtureModel([Normal(), Normal(0, 1e4)], [0.99, 0.01]))
            design = discretize(Normal(), Any[Normal(0, σ), wide])
            @test design.converged
            @test ess(design, 1) ≈ exact rtol = 1e-8
            @test emr(design, 1) ≈ emr(alone, 1) rtol = 1e-12
            @test captured_mass(design)[1] ≈ 1 atol = 1e-10
        end
    end
    # A component away from the reference: the integral peaks at 50, beyond all the cuts. A far
    # breakpoint made the effective sample size 10⁸ times too large.
    @test ess(discretize(Normal(), [Normal(1, 1.4)], Quadrature(; breakpoints = [1e5])), 1) ≈ normal_ess(1, 1.4) rtol = 1e-8
    # The densities of [P], December 2018: reference and baseline.
    reference, baseline = SkewT(2.1, 1.1, 0.5, 50.0), SkewT(1.2, 1.9, 2.1, 50.0)
    @test ess(discretize(reference, [baseline], Quadrature(; breakpoints = [5000.0])), 1) ≈
          ess(reference, baseline) rtol = 1e-12
    # A score tilt with a far breakpoint of its own: the breakpoint is one of its knots.
    shifted = tilt(Normal(0, 1.3), identity => 0.5; breakpoints = [1e4])
    @test ess(Normal(), shifted) ≈ normal_ess(0.5, 1.3) rtol = 1e-8
end

@testitem "Evaluation: beyond where the reference's log density can be computed" tags = [:evaluation] setup = [EvaluationSetup] begin
    using Logging

    # The log density of a normal, a Student-t or a skew-t squares the outcome and is -Inf beyond
    # about 1.3e154 standard deviations, while that of a slightly wider component is still
    # finite: a node there made ∫ p_j² / p infinite. The pieces graded out to a far breakpoint put
    # nodes there, and the effective sample size came out 0 with `converged = true`. Pieces are
    # no longer graded where the reference's log density is -Inf.
    exact = normal_ess(0, 1.3)
    for b in (1e160, -1e200, 1e300)
        far = discretize(Normal(), [Normal(0, 1.3)], Quadrature(; breakpoints = [b]))
        @test far.converged
        @test ess(far, 1) ≈ exact rtol = 1e-8
    end
    heavy = discretize(TDist(3), [1.2 * TDist(3)], Quadrature(; breakpoints = [1e200]))
    @test heavy.converged
    @test ess(heavy, 1) ≈ ess(TDist(3), 1.2 * TDist(3)) rtol = 1e-8
    # Some nodes cannot keep out of that region: those of a tail extended from a breakpoint just
    # short of it, those of a companion with mass out there. Every component is left out of
    # ∫ p_j² / p at such a node. The design is flagged when one with a finite log density there
    # has a finite integral: N(0, 1.3), whose log density is finite up to 1.74e154.
    for (points, companions) in ((Float64[1e154], Any[]), (Float64[1e155], Any[]),
                                 (Float64[], Any[Pareto(0.042)]))
        flagged = with_logger(NullLogger()) do
            discretize(Normal(), Any[Normal(0, 1.3); companions], Quadrature(; breakpoints = points))
        end
        @test !flagged.converged
        @test ess(flagged, 1) ≈ exact rtol = 1e-8
    end
    # Not when only components whose integral is infinite anyway are left out: N(0, 1e-4) has a
    # log density of -Inf from 1.3e150 on, the Cauchy's integral is infinite. These designs were
    # flagged too.
    for companion in (Cauchy(), Laplace(0, 1000))
        far = discretize(Normal(), Any[Normal(0, 1e-4), companion], Quadrature(; breakpoints = [-1e300]))
        @test far.converged
        @test ess(far, 1) ≈ normal_ess(0, 1e-4) rtol = 1e-8
        @test ess(far, 2) == 0
    end
    # Every component, not only one whose density is 0 there: the log density of a Student-t
    # with one degree of freedom is about -711 at 1.5e154 and comes out -Inf, while that of
    # 1.3 t(0.8), heavier, is -640. With a breakpoint from 1e154 to 1e155 the effective sample
    # size came out 0. A mixture as the reference overflows there too.
    exact = ess_direct(TDist(1), 1.3 * TDist(0.8))
    for b in (1e154, 1.5e154, 1e155)
        flagged = with_logger(NullLogger()) do
            discretize(TDist(1), [1.3 * TDist(0.8)], Quadrature(; breakpoints = [b]))
        end
        @test !flagged.converged
        @test ess(flagged, 1) ≈ exact rtol = 1e-8
    end
    mixed = MixtureModel([Normal(-1, 1), Normal(1, 1)])
    overflowed = with_logger(NullLogger()) do
        discretize(mixed, [Normal(0, 1.3)], Quadrature(; breakpoints = [1.5e154]))
    end
    @test !overflowed.converged
    @test ess(overflowed, 1) ≈ ess(mixed, Normal(0, 1.3)) rtol = 1e-8
end

@testitem "Evaluation: supports that differ" tags = [:evaluation] setup = [EvaluationSetup] begin
    # U(0,1) against U(0,2): half the mass of the second lies where the first has none.
    design = discretize(Uniform(0, 1), (Uniform(0, 2),))
    @test emr(design, 1) ≈ 1 / 3 atol = 1e-12
    @test ess(design, 1) == 0
    @test captured_mass(design) ≈ [1.0] atol = 1e-12
    @test design.refmass ≈ 1 atol = 1e-12

    # The other way round the reference covers the density.
    @test emr(Uniform(0, 2), Uniform(0, 1)) ≈ 1 / 3 atol = 1e-12
    @test ess(Uniform(0, 2), Uniform(0, 1)) ≈ 1 / 2 atol = 1e-12

    # A reference with a gap between its parts, where the component has mass: the effective
    # sample size is 0 exactly, and the reference's log density of -Inf there is no overflow.
    # These designs were flagged as if it were.
    gap = MixtureModel([Uniform(0, 1), Uniform(2, 3)])
    for p in (gap, truncated(gap; lower = 0, upper = 3))
        gapped = discretize(p, [Uniform(0, 3)])
        @test gapped.converged
        @test ess(gapped, 1) == 0
        @test emr(gapped, 1) ≈ 0.4 atol = 1e-12
    end
    design = discretize(MixtureModel([Beta(2, 2), Beta(2, 2) + 2.0]), [Normal(1.5, 1)])
    @test design.converged
    @test ess(design, 1) == 0

    # A sample from U(0,1) sees only half of U(0,2). Self-normalised weights then report perfect
    # concordance; unnormalised weights give the right EMR and show the missing mass
    # (methodology §8.2).
    n = 1000
    nodes = range(0.0005, 0.9995; length = n)
    normalised = EvaluationDesign(nodes, fill(1 / n, n), fill(1 / n, n, 1))
    @test emr(normalised, 1) ≈ 0.5
    @test ess(normalised, 1) ≈ 1
    @test captured_mass(normalised) ≈ [1.0]
    unnormalised = EvaluationDesign(nodes, fill(1 / n, n), fill(0.5 / n, n, 1))
    @test emr(unnormalised, 1) ≈ 1 / 3
    @test captured_mass(unnormalised) ≈ [0.5]

    # Supports on a half line, with a density that is unbounded at the edge.
    p, f = LogNormal(0, 0.6), Gamma(0.7, 1.5)
    design = discretize(p, (f, Exponential(2.0)))
    @test design.converged
    @test captured_mass(design) ≈ [1.0, 1.0] atol = 1e-7
    @test emr(design, 2) ≈ quadgk(y -> pdf(p, y) * pdf(Exponential(2.0), y) / (pdf(p, y) + pdf(Exponential(2.0), y)), 0, 1, Inf; rtol = 1e-12)[1] atol = 1e-9
end

@testitem "Evaluation: densities unbounded at an end of the support away from 0" tags = [:evaluation, :shift] setup = [EvaluationSetup] begin
    using Logging
    quiet(f) = with_logger(f, NullLogger())

    # Away from 0 numbers are too sparse to come close to an end where a density is unbounded:
    # the nodes of the last pieces round onto it, and quadrature threw. The density is now taken
    # at the nearest number where it is finite. What lies within one unit in the last place of
    # the end is lost, and when that is more than the tolerance the design says so.

    # Beta(2, b) has the density b(1 + b) x (1 - x)^(b - 1), written here in u = 1 - x.
    b = 0.6
    f(u) = b * (1 + b) * (1 - u) * u^(b - 1)
    design = quiet(() -> discretize(Uniform(0, 1), [Beta(2, b)]))
    @test emr(design, 1) ≈ quadgk(u -> f(u) / (1 + f(u)), 0, 1; rtol = 1e-14)[1] atol = 1e-12
    @test captured_mass(design)[1] ≈ 1 atol = 1e-9
    # ∫ f² is (b(1 + b))² B(3, 2b − 1), and 9e-4 of it lies within one unit in the last place of 1.
    c = 2b - 1
    @test ess(design, 1) ≈ c * (c + 1) * (c + 2) / (2 * (b * (1 + b))^2) rtol = 2e-3
    @test !design.converged

    # A reference unbounded at both ends: the EMR and the ESS do not depend on what lies there.
    g(x) = 6x * (1 - x)
    arcsine(x) = 1 / (π * sqrt(x * (1 - x)))
    design = quiet(() -> discretize(Beta(0.5, 0.5), [Beta(2, 2)]))
    @test emr(design, 1) ≈ quadgk(x -> (a = arcsine(x); isfinite(a) ? a * g(x) / (a + g(x)) : g(x)), 0, 0.5, 1; rtol = 1e-14)[1] atol = 1e-12
    @test ess(design, 1) ≈ 1 / quadgk(x -> g(x)^2 / arcsine(x), 0, 0.5, 1; rtol = 1e-14)[1] rtol = 1e-12
    @test design.refmass ≈ 1 atol = 1e-8

    # A gamma with shape below one, moved off 0 as `location_shift` moves it, and the reference
    # moved with it: the EMR and ESS of the two not moved. Against the normal the end holds
    # nothing that matters; against the Laplace one unit in the last place at 1.6 holds 1e-6 of
    # ∫ p_j² / p.
    base = Gamma(0.7, 1.0)
    moved = location_shift(base, 2.0)
    shift = minimum(moved)
    @test shift > 1
    for p in (Normal(), Laplace(0.2, 1.3))
        a, m = discretize(p, [base]), quiet(() -> discretize(p + shift, [moved]))
        @test emr(m, 1) ≈ emr(a, 1) atol = 1e-12
        @test ess(m, 1) ≈ ess(a, 1) rtol = 1e-5
        @test captured_mass(m)[1] ≈ 1 atol = 1e-9
        @test m.converged == (p isa Normal)
    end
    result = quiet(() -> synthesize(Normal(1.0, 2.0), Gamma(0.5, 2.0), [Scenario("Up"; median = 2.0, method = :shift)]; backstop = false))
    @test all(x -> 0 < x < 0.5, emr(result.design))
    # Next to the moved end halving gives up on ∫ p_j² / p alone, which against a normal is
    # infinite through the tails whatever the end holds: the design has converged. Before, it
    # had not against N(2, 3), and had against N(1, 1), depending on the scale of the reference.
    design = quiet(() -> discretize(Normal(2, 3), [moved]))
    @test design.converged
    @test ess(design, 1) == 0
    result = quiet(() -> synthesize(Normal(2, 3), base, [Scenario("Up"; median = 2.0, method = :shift)]; backstop = false))
    @test result.design.converged

    # Moved so that its end lands where numbers are denser than at the end it had: the density is
    # then infinite on every number that rounds onto that end, here all those within 5.6e-17
    # below 0, and what they hold is lost: no more than 1.5 √(5.6e-17). Halving sees a density
    # that is finite there and agrees; the design says it is not converged all the same. Moved to
    # [−1, 0], Beta(2, 0.5) is the mirror image of Beta(0.5, 2), and the reference is symmetric.
    p = Normal(0, 2)
    a, m = quiet(() -> discretize(p, [Beta(0.5, 2)])), quiet(() -> discretize(p, [Beta(2, 0.5) - 1.0]))
    @test emr(m, 1) ≈ emr(a, 1) atol = 1e-12
    @test 0 <= 1 - captured_mass(m)[1] < 1.5 * sqrt(5.6e-17)
    @test !m.converged
end

@testitem "Evaluation: the numbers that round onto a moved end" tags = [:evaluation, :shift] setup = [EvaluationSetup] begin
    using Logging
    using ScenarioSynthesis: _finite_near
    quiet(f) = with_logger(f, NullLogger())

    # Moved to [−1, 0], Beta(2, 0.5) has a density that Distributions gives as infinite on all
    # the numbers that round onto its end: those within 5.6e-17 below 0, and those within 1.1e-16
    # above it, outside the support. Outside, the density is 0. Inside, it is taken at the first
    # finite number below, found from anywhere in the run: doubling the step alone jumped over
    # the support from most of these points, and quadrature threw.
    d = Beta(2, 0.5) - 1.0
    for y in (-1e-37, -1e-100, -1e-300, -5e-324, 0.0)
        l, n = _finite_near(d, y)
        @test isfinite(l)
        @test l == logpdf(d, prevfloat(y, n))
        @test logpdf(d, prevfloat(y, n - 1)) == Inf
    end
    for y in (1e-37, 5e-17)
        @test logpdf(d, y) == Inf
        @test _finite_near(d, y) == (-Inf, 0)
    end

    # Nodes in that run come from a reference centred in it, from a breakpoint, or from a gamma
    # next to it, whose pieces are dense near 0. Moved to [−1, 0], Beta(2, b) is the mirror image
    # of Beta(b, 2), and the reference is symmetric.
    p = Normal(0, 2)
    mirror = quiet(() -> discretize(p, [Beta(0.5, 2)]))
    for found in (quiet(() -> discretize(Normal(-3e-37, 2), [d])),
                  quiet(() -> discretize(p, [d], Quadrature(; breakpoints = [-1e-37]))),
                  quiet(() -> discretize(p, [d, Gamma(0.5, 1.0)])))
        @test emr(found, 1) ≈ emr(mirror, 1) atol = 1e-12
        @test 0 <= 1 - captured_mass(found)[1] < 1.5 * sqrt(5.6e-17)
    end
    both = discretize(p, [Beta(2, 0.8) - 1.0, Gamma(0.5, 1.0)])
    @test both.converged
    @test emr(both, 1) ≈ emr(p, Beta(0.8, 2)) atol = 1e-12
    @test ess(both, 1) ≈ ess(p, Beta(0.8, 2)) rtol = 1e-8
    @test emr(both, 2) ≈ emr(p, Gamma(0.5, 1.0)) atol = 1e-12

    # Just outside the support the density is 0, not the value inside: Beta(2, 0.5) moved to end
    # at 0.001, next to a gamma that starts there. Before, nodes beyond the end held 7.9e-9 of its
    # mass, and the design captured more than all of it.
    shifted = Beta(2, 0.5) - 0.999
    stop = maximum(shifted)
    @test logpdf(shifted, nextfloat(stop, 100)) == Inf
    @test _finite_near(shifted, nextfloat(stop, 100)) == (-Inf, 0)
    design = quiet(() -> discretize(Normal(), [shifted, Gamma(0.5, 1.0) + stop]))
    beyond = design.nodes .> stop
    @test count(beyond) > 100
    @test all(iszero, design.M[beyond, 1])
    @test captured_mass(design)[1] < 1

    # In a mixture, part by part: 1e-17 is outside the support of the moved part, where it is
    # infinite, and inside that of the other.
    mix = MixtureModel([Beta(2, 0.8) - 1.0, Beta(0.8, 2)])
    @test logpdf(mix, 1e-17) == Inf
    @test _finite_near(mix, 1e-17)[1] ≈ log(0.5) + logpdf(Beta(0.8, 2), 1e-17) rtol = 1e-14
    a, b = discretize(p, [mix]), discretize(p, [MixtureModel([-1.0 * Beta(0.8, 2), Beta(0.8, 2)])])
    @test a.converged
    @test emr(a, 1) ≈ emr(b, 1) atol = 1e-12
    @test ess(a, 1) ≈ ess(b, 1) rtol = 1e-9

    # A mixture moved as a whole, as `location_shift` moves it, is searched part by part too, each
    # part moved. Searched as one distribution, 1e-17 was given the density inside the Beta part,
    # found 8.7e18 numbers away; mapped to the unmoved mixture, it rounds onto the end of that
    # part, which gives the same density one number away.
    base = MixtureModel([Beta(2, 0.5), Uniform(0, 2)])
    whole = location_shift(base, median(base) - 1.0)
    @test whole isa Distributions.AffineDistribution
    @test logpdf(whole, 1e-17) == Inf
    nearest = _finite_near(whole, 1e-17)
    @test nearest[1] ≈ log(0.25) rtol = 1e-14
    @test nearest[2] == 0
    moved = MixtureModel([Beta(2, 0.5) - 1.0, Uniform(-1, 1)])
    a, b = quiet(() -> discretize(Normal(1e-17, 2), [whole])), quiet(() -> discretize(Normal(1e-17, 2), [moved]))
    @test captured_mass(a)[1] ≈ captured_mass(b)[1] atol = 1e-12
    @test emr(a, 1) ≈ emr(b, 1) atol = 1e-12
end

@testitem "Evaluation: jumps and kinks" tags = [:evaluation] setup = [EvaluationSetup] begin
    # A density with a jump that nothing declares: 1.5 on [0, 0.5), 0.5 on [0.5, 1].
    struct Step <: ContinuousUnivariateDistribution end
    Distributions.logpdf(::Step, y::Real) = 0 <= y < 0.5 ? log(1.5) : (0.5 <= y <= 1 ? log(0.5) : -Inf)
    Distributions.quantile(::Step, u::Real) = u <= 0.75 ? u / 1.5 : 0.5 + (u - 0.75) / 0.5
    Base.minimum(::Step) = 0.0
    Base.maximum(::Step) = 1.0

    p = Uniform(-0.2, 1.3)
    found = discretize(p, (Step(),))
    told = discretize(p, (Step(),), Quadrature(; breakpoints = [0.5]))
    for design in (found, told)
        @test design.converged
        @test emr(design, 1) ≈ 34 / 91 atol = 1e-9
        @test ess(design, 1) ≈ 8 / 15 atol = 1e-9
        @test captured_mass(design) ≈ [1.0] atol = 1e-9
    end
    @test length(told.β) < length(found.β)       # a declared jump costs fewer nodes

    # Jumps at the ends of a support are found from `minimum` and `maximum`; kinks by halving.
    f = truncated(Normal(0.5, 2); lower = -1, upper = 3)
    @test emr(Laplace(0.2, 1.3), f) ≈ emr_direct(Laplace(0.2, 1.3), f, -1.0, 0.2, 3.0) atol = 1e-9
    @test emr(Normal(), Uniform(0.3, 1.7)) ≈ emr_direct(Normal(), Uniform(0.3, 1.7), 0.3, 1.7) atol = 1e-10
end

@testitem "Evaluation: mixtures of components" tags = [:evaluation] setup = [EvaluationSetup] begin
    components = [Normal(-1, 1), Normal(2, 0.7), TDist(4)]
    weights = [0.2, 0.5, 0.3]
    reference = MixtureModel(components, weights)
    design = discretize(reference, components)
    @test design.converged

    # A reference that is itself a mixture of the components is matched exactly by its weights,
    # and by no other weights.
    @test emr(design, weights) ≈ 0.5 atol = 1e-9
    @test ess(design, weights) ≈ 1 atol = 1e-9
    for α in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, 0.4, 0.3], [0.2, 0.5 - 1e-3, 0.3 + 1e-3])
        @test emr(design, α) < 0.5
        @test ess(design, α) < 1
    end

    # The mixture evaluated from the design is the mixture evaluated as a density of its own.
    α = [0.5, 0.1, 0.4]
    f = MixtureModel(components, α)
    @test emr(design, α) ≈ emr(reference, f) atol = 1e-9
    @test ess(design, α) ≈ ess(reference, f) atol = 1e-9
    @test emr(design, α) ≈ emr_direct(reference, f, -1.0, 2.0) atol = 1e-9
    @test ess(design, α) ≈ 1 / quadgk(y -> pdf(f, y)^2 / pdf(reference, y), -Inf, -1, 2, Inf; rtol = 1e-12)[1] atol = 1e-9

    # One component alone: by index, by unit weights, and all at once.
    for j in 1:3
        unit = [k == j ? 1.0 : 0.0 for k in 1:3]
        @test emr(design, j) ≈ emr(design, unit) atol = 1e-15
        @test ess(design, j) ≈ ess(design, unit) rtol = 1e-14
        @test emr(design, j) ≈ emr(reference, components[j]) atol = 1e-9
        @test ess(design, j) ≈ ess(reference, components[j]) atol = 1e-9
    end
    @test emr(design) == [emr(design, j) for j in 1:3]
    @test ess(design) == [ess(design, j) for j in 1:3]

    # The EMR is concave in the weights (methodology §4.4).
    a, b = [0.7, 0.2, 0.1], [0.1, 0.3, 0.6]
    @test emr(design, (a .+ b) ./ 2) >= (emr(design, a) + emr(design, b)) / 2

    # A component with infinite variance of its weights spoils any mixture it enters, and only those.
    heavy = discretize(TDist(4), [TDist(50), TDist(1)])
    @test ess(heavy, 1) > 0.9
    @test ess(heavy, 2) == 0
    @test ess(heavy, [0.99, 0.01]) == 0
    @test ess(heavy, [1.0, 0.0]) == ess(heavy, 1)
    @test 0 < emr(heavy, [0.99, 0.01]) < 0.5
end

@testitem "Evaluation: moved, scaled and truncated densities" tags = [:evaluation, :shift] setup = [EvaluationSetup] begin
    # Distributions wraps a mixture that is moved, scaled or truncated, and `location_shift` moves
    # anything but a skew-t that way. A part 10⁴ times narrower than the rest, with weight 1e-5,
    # falls between the quantiles of the whole: it is resolved through the wrapper, as in the
    # mixture itself. Before, its mass left the design with `converged = true`.
    spiky = MixtureModel([Normal(0, 1), Normal(0.3, 1e-4)], [1 - 1e-5, 1e-5])
    reference = Normal(0.5, 1.2)
    exact = emr_direct(reference, spiky, 0.3 - 1e-3, 0.3, 0.3 + 1e-3)
    moved = location_shift(spiky, median(spiky) + 0.5)
    @test moved isa Distributions.AffineDistribution
    for (p, f) in ((reference, spiky), (reference + 0.5, moved), (Normal(-0.5, 1.2), -1.0 * spiky))
        design = discretize(p, [f])
        @test design.converged
        @test captured_mass(design)[1] ≈ 1 atol = 1e-10
        @test emr(design, 1) ≈ exact atol = 1e-10
    end
    for (f, cuts) in ((truncated(spiky; lower = -5), (-5.0, 0.3 - 1e-3, 0.3, 0.3 + 1e-3)),
                      (truncated(spiky; upper = 5), (0.3 - 1e-3, 0.3, 0.3 + 1e-3, 5.0)))
        design = discretize(reference, [f])
        @test design.converged
        @test captured_mass(design)[1] ≈ 1 atol = 1e-10
        @test emr(design, 1) ≈ emr_direct(reference, f, cuts...) atol = 1e-10
    end
    # A scenario moved from a mixture baseline, as `Scenario(...; method = :shift)` makes it.
    baseline = MixtureModel([Normal(0, 1), Normal(5, 1e-4)], [1 - 1e-4, 1e-4])
    @test captured_mass(discretize(Normal(0.5, 2), [location_shift(baseline, 1.0)]))[1] ≈ 1 atol = 1e-10

    # A tilt moved is a tilt of the moved baseline, with its jump moved: the same density, cut at
    # the same points, so the same design. Before, only the wrapper's quantiles cut it.
    skewt = SkewT(1.3, 1.146, 0.0, 50.0)
    moved = location_shift(tilt(skewt, 0.5 => -0.35), 1.0)
    direct = tilt(location_shift(skewt, 1.3 + 1.35), 0.5 => 1.0)
    p = SkewT(1.0, 1.5, 0.3, 5.0)
    a, b = discretize(p, [moved]), discretize(p, [direct])
    @test emr(a, 1) ≈ emr(b, 1) atol = 1e-12
    @test ess(a, 1) ≈ ess(b, 1) rtol = 1e-10
    @test length(a.β) == length(b.β)
end

@testitem "Evaluation: the design" tags = [:evaluation] setup = [EvaluationSetup] begin
    reference = SkewT(2.7, 2.2, -0.5, 3.4)
    components = [SkewT(m, 1.1, 0.0, 50.0) for m in (1.3, -0.35, 1.9)]
    design = discretize(reference, components)

    @test design isa EvaluationDesign{Float64}
    @test design.converged
    @test size(design.M) == (length(design.nodes), 3) == (length(design.β), 3)
    @test issorted(design.nodes) && allunique(design.nodes)
    @test all(>=(0), design.β) && all(>=(0), design.M)
    @test design.refmass ≈ 1 atol = 1e-9
    @test sum(design.β) ≈ design.refmass atol = 1e-12
    @test captured_mass(design) ≈ ones(3) atol = 1e-9
    @test vec(sum(design.M; dims = 1)) ≈ captured_mass(design) atol = 1e-12
    # A copy, not the field: changing it leaves the design as it was.
    copied = captured_mass(design)
    @test copied == design.captured && copied !== design.captured
    copied[1] = -1.0
    @test design.captured[1] ≈ 1 atol = 1e-9

    # Cross moments: symmetric, equal to M' diag(1/β) M when the far tails carry nothing, and
    # consistent with the Cauchy–Schwarz inequality that keeps the ESS below one.
    @test design.C == design.C'
    @test design.C ≈ design.M' * (design.M ./ design.β) rtol = 1e-9
    @test all(>=(1 - 1e-9), [design.C[j, j] for j in 1:3])
    @test all(j -> 0 < ess(design, j) <= 1, 1:3)

    # A tighter tolerance buys more nodes and the same answer; so does a higher order.
    loose = discretize(reference, components, Quadrature(; rtol = 1e-6))
    tight = discretize(reference, components, Quadrature(; rtol = 1e-12, order = 20))
    @test length(loose.β) < length(design.β) < length(tight.β)
    α = [0.5, 0.2, 0.3]
    @test emr(loose, α) ≈ emr(tight, α) atol = 1e-6
    @test emr(design, α) ≈ emr(tight, α) atol = 1e-10
    @test ess(design, α) ≈ ess(tight, α) atol = 1e-10

    # Components as a tuple or a vector, in the order given.
    swapped = discretize(reference, (components[3], components[1]))
    @test emr(swapped, 1) ≈ emr(design, 3) atol = 1e-10
    @test emr(swapped, 2) ≈ emr(design, 1) atol = 1e-10

    @test sprint(show, design) == "EvaluationDesign($(length(design.β)) nodes, 3 components)"
    text = sprint(show, MIME"text/plain"(), design)
    @test occursin("3 components", text) && occursin("reference mass captured", text)
    @test !occursin("tolerance not reached", text)
end

@testitem "Evaluation: nodes that are the same number" tags = [:evaluation] setup = [EvaluationSetup] begin
    using StableRNGs
    # The quantile at 1/2 and the median computed from the upper tail differ by a few units in
    # the last place for most skew-t references: the piece between them repeated its nodes. The
    # design above has unique nodes only because its two medians agree, and only from QuadGK 2.8.1.
    rng = StableRNG(7)
    references = [SkewT(randn(rng), 0.5 + 2rand(rng), 2randn(rng), 2 + 20rand(rng)) for _ in 1:12]
    components = [SkewT(m, 1.1, 0.0, 50.0) for m in (1.3, -0.35, 1.9)]
    function unmerged(r)
        acc = ScenarioSynthesis._quadrature(r, components, Quadrature())
        o = sortperm(acc.x)
        return acc.x[o], acc.β[o], permutedims(reshape(acc.rows, 3, length(o)))[o, :]
    end
    repeated = [r for r in references if !allunique(first(unmerged(r)))]
    @test length(repeated) >= 3
    @test all(r -> allunique(discretize(r, components).nodes), references)

    # Their rows are added: proportional rows, so nothing changes but rounding.
    α = [0.5, 0.2, 0.3]
    for r in repeated
        merged = discretize(r, components)
        x, β, M = unmerged(r)
        raw = EvaluationDesign(x, β, M)
        @test length(merged.β) < length(β)
        @test sum(merged.β) ≈ sum(β) rtol = 1e-14
        @test vec(sum(merged.M; dims = 1)) ≈ vec(sum(M; dims = 1)) rtol = 1e-14
        @test emr(merged, α) ≈ emr(raw, α) rtol = 1e-14
        @test synthesis_weights(merged).weights ≈ synthesis_weights(raw).weights atol = 1e-12
    end
end

@testitem "Evaluation: designs from masses computed elsewhere" tags = [:evaluation] setup = [EvaluationSetup] begin
    using StableRNGs

    # A reference sample with self-normalised importance weights (methodology §8.1–8.2):
    # the design reproduces the sample formulas (8.1) and (8.2) exactly.
    rng = StableRNG(2025)
    n = 200_000
    p, f1, f2 = Normal(), Normal(0.5, 1), Normal(-0.3, 0.8)
    y = rand(rng, p, n)
    W = hcat(pdf.(f1, y) ./ pdf.(p, y), pdf.(f2, y) ./ pdf.(p, y))
    W ./= sum(W; dims = 1)
    design = EvaluationDesign(y, fill(1 / n, n), W)
    @test design.converged
    @test captured_mass(design) ≈ [1.0, 1.0]

    α = [0.4, 0.6]
    w = W * α
    @test emr(design, α) ≈ sum(w ./ (w .+ 1 / n)) / n rtol = 1e-12
    @test ess(design, α) ≈ 1 / (n * sum(abs2, w)) rtol = 1e-12
    @test ess(design, 1) ≈ 1 / (n * sum(abs2, W[:, 1])) rtol = 1e-12

    # ... and agrees with quadrature within sampling error.
    exact = discretize(p, (f1, f2))
    @test emr(design, α) ≈ emr(exact, α) atol = 3e-3
    @test ess(design, α) ≈ ess(exact, α) atol = 1e-2
    @test ess(design, 1) ≈ exp(-0.25) atol = 1e-2

    # Mass where the reference has none: no contribution to the EMR, infinite cross moment.
    gap = EvaluationDesign([1, 2, 3], [0.5, 0.5, 0.0], [0.25 0.5; 0.25 0.5; 0.5 0.0])
    @test gap.C[1, 1] == Inf && isfinite(gap.C[2, 2]) && isfinite(gap.C[1, 2])
    @test ess(gap, 1) == 0
    @test ess(gap, 2) ≈ 1
    @test emr(gap, 1) ≈ 2 * (0.5 * 0.25 / 0.75)
    # However small the mass there. The product of the two masses, formed first, underflowed to
    # zero and the term was dropped: this design had an ESS of 1.
    tiny = EvaluationDesign([1, 2], [0.0, 1.0], [1e-200 0.0; 1.0 1.0])
    @test tiny.C[1, 1] == Inf
    @test ess(tiny, 1) == 0
    @test tiny.C[1, 2] == tiny.C[2, 2] == 1
    # Masses whose products underflow where the reference has mass. In Float16 the product of
    # two masses of 1/8192 is below the smallest number, and identical masses had an ESS of Inf.
    # Their EMR is summed in Float64 at least: in Float16 the sum stopped growing at 0.125.
    for T in (Float16, Float32, Float64)
        masses = fill(T(1 / 8192), 8192)
        same = EvaluationDesign(1:8192, masses, reshape(masses, :, 1))
        @test ess(same, 1) == 1
        @test emr(same, 1) === emr(same, [one(T)]) === T(0.5)
        @test synthesis_weights(same).emr === T(0.5)
    end
    # A Float32 design of a million equal masses had an EMR of 0.50452, nine times the sampling
    # error of a sample that size.
    masses = fill(1.0f-6, 10^6)
    @test emr(EvaluationDesign(1:10^6, masses, reshape(masses, :, 1)), 1) ≈ 0.5 atol = 1e-7
    # A cross moment whose term overflows on the way, not in the end: a mass of 1e-10 where the
    # reference has 1e-320 gave an infinite moment and an ESS of 0, for a term of 1e300.
    far = EvaluationDesign([1, 2], [1e-320, 1.0], reshape([1e-10, 1 - 1e-10], 2, 1))
    @test far.C[1, 1] ≈ Float64(big(1e-10)^2 / big(1e-320) + big(1 - 1e-10)^2) rtol = 1e-14
    @test ess(far, 1) ≈ 1 / far.C[1, 1] rtol = 1e-14
    # Weights whose product underflows, on a component with mass where the reference has none:
    # the ESS of the mixture is 0. The product times the infinite moment was NaN.
    outside = EvaluationDesign([1, 2], [0.0, 1.0], [0.0 1.0; 1.0 0.0])
    @test outside.C[2, 2] == Inf
    @test ess(outside, [1.0, 1e-200]) == 0
    @test ess(outside, [1.0, 0.0]) == 1
    # The cross moments are stored in the design's type, as documented: in Float16 one above
    # 65504 is infinite and the ESS comes out 0, where in Float64 it is 3.8e-6.
    for T in (Float16, Float64)
        edge = EvaluationDesign(1:3, T[2.0^-20, 2.0^-10 - 2.0^-20, 1 - 2.0^-10], reshape(T[0.5, 0, 0.5], 3, 1))
        @test ess(edge, 1) == (T == Float16 ? 0 : 1 / (0.25 / 2.0^-20 + 0.25 / (1 - 2.0^-10)))
    end
    # So is a cross moment of masses above 256 in Float16, at least the square of the mass, and
    # the ESS of a component alone then comes out 0 too, as for the same weights given as a
    # vector: the square of the mass overflowed in the design's type, and it was NaN.
    large = EvaluationDesign(1:2, Float16[0.5, 0.5], reshape(Float16[150.0, 150.0], 2, 1))
    @test large.C[1, 1] == Inf
    @test ess(large, 1) === Float16(0)
    @test ess(large) == [ess(large, 1)] == [ess(large, [1.0])]
    @test ess(EvaluationDesign(1:2, Float16[0.5, 0.5], reshape(Float16[0.5, 0.5], 2, 1)), 1) === Float16(1)
    # In Float64 too, above √floatmax, 1.3e154: the square of the mass overflowed, and against
    # the infinite cross moment the ESS was NaN, alone and as a vector of weights.
    huge = EvaluationDesign([0.0, 1.0], [0.5, 0.5], reshape([1e200, 1e200], 2, 1))
    @test huge.C[1, 1] == Inf
    @test ess(huge, 1) === ess(huge, [1.0]) === 0.0
    # Where the square overflows and the cross moment does not, the ESS is formed without the
    # square: (mass / C) mass. Against reference masses of 1e200 it is 2e200; it was Inf.
    unscaled = EvaluationDesign([0.0, 1.0], [1e200, 1e200], reshape([1e160, 1e160], 2, 1))
    @test ess(unscaled, 1) ≈ 2e200 rtol = 1e-14
    @test ess(unscaled, [1.0]) ≈ 2e200 rtol = 1e-14

    # Captured masses negative or not a number, masses that add up beyond the largest number and
    # designs without nodes are refused. The first two were accepted and returned by
    # `captured_mass`; the last gave an EMR and an ESS of 0. An infinite captured mass is an
    # average density ratio beyond that number, and is kept.
    one_column = reshape([1.0, 0.0], 2, 1)
    @test_throws "non-negative" EvaluationDesign(1:2, [0.5, 0.5], one_column; captured = [-1.0])
    @test_throws "non-negative" EvaluationDesign(1:2, [0.5, 0.5], one_column; captured = [NaN])
    @test captured_mass(EvaluationDesign(1:2, [0.5, 0.5], one_column; captured = [Inf])) == [Inf]
    @test_throws "finite numbers" EvaluationDesign(1:2, [0.5, 0.5], reshape([1e308, 1e308], 2, 1))
    @test_throws "at least one node" EvaluationDesign(Float64[], Float64[], zeros(0, 1))

    # Integer and mixed element types are promoted.
    @test EvaluationDesign(1:2, [1, 1] .// 2, [1 0; 0 1]) isa EvaluationDesign{Float64}

    @test_throws DimensionMismatch EvaluationDesign(1:3, [0.5, 0.5], [0.5 0.5; 0.5 0.5])
    @test_throws DimensionMismatch EvaluationDesign(1:2, [0.5, 0.5, 0.0], [0.5 0.5; 0.5 0.5])
    @test_throws ArgumentError EvaluationDesign(1:2, [0.5, -0.5], [0.5 0.5; 0.5 0.5])
    @test_throws ArgumentError EvaluationDesign(1:2, [0.5, 0.5], [0.5 NaN; 0.5 0.5])
    @test_throws ArgumentError EvaluationDesign(1:2, [0.5, 0.5], zeros(2, 0))
end

@testitem "Evaluation: ESS when second moments underflow" tags = [:evaluation] begin
    for a in (Float16(1e-4), 1f-24, 1e-160, 1e-200, 1e-320)
        T = typeof(a)
        single = EvaluationDesign([1], T[1], reshape([a], 1, 1))
        @test ess(single, 1) === one(T)
        @test ess(single, [1.0]) == 1
        @test synthesis_weights(single).ess === one(T)
        d = EvaluationDesign(1:2, T[0.25, 0.75], T[a 0 0; 0 3a 0])
        @test ess(d) ≈ T[0.25, 0.75, 0]
        @test ess(d, T[0.5, 0.5, 0]) ≈ one(T)
        @test ess(d, T[0, 0, 1]) == 0
    end
    d = EvaluationDesign(1:2, [0.25, 0.75], [1e-200 0 0; 0 3e-200 0])
    @test ess(d, [1e-200, 1e-200, 1.0]) ≈ 1
    gap = EvaluationDesign(1:2, [1.0, 0.0], [1e-200 0; 0 1e-200])
    @test ess(gap, [1.0, 0.0]) == 1
    @test ess(gap, [0.5, 0.5]) == 0
end

@testitem "Evaluation: densities of the paper" tags = [:evaluation, :replication] setup = [EvaluationSetup] begin
    # Baseline against reference, from the published skew-t parameters (methodology §10.3). The
    # published values are Monte Carlo estimates from fitted, unrounded parameters.

    # December 2007, NY Fed reference. Baseline scale from (5.7).
    reference = SkewT(2.7, 2.2, -0.5, 3.4)
    baseline = SkewT(1.3, 1.2 / quantile(TDist(50), 0.85), 0.0, 50.0)
    @test ess(reference, baseline) ≈ 0.626 atol = 0.015        # Table 4: 62.6
    @test emr(reference, baseline) ≈ 0.41 atol = 0.006         # Table 4: 0.41
    @test ess(reference, baseline) ≈ 0.615 atol = 1e-3         # methodology §10.5
    @test emr(reference, baseline) ≈ emr_direct(reference, baseline, 1.3, 2.7) atol = 1e-10
    @test ess(reference, baseline) ≈ ess_direct(reference, baseline) rtol = 1e-9

    # December 2018, NY Fed reference, skewed baseline.
    reference = SkewT(2.5, 1.3, -0.3, 3.0)
    baseline = SkewT(1.2, 1.9, 2.1, 50.0)
    @test ess(reference, baseline) ≈ 0.885 atol = 0.015        # Table 4: 88.5
    @test emr(reference, baseline) ≈ 0.47 atol = 0.006         # Table 4: 0.47
    @test ess(reference, baseline) ≈ ess_direct(reference, baseline) rtol = 1e-9

    # December 2018, Tealbook reference: lighter-tailed than the baseline on the right. The EMR
    # agrees with Table 5 (0.49). The ESS does not (77.7 published): a third of ∫ f²/p lies beyond
    # the reference's one-in-a-million quantile, out of reach of a sample of 10⁶ (methodology §10.6).
    reference = SkewT(2.1, 1.1, 0.5, 50.0)
    @test emr(reference, baseline) ≈ 0.49 atol = 0.006
    @test ess(reference, baseline) ≈ ess_direct(reference, baseline) rtol = 1e-9
    @test 0.35 < ess(reference, baseline) < 0.45
end

@testitem "Evaluation: arguments" tags = [:evaluation] setup = [EvaluationSetup] begin
    design = discretize(Normal(), [Normal(1, 1), Normal(-1, 2)])

    @test_throws DimensionMismatch emr(design, [1.0])
    @test_throws DimensionMismatch ess(design, [0.2, 0.3, 0.5])
    @test_throws ArgumentError emr(design, [0.5, 0.6])           # do not sum to one
    @test_throws ArgumentError ess(design, [1.5, -0.5])          # negative
    @test_throws ArgumentError emr(design, [NaN, 1.0])
    @test_throws BoundsError emr(design, 0)
    @test_throws BoundsError ess(design, 3)
    @test emr(design, [1, 0]) == emr(design, 1)                  # integer weights are fine

    @test_throws ArgumentError discretize(Normal(), Normal[])
    @test_throws ArgumentError discretize(Normal(), (Normal(), Poisson(2.0)))
    @test_throws ArgumentError Quadrature(; rtol = 0.5)
    @test_throws ArgumentError Quadrature(; rtol = 1e-15)
    @test_throws ArgumentError Quadrature(; order = 1)
    @test_throws ArgumentError Quadrature(; breakpoints = [0.0, Inf])
    @test Quadrature() isa EvaluationMethod
    @test Quadrature(; breakpoints = (2, 1)).breakpoints == [1.0, 2.0]

    # The default method is quadrature.
    @test emr(discretize(Normal(), (Normal(1, 1),)), 1) == emr(Normal(), Normal(1, 1); method = Quadrature())
end
