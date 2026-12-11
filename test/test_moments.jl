#! format: off
# Moments of the tilted distributions: mean, variance, skewness and kurtosis by quadrature.

@testitem "Moments of tilts: cases with a known answer" tags = [:moments, :tilting] begin
    using Distributions

    # A normal tilted on three percentiles is a mixture of truncated normals with the target
    # probabilities.
    b = Normal(1.3, 1.1)
    probs, values = [0.15, 0.5, 0.85], [-1.0, 1.3, 2.9]
    d = tilt(b, probs => values)
    edges = [-Inf; values; Inf]
    share = diff([0; probs; 1])
    parts = [truncated(b, edges[i], edges[i + 1]) for i in 1:4]
    m = sum(share .* mean.(parts))
    v = sum(share .* (var.(parts) .+ (mean.(parts) .- m) .^ 2))
    @test mean(d) ≈ m rtol = 1e-12
    @test var(d) ≈ v rtol = 1e-12
    @test std(d) ≈ sqrt(v) rtol = 1e-12

    # A support with ends: a uniform cut at 0.3, half the probability on each side.
    u = tilt(Uniform(0, 1), 0.5 => 0.3)
    @test mean(u) ≈ 0.4 rtol = 1e-12
    @test var(u) ≈ 0.5 * 0.03 + 0.5 * (1 - 0.027) / 2.1 - 0.16 rtol = 1e-12
    # One end: an exponential, by the same argument with truncated exponentials.
    e = tilt(Exponential(2.0), 0.5 => 0.7)
    low, high = truncated(Exponential(2.0), 0, 0.7), truncated(Exponential(2.0), 0.7, Inf)
    @test mean(e) ≈ 0.5 * mean(low) + 0.5 * mean(high) rtol = 1e-12
    @test mean(high) ≈ 2.7                                             # memoryless: the check of the check

    # A tilt that asks for what the baseline already has changes nothing: all four moments of a
    # skew-t, which are known in closed form.
    s = SkewT(1.2, 1.9, 2.1, 5.0)
    same = tilt(s, 0.5 => median(s))
    @test tilting_ess(same) ≈ 1
    for moment in (mean, var, skewness, kurtosis)
        @test moment(same) ≈ moment(s) rtol = 1e-10
    end

    # Tilts on scores. A mean on a normal is a shift of location; on a gamma, a change of scale.
    shifted = tilt(Normal(1.3, 1.1), identity => 0.5)
    @test mean(shifted) ≈ 0.5 atol = 1e-10
    @test var(shifted) ≈ 1.21 rtol = 1e-10
    @test skewness(shifted) ≈ 0 atol = 1e-10
    @test kurtosis(shifted) ≈ 0 atol = 1e-10
    g = tilt(Gamma(3.0, 2.0), identity => 4.0)                         # Gamma(3, 4/3)
    @test mean(g) ≈ 4 rtol = 1e-10
    @test var(g) ≈ var(Gamma(3.0, 4 / 3)) rtol = 1e-10
    @test skewness(g) ≈ skewness(Gamma(3.0, 4 / 3)) rtol = 1e-10
    @test kurtosis(g) ≈ kurtosis(Gamma(3.0, 4 / 3)) rtol = 1e-10
    # Mean and second moment asked for together are the mean and variance obtained.
    both = tilt(Normal(0, 1), (identity, y -> y^2) => (0.3, 0.5))
    @test mean(both) ≈ 0.3 atol = 1e-9
    @test var(both) ≈ 0.5 - 0.09 rtol = 1e-9
    # An indicator score and the percentile it amounts to: two computations of the same tilt.
    base = SkewT(1.3, 1.146, 0.0, 50.0)
    risk, formula = tilt(base, (y -> y < 0) => 0.8), tilt(base, 0.8 => 0.0)
    for moment in (mean, var, skewness, kurtosis)
        @test moment(risk) ≈ moment(formula) rtol = 1e-9
    end
    @test mean(risk) < 0 < mean(base)
end

@testitem "Moments of tilts: when they do not exist, and near that" tags = [:moments, :tilting] begin
    using Distributions

    # A tilt on percentiles keeps the tails of its baseline: it has the moments the baseline has,
    # and the same conventions for the others as a Student-t in Distributions.jl.
    moments(nu) = (t = tilt(TDist(nu), 0.5 => 0.4); (mean(t), var(t), skewness(t), kurtosis(t)))
    m, v, s, k = moments(1.0)
    @test isnan(m) && isnan(v) && isnan(s) && isnan(k)
    m, v, s, k = moments(1.5)
    @test isfinite(m) && v == Inf && isnan(s) && isnan(k)
    m, v, s, k = moments(2.0)                                          # exactly at the edge
    @test isfinite(m) && v == Inf && isnan(s) && isnan(k)
    m, v, s, k = moments(2.5)
    @test isfinite(m) && isfinite(v) && isnan(s) && k == Inf
    m, v, s, k = moments(3.0)
    @test isfinite(v) && isnan(s) && k == Inf
    m, v, s, k = moments(4.0)
    @test isfinite(s) && k == Inf
    m, v, s, k = moments(4.5)
    @test isfinite(s) && isfinite(k)
    @test m > 0 && s > 0                                               # the median was moved up
    @test isnan(std(tilt(TDist(1.0), 0.5 => 0.4))) && std(tilt(TDist(2.0), 0.5 => 0.4)) == Inf

    # The same for a tilt on a bounded score. Its density is the Student-t's times 1.6 below zero
    # and 0.4 above, and the half-line integral of y against a Student-t with two degrees of
    # freedom is 1/√2.
    risk = tilt(TDist(2.0), (y -> y < 0) => 0.8)
    @test mean(risk) ≈ (0.4 - 1.6) / sqrt(2) rtol = 1e-9
    @test var(risk) == Inf && isnan(skewness(risk)) && isnan(kurtosis(risk))
    @test isnan(mean(tilt(TDist(1.0), (y -> y < 0) => 0.8)))

    # Close to the edge of existence most of a moment lies far out, part of it beyond the largest
    # outcome at which a density can be computed. An unchanged tilt has the baseline's moments.
    unchanged(d) = tilt(d, 0.5 => median(d))
    for nu in (2.5, 2.05, 2.001, 2.00001)
        @test var(unchanged(TDist(nu))) ≈ var(TDist(nu)) rtol = 1e-8
    end
    for nu in (4.5, 4.05, 4.001)
        @test kurtosis(unchanged(TDist(nu))) ≈ kurtosis(TDist(nu)) rtol = 1e-8
    end
    for nu in (1.5, 1.05, 1.0001), shape in (3.0, -0.5)
        skewed = SkewT(0.5, 1.3, shape, nu)
        @test mean(unchanged(skewed)) ≈ mean(skewed) rtol = 1e-8
    end
    # Closer still. The numerical test of a tail takes an index within 1e-6 of the order for the
    # order itself: the variance of a tilt that left a Student-t with 2.0000005 degrees of freedom
    # unchanged, 4,000,001, was Inf. A tilt on percentiles has the tail index of its baseline,
    # known for a Student-t and a skew-t, and with it the rate of decay far out; read off the
    # integrand, the rate lost digits, and the variance at 2 + 1e-10 was 1e-4 off.
    for nu in (2.0000005, 2 + 1e-10, 2 + 1e-14)
        @test var(unchanged(TDist(nu))) ≈ nu / (nu - 2) rtol = 1e-10
    end
    @test kurtosis(unchanged(TDist(4 + 1e-10))) ≈ kurtosis(TDist(4 + 1e-10)) rtol = 1e-10
    @test abs(skewness(unchanged(TDist(3 + 1e-10)))) < 1e-4
    @test abs(mean(unchanged(TDist(1 + 1e-10)))) < 1e-4
    skewed = SkewT(0.5, 1.3, 3.0, 2 + 1e-10)
    @test var(unchanged(skewed)) ≈ var(skewed) rtol = 1e-10
    @test isfinite(var(tilt(unchanged(TDist(2.0000005)), 0.15 => -2.0)))          # a tilt of a tilt
    # Moved, stretched or turned round, a Student-t keeps its index. Its affine wrapper fell
    # through to the numerical test: the variance of 2 * TDist(2.0000005), unchanged, was Inf.
    nu = 2.0000005
    for (d, v) in ((2.0 * TDist(nu), 4nu / (nu - 2)), (-2.0 * TDist(nu), 4nu / (nu - 2)),
                   (TDist(nu) + 1.0, nu / (nu - 2)), (3.0 * TDist(2 + 1e-10) - 1.0, 9 * var(TDist(2 + 1e-10))))
        @test var(unchanged(d)) ≈ v rtol = 1e-10
    end
    @test var(unchanged(2.0 * TDist(2.0))) == Inf && isnan(var(unchanged(2.0 * TDist(1.0))))
    @test var(unchanged(2.0 * skewed)) ≈ 4 * var(skewed) rtol = 1e-10
    # The degrees of freedom fitted to the December 2018 reference of the paper are 3.04: its
    # skewness exists, barely.
    reference = SkewT(2.457619817930039, 1.268711285269523, -0.3267317924441769, 3.0372454459858296)
    @test skewness(unchanged(reference)) ≈ skewness(reference) rtol = 1e-8
    @test kurtosis(unchanged(reference)) == kurtosis(reference) == Inf
end

@testitem "Moments of tilts: far from the origin, and on a large scale" tags = [:moments, :tilting] begin
    using Distributions

    unchanged(d) = tilt(d, 0.5 => median(d))
    # Far from the origin relative to the spread. The mean was the expected value of y itself,
    # with an error of the tolerance times the distance from 0: a mean 1.2e-4 off at 1e11 and a
    # skewness of 3.7e-4. It is now the median plus the expected distance from it. (At 1e12
    # numbers are 1.2e-4 apart and the density cannot be integrated to the tolerance: the
    # moments are refused.)
    # What is left is the spacing of the numbers near μ, 1.5e-5 at 1e11.
    for μ in (1e8, 1e11)
        far = unchanged(Normal(μ, 1.0))
        @test mean(far) - μ == 0
        @test abs(skewness(far)) < 1e-10
        @test var(far) ≈ 1 rtol = 1e-7
    end
    skewed = SkewT(1e8, 2.0, 3.0, 9.0)
    @test abs(mean(unchanged(skewed)) - mean(skewed)) <= 2 * eps(1e8)
    @test skewness(unchanged(skewed)) ≈ skewness(skewed) rtol = 1e-7
    # On a large scale: the tail beyond the cuts lay beyond 1e140, where it was skipped whole.
    # The mean of a skew-t with a scale of 1e135 and 1.5 degrees of freedom, unchanged, was
    # 2.6e-4 short. A Student-t or a skew-t computes its density in units of its own scale, and
    # its tail is now taken as far as it needs.
    for scale in (1e125, 1e135, 1e150)
        wide = SkewT(0.0, scale, 2.0, 1.5)
        @test mean(unchanged(wide)) ≈ mean(wide) rtol = 1e-12
        heavy = SkewT(0.0, scale, -1.0, 2.5)
        @test var(unchanged(heavy)) ≈ var(heavy) rtol = 1e-10
    end
    # For other baselines that tail is refused, not skipped.
    @test_throws "beyond 1.0e140" mean(tilt(Normal(0.0, 1e139), 0.5 => 1e138))
    # Taken out to e^30 widths whatever the width, the tail of a skew-t reached beyond the largest
    # number: on a scale of 1e300 the mean stopped with a DomainError, and on one of 1e295 it was
    # 2.7e-7 off. It now goes as far as numbers go, and what is left beyond is that of the power.
    for scale in (1e295, 1e300)
        wide = SkewT(0.0, scale, 2.0, 1.5)
        @test mean(unchanged(wide)) ≈ mean(wide) rtol = 1e-10
    end
    # A standardised moment is a ratio of two moments in units of the spread. In the units of the
    # outcome the fourth power of the distance overflowed where the kurtosis does not: on a scale
    # of 1e100 the skewness was computed and the kurtosis stopped with a DomainError.
    for scale in (1e100, 1e200)
        k10 = SkewT(0.0, scale, 2.0, 10.0)
        @test skewness(unchanged(k10)) ≈ skewness(k10) rtol = 1e-10
        @test kurtosis(unchanged(k10)) ≈ kurtosis(k10) rtol = 1e-10
    end
    @test var(unchanged(SkewT(0.0, 1e200, 2.0, 10.0))) == Inf                  # 1e400 and more
end

@testitem "Moments of tilts: an end of the support where the density is infinite" tags = [:moments, :tilting] begin
    using Distributions

    # A tilt on the median is a mixture of the two halves of its baseline cut at the target, with
    # probability one half each. For a beta, E[y^j | y < v] is the product of (a + i) / (a + b + i)
    # over i < j times I_v(a + j, b) / I_v(a, b), the distribution functions of betas; for a gamma
    # the same with (a + i) θ and gammas. Next to an end where the density is infinite,
    # quadrature in the outcome met the end itself: Beta(0.3, 0.3) stopped with a DomainError
    # (NaN), Beta(2, 0.3) and Gamma(0.3) + 1 missed the tolerance.
    function exact(a, b, v, factor, shifted)
        function part(j, lower)
            c = prod(factor(i) for i in 0:(j - 1))
            F, Fj = shifted(0), shifted(j)
            return lower ? c * cdf(Fj, v) / cdf(F, v) : c * ccdf(Fj, v) / ccdf(F, v)
        end
        m1, m2, m3, m4 = [(part(j, true) + part(j, false)) / 2 for j in 1:4]
        s2 = m2 - m1^2
        μ3 = m3 - 3m1 * m2 + 2m1^3
        μ4 = m4 - 4m1 * m3 + 6m1^2 * m2 - 3m1^4
        return m1, s2, μ3 / s2^1.5, μ4 / s2^2 - 3
    end
    beta(a, b, v) = exact(a, b, v, i -> (a + i) / (a + b + i), j -> Beta(a + j, b))
    gamma(a, θ, v) = exact(a, θ, v, i -> (a + i) * θ, j -> Gamma(a + j, θ))
    for (d, (m, s2, s, k)) in ((tilt(Beta(0.3, 0.3), 0.5 => 0.6), beta(0.3, 0.3, 0.6)),
                               (tilt(Beta(2.0, 0.3), 0.5 => 0.8), beta(2.0, 0.3, 0.8)),
                               (tilt(Beta(0.5, 0.5), 0.5 => 0.3), beta(0.5, 0.5, 0.3)),
                               (tilt(Beta(0.3, 2.0), 0.5 => 0.05), beta(0.3, 2.0, 0.05)),
                               (tilt(Gamma(0.3, 1.0), 0.5 => 0.5), gamma(0.3, 1.0, 0.5)))
        @test mean(d) ≈ m rtol = 1e-8
        @test var(d) ≈ s2 rtol = 1e-8
        @test skewness(d) ≈ s rtol = 1e-7
        @test kurtosis(d) ≈ k rtol = 1e-7
    end
    # Moved off 0, so that the end is not the origin.
    m, s2, _, _ = gamma(0.3, 1.0, 0.5)
    moved = tilt(Gamma(0.3, 1.0) + 1.0, 0.5 => 1.5)
    @test mean(moved) ≈ 1 + m rtol = 1e-8
    @test var(moved) ≈ s2 rtol = 1e-8
    # A tilt on a score: its mean is its target, to the tolerance of the tilt.
    @test mean(tilt(Beta(0.5, 0.5), identity => 0.6)) ≈ 0.6 atol = 1e-8
end

@testitem "Moments of tilts: tilts of tilts, mixtures, the synthesis" tags = [:moments, :tilting, :synthesis] begin
    using Distributions
    using QuadGK: quadgk

    # A tilt of a tilt, against a plain integral of its density between its jumps.
    base = SkewT(1.3, 1.146, 0.0, 50.0)
    inner = tilt(base, 0.5 => -0.35)
    outer = tilt(inner, [0.15, 0.85] => [-1.5, 2.2])
    direct(f) = quadgk(y -> f(y) * pdf(outer, y), -Inf, -1.5, -0.35, 2.2, Inf; rtol = 1e-11)[1]
    @test direct(y -> 1.0) ≈ 1 rtol = 1e-10
    @test mean(outer) ≈ direct(identity) rtol = 1e-9
    @test var(outer) ≈ direct(y -> (y - mean(outer))^2) rtol = 1e-9
    # A tilt on scores of a tilt on percentiles.
    mixed = tilt(inner, (y -> y > 2) => 0.3)
    @test mean(mixed) ≈ quadgk(y -> y * pdf(mixed, y), -Inf, -0.35, 2.0, Inf; rtol = 1e-11)[1] rtol = 1e-8

    # The synthesis is a mixture of tilts, and Distributions.jl computes the moments of a mixture
    # from those of its parts.
    tb = ScenarioSynthesis.Tealbook.dec2007
    reference = fit_skewt(tb.outlook_at_risk).distribution
    baseline = fit_skewt(tb.baseline; fixed = (dof = 50,)).distribution
    result = synthesize(reference, baseline, tb.scenarios)
    f = mixture(result)
    means = mean.(result.densities)
    @test all(isfinite, means)
    @test mean(f) ≈ sum(result.mode.weights .* means) rtol = 1e-12
    @test var(f) ≈ sum(result.mode.weights .* (var.(result.densities) .+ (means .- mean(f)) .^ 2)) rtol = 1e-12
    # Scenarios with a lower median have a lower mean, and the backstop is the widest.
    medians = median.(result.densities)
    @test sortperm(means[1:7]) == sortperm(medians[1:7])
    @test argmax(std.(result.densities)) == 8
    # The synthesis is wider than the baseline and still much narrower than the reference.
    @test std(baseline) < std(f) < std(reference)
end
