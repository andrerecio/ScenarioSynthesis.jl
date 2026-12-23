#! format: off
# Optimal synthesis weights: docs/method/methodology.md §4.

@testsnippet WeightsSetup begin
    using Distributions
    using LinearAlgebra
    using StableRNGs

    # A design with n nodes and K components of varied shape, some with no mass on part of the
    # nodes. The reference has mass everywhere.
    function random_design(rng, n, K)
        β = rand(rng, n) .^ rand(rng, 1:3)
        β ./= sum(β)
        columns = map(1:K) do _
            c = rand(rng, n) .^ rand(rng, 1:6) .* (rand(rng, n) .< rand(rng, [1.0, 0.7, 0.3]))
            c ./ sum(c)
        end
        return EvaluationDesign(1:n, β, reduce(hcat, columns))
    end

    # Vectors compared element by element. (`isapprox` takes the Euclidean norm of the
    # difference, and on Julia 1.13 ignores its `norm` keyword for it.)
    within(a, b, tol) = size(a) == size(b) && all(abs.(a .- b) .<= tol)

    # Objective (4.2) from the public functions.
    objective(design, α, ε) = log(emr(design, α)) + (ε > 0 ? ε * sum(log, α) : 0.0)

    # First-order conditions of (4.2)–(4.3), computed independently of the solver (methodology
    # §4.5): the gradient equals the multiplier ν for a free weight, is below it for a weight at
    # zero and above it for a weight held at the baseline's; the excess of the latter is what the
    # baseline's own gradient falls short by. `worst` is the largest violation, `zero` the largest
    # for a weight at zero (the solver tries to release one beyond 1e-9, and leaves it at zero
    # where none of its moves gains measurably: the sharp bend below, a component with mass only
    # where the reference has almost none, near copies that only move two at a time; implementation
    # §4.5), `identity` the error in ν = Σ α_j g_j + K ε.
    function first_order(design, r)
        β, M, α = design.β, design.M, r.weights
        F = M * α
        gπ = M' * ((β ./ (β .+ F)) .^ 2) ./ sum(β .* F ./ (β .+ F))
        g = r.epsilon > 0 ? gπ .+ r.epsilon ./ α : gπ
        ν, b, K = r.multiplier, r.baseline, length(α)
        worst = excess = atzero = 0.0
        for j in 1:K
            if r.modal_baseline && j == b
                continue
            elseif α[j] == 0
                atzero = max(atzero, g[j] - ν)
            elseif r.modal_baseline && α[j] == α[b]
                worst = max(worst, ν - g[j])
                excess += g[j] - ν
            else
                worst = max(worst, abs(g[j] - ν))
            end
        end
        r.modal_baseline && (worst = max(worst, abs(g[b] - ν + excess)))
        return (; worst = max(worst, atzero), zero = atzero,
                identity = abs(ν - (dot(α, gπ) + K * r.epsilon)))
    end

    # A reference that is a mixture of K random components with known weights, and one more
    # component, a near copy of one of them (relative perturbation η), in a random position. The
    # maximum-likelihood weights are those of the mixture, with the copy at zero. Also returns
    # which component the copy is a copy of.
    function twin_design(rng, n, K, η)
        columns = map(1:K) do _
            c = rand(rng, n) .^ rand(rng, 1:6) .+ 1e-3
            c ./ sum(c)
        end
        truth = rand(rng, K) .+ 0.1
        truth ./= sum(truth)
        β = reduce(hcat, columns) * truth
        source = rand(rng, 1:K)
        twin = columns[source] .* (1 .+ η .* randn(rng, n))
        twin = max.(twin, 0) ./ sum(max.(twin, 0))
        p = rand(rng, 1:(K + 1))
        M = reduce(hcat, [columns[1:(p - 1)]; [twin]; columns[p:end]])
        return EvaluationDesign(1:n, β, M), [truth[1:(p - 1)]; 0.0; truth[p:end]],
               source < p ? source : source + 1
    end

    # A design after those of the review that found the cases above: two to seven random
    # components and one to three near copies (relative perturbation 1e-2 to 1e-8, of copies too),
    # in random order. The reference is a mixture of the components, one of which is left out in
    # three designs in ten, and the mixture is distorted at random in three in ten. (Only calls
    # whose stream StableRNG keeps from one Julia version to the next.)
    function copies_design(rng)
        n = 100 * rand(rng, 1:4)
        K = rand(rng, 2:7)
        columns = map(1:K) do _
            c = rand(rng, n) .^ rand(rng, 1:6) .+ 1e-3
            c ./ sum(c)
        end
        truth = rand(rng, K) .+ 0.05
        rand(rng) < 0.3 && (truth[rand(rng, 1:K)] = 0.0)
        truth ./= sum(truth)
        β = reduce(hcat, columns) * truth
        if rand(rng) < 0.3
            β .*= 1 .+ 0.3 .* rand(rng, n)
            β ./= sum(β)
        end
        for _ in 1:rand(rng, 1:3)
            source = columns[rand(rng, 1:length(columns))]
            η = 10.0^(-rand(rng, 2:7) - rand(rng))
            twin = max.(source .* (1 .+ η .* randn(rng, n)), 0)
            push!(columns, twin ./ sum(twin))
        end
        for i in length(columns):-1:2
            j = rand(rng, 1:i)
            columns[i], columns[j] = columns[j], columns[i]
        end
        return EvaluationDesign(1:n, β, reduce(hcat, columns))
    end
end

@testitem "Weights: a reference that is a mixture of the components" tags = [:weights] setup = [WeightsSetup] begin
    components = [Normal(-1, 1), Normal(2, 0.7), TDist(4), Normal(0.5, 2)]
    truth = [0.2, 0.5, 0.3, 0.0]
    reference = MixtureModel(components[1:3], truth[1:3])
    design = discretize(reference, components)

    # Maximum likelihood recovers the mixing weights, with an exact zero on the component that
    # is not in the reference.
    mle = synthesis_weights(design; epsilon = 0, modal_baseline = false)
    @test mle isa SynthesisWeights{Float64}
    @test mle.converged && mle.unique
    @test within(mle.weights, truth, 1e-9)
    @test mle.weights[4] == 0 && mle.zero == [false, false, false, true]
    @test sum(mle.weights) ≈ 1 atol = 1e-14
    @test mle.emr ≈ 0.5 atol = 1e-9
    @test mle.ess ≈ 1 atol = 1e-9
    @test mle.emr == emr(design, mle.weights) && mle.ess == ess(design, mle.weights)
    @test mle.epsilon == 0 && !mle.modal_baseline && !any(mle.tied)

    # The constraint is slack when the baseline is the component with the largest weight.
    slack = synthesis_weights(design; epsilon = 0, baseline = 2)
    @test within(slack.weights, truth, 1e-9)
    @test !any(slack.tied) && slack.baseline == 2 && slack.modal_baseline

    # It binds when the baseline is another one: exact ties, and a worse fit.
    bound = synthesis_weights(design; epsilon = 0)
    @test bound.converged
    @test bound.tied == [false, true, false, false]
    @test bound.weights[2] == bound.weights[1]
    @test all(bound.weights .<= bound.weights[1])
    @test bound.emr < mle.emr

    # The prior keeps every weight off zero and moves the others little ...
    mode = synthesis_weights(design; modal_baseline = false)
    @test mode.epsilon == default_epsilon(4) == 0.005 / 4
    @test all(>(0), mode.weights) && !any(mode.zero)
    @test within(mode.weights, truth, 0.07)
    @test mode.emr < mle.emr
    # ... the more so the weaker it is, and a strong one gives equal weights.
    weak = synthesis_weights(design; epsilon = 1e-8, modal_baseline = false)
    @test weak.converged
    # (The component left out has a zero multiplier here, so its weight shrinks like the square
    # root of epsilon rather than like epsilon.)
    @test within(weak.weights, truth, 1e-3)
    @test 0 < weak.weights[4] < 1e-3
    strong = synthesis_weights(design; epsilon = 1e4, modal_baseline = false)
    @test within(strong.weights, fill(0.25, 4), 1e-4)
end

@testitem "Weights: first-order conditions on random designs" tags = [:weights] setup = [WeightsSetup] begin
    rng = StableRNG(20250505)
    for trial in 1:150
        K = rand(rng, 1:12)
        design = random_design(rng, 300, K)
        for ε in (0.0, default_epsilon(K), 1e-9, 0.1), modal in (true, false)
            r = synthesis_weights(design; epsilon = ε, modal_baseline = modal, baseline = rand(rng, 1:K))
            α, b = r.weights, r.baseline
            check = first_order(design, r)
            @test r.converged && r.iterations <= 100
            @test sum(α) ≈ 1 atol = 1e-12
            @test all(>=(0), α)
            @test !modal || all(α .<= α[b])
            @test check.worst < 1e-7
            @test check.zero <= 1e-9                    # the solver's own tolerance for a release
            @test check.identity < 1e-7
            @test r.residual < 1e-8
            # Flags agree with the weights: ties and zeros are exact.
            @test r.zero == (α .== 0)
            @test all(j -> α[j] == α[b], findall(r.tied))
            # The floor (4.8) on posterior-mode weights.
            @test ε == 0 || minimum(α) >= ε / (1 + K * ε) * (1 - 1e-9)
        end
    end
end

@testitem "Weights: brute force on small problems" tags = [:weights] setup = [WeightsSetup] begin
    rng = StableRNG(7)
    step = 0.0025
    for trial in 1:6
        # Two components: a line search.
        two = random_design(rng, 200, 2)
        # Three components: a grid on the simplex.
        three = random_design(rng, 200, 3)
        for ε in (0.0, default_epsilon(3), 0.05), modal in (true, false)
            for (design, grid) in ((two, [[a, 1 - a] for a in 0:(step / 10):1]),
                                   (three, [[a, c, 1 - a - c] for a in 0:step:1 for c in 0:step:(1 - a)]))
                feasible = filter(α -> (ε == 0 || all(>(0), α)) && (!modal || all(α .<= α[1])), grid)
                r = synthesis_weights(design; epsilon = ε, modal_baseline = modal)
                best = argmax(α -> objective(design, α, ε), feasible)
                @test objective(design, r.weights, ε) >= objective(design, best, ε) - 1e-12
                @test within(r.weights, best, (ε == 0.05 ? 2 : 6) * step)
            end
        end
    end
end

@testitem "Weights: derivatives of the objective" tags = [:weights] setup = [WeightsSetup] begin
    S = ScenarioSynthesis
    rng = StableRNG(11)
    design = random_design(rng, 400, 5)
    β, M = design.β, design.M
    α = rand(rng, 5) .+ 0.1
    α ./= sum(α)

    g, H = zeros(5), zeros(5, 5)
    π = S._emr_derivatives!(g, H, β, M, α)
    @test π ≈ emr(design, α) rtol = 1e-14
    @test H == H'
    @test maximum(eigvals(Symmetric(H))) < 0                    # the EMR is strictly concave
    h = 1e-6
    unit(j) = [k == j ? 1.0 : 0.0 for k in 1:5]
    value(a) = S._emr(β, M, a)
    function gradient(a)
        out, scratch = zeros(5), zeros(5, 5)
        S._emr_derivatives!(out, scratch, β, M, a)
        return out
    end
    for j in 1:5
        @test g[j] ≈ (value(α .+ h .* unit(j)) - value(α .- h .* unit(j))) / 2h rtol = 1e-8
        @test H[:, j] ≈ (gradient(α .+ h .* unit(j)) .- gradient(α .- h .* unit(j))) ./ 2h rtol = 1e-7
    end

    # The objective (4.2) and its derivatives (4.7).
    ε = 0.01
    gλ, Hλ = copy(g), copy(H)
    S._objective_derivatives!(gλ, Hλ, π, α, ε)
    λ(a) = S._objective(β, M, a, ε)
    @test λ(α) ≈ objective(design, α, ε) rtol = 1e-14
    for j in 1:5
        @test gλ[j] ≈ (λ(α .+ h .* unit(j)) - λ(α .- h .* unit(j))) / 2h rtol = 1e-7
    end
    @test Hλ ≈ H ./ π .- (g ./ π) * (g ./ π)' .- ε .* Diagonal(α .^ -2) rtol = 1e-13
    @test maximum(eigvals(Symmetric(Hλ))) < 0

    # Nodes without reference mass contribute nothing.
    gap = EvaluationDesign(1:3, [0.5, 0.5, 0.0], [0.25 0.5; 0.25 0.5; 0.5 0.0])
    g2, H2 = zeros(2), zeros(2, 2)
    @test S._emr_derivatives!(g2, H2, gap.β, gap.M, [0.5, 0.5]) ≈ emr(gap, [0.5, 0.5])
    @test all(isfinite, g2) && all(isfinite, H2)
end

@testitem "Weights: rounded optimiser weights pass concordance checks" tags = [:weights] begin
    using StableRNGs

    for T in (Float16, Float32)
        d = EvaluationDesign([1], T[1], ones(T, 1, 10))
        s = synthesis_weights(d)
        @test s.weights ≈ fill(T(0.1), 10)
        @test emr(d, s.weights) === s.emr
        @test ess(d, s.weights) === s.ess
        @test_throws ArgumentError emr(d, fill(T(0.101), 10))
        @test_throws ArgumentError ess(d, fill(T(0.099), 10))
    end
    # Weights normalised in a low precision add to one up to half a unit in its last place for
    # each of them. Half a unit in all was allowed: one vector in four of ten weights was refused.
    rng = StableRNG(5)
    for T in (Float16, Float32), K in (10, 40)
        d = EvaluationDesign([1], T[1], ones(T, 1, K))
        normalised = [(w = rand(rng, T, K); w ./ sum(w)) for _ in 1:500]
        @test all(w -> emr(d, w) ≈ 0.5, normalised)
        @test any(w -> abs(sum(Float64, w) - 1) > eps(T) / 2, normalised)
    end
end

@testitem "Weights: a reference that underflows in a tail" tags = [:weights] setup = [WeightsSetup] begin
    using Logging
    S = ScenarioSynthesis

    # A component 38 standard deviations out: there the reference's masses are subnormal, and so
    # is β_i + F_i, where 2 β_i² / (β_i + F_i)³ alone overflows.
    design = discretize(Normal(0, 1), [Normal(0.3, 1), Normal(-0.5, 1), Normal(38, 1)])
    @test count(b -> 0 < b < floatmin(Float64), design.β) >= 5
    α = [0.6, 0.4, 0.0]
    g, H = zeros(3), zeros(3, 3)
    S._emr_derivatives!(g, H, design.β, design.M, α)
    @test all(isfinite, g)
    # The rows of the two components in the mixture are finite, and agree with the same sums
    # (8.3) in BigFloat, where nothing overflows. (The curvature of the third at zero is itself
    # beyond 1e305.)
    @test all(isfinite, H[1:2, :])
    exact = let keep = design.β .> 0, β = big.(design.β[keep]), M = big.(design.M[keep, :])
        s = β .+ M * big.(α)
        [-2 * sum(β .^ 2 .* M[:, j] .* M[:, k] ./ s .^ 3) for j in 1:2, k in 1:3]
    end
    @test all(abs.(H[1:2, :] .- exact) .<= 1e-5 .* abs.(exact))
    # The weights: the third component gets none, and the other two the optimum found by a
    # golden-section search on the line between them.
    mle = with_logger(NullLogger()) do
        synthesis_weights(design; epsilon = 0)
    end
    @test mle.converged
    @test within(mle.weights, [0.641061, 0.358939, 0.0], 1e-6)
    @test mle.zero == [false, false, true]
    mode = synthesis_weights(design)
    @test mode.converged
    @test all(>(0), mode.weights)

    # Every baseline, at other distances on either side. Far out, the third component's curvature
    # is about 1e-211, and the Newton direction lost its step to rounding: two terms near 1e86
    # whose difference had the wrong sign. A step of 1e-69 then counted as too short to measure,
    # was taken on trust, and snapped the third weight to the baseline's (at -34, 36 and 40
    # standard deviations with the constraint on: converged = false). With the constraint, a
    # baseline of the second component is tied with the first, and one of the third, which adds
    # nothing, holds a third of the weight, as do the other two.
    for distance in (34.0, 36.0, 40.0, 42.0, 45.0), side in (1, -1)
        distant = discretize(Normal(0, 1), [Normal(0.3, 1), Normal(-0.5, 1), Normal(side * distance, 1)])
        for base in 1:3, modal in (true, false)
            w = with_logger(NullLogger()) do
                synthesis_weights(distant; epsilon = 0, modal_baseline = modal, baseline = base)
            end
            optimum = !modal || base == 1 ? [0.641061, 0.358939, 0.0] :
                      base == 2 ? [0.5, 0.5, 0.0] : fill(1 / 3, 3)
            @test w.converged
            @test within(w.weights, optimum, 1e-6)
        end
    end

    # A far component and a near copy of it (1e-6 apart in location and scale): the first Newton
    # step sends both to zero at once. Only the one that stopped the step was counted at zero; the
    # other, held there but free, has an unbounded curvature at zero, and the Newton direction,
    # the multiplier and the residual were NaN for the rest of the search (converged = false,
    # residual NaN).
    mixed = MixtureModel([Normal(0.3, 1), Normal(-0.5, 1)], [0.6, 0.4])
    for side in (1, -1)
        pair = with_logger(NullLogger()) do
            discretize(mixed, [Normal(0.3, 1), Normal(-0.5, 1), Normal(side * 42.0, 1),
                               Normal(side * 42.0 + 1e-6, 1 - 1e-6)])
        end
        for (modal, base) in ((true, 1), (true, 2), (false, 1))
            w = synthesis_weights(pair; epsilon = 0, modal_baseline = modal, baseline = base)
            @test w.converged
            @test isfinite(w.residual)
            @test within(w.weights, modal && base == 2 ? [0.5, 0.5, 0.0, 0.0] : [0.6, 0.4, 0.0, 0.0], 1e-9)
            @test w.zero == [false, false, true, true]
        end
    end

    # Two near copies far out, both at zero with an unbounded curvature there, made the gain
    # predicted for releasing a tie NaN (infinity times their zero step), so a tie was kept that
    # costs 7.7e-11 in log π. The baseline is component 6, a near copy of the fifth (1.2e-7
    # apart in L1); the fifth was tied with it. The posterior mode with epsilon = 1e-15 is a
    # feasible point, and its log π a lower bound on the optimum. (A prior that weak cannot split
    # the weight of the fifth and the sixth, and the search says that it is not unique.)
    copies = with_logger(NullLogger()) do
        discretize(mixed, [Normal(-0.5, 1), Normal(-0.4999165571473465, 0.999914482277993),
                           Normal(-40.66135202371547, 1.0002545713471647), Normal(-40.66133272695728, 1.0),
                           Normal(0.3, 1.0), Normal(0.29999999359902085, 0.9999998781438534)])
    end
    untied = with_logger(() -> synthesis_weights(copies; epsilon = 0, baseline = 6), NullLogger())
    lower = with_logger(() -> synthesis_weights(copies; epsilon = 1e-15, baseline = 6), NullLogger())
    @test untied.converged
    @test log(untied.emr) >= log(lower.emr) - 1e-12

    # One node where the reference and every component have subnormal mass changes nothing.
    rng = StableRNG(41)
    plain = random_design(rng, 200, 3)
    tail = EvaluationDesign(1:201, [plain.β; 1e-310], [plain.M; [0.0 1e-310 3e-310]])
    for ε in (0.0, default_epsilon(3)), modal in (true, false)
        a = synthesis_weights(plain; epsilon = ε, modal_baseline = modal)
        b = with_logger(NullLogger()) do
            synthesis_weights(tail; epsilon = ε, modal_baseline = modal)
        end
        @test b.converged
        @test within(b.weights, a.weights, 1e-12)
    end
end

@testitem "Weights: duplicated and useless components" tags = [:weights] setup = [WeightsSetup] begin
    using Logging

    components = [Normal(-1, 1), Normal(2, 0.7), TDist(4), Normal(2, 0.7)]     # 2 and 4 are the same
    reference = MixtureModel(components[1:3], [0.2, 0.5, 0.3])
    design = discretize(reference, components)

    # Maximum likelihood: only the sum of the two weights is determined, and the result says so.
    mle = @test_logs (:warn, r"linearly dependent") synthesis_weights(design; epsilon = 0, modal_baseline = false)
    @test mle.converged && !mle.unique
    @test mle.weights[2] + mle.weights[4] ≈ 0.5 atol = 1e-9
    @test within(mle.weights[[1, 3]], [0.2, 0.3], 1e-9)
    @test mle.emr ≈ 0.5 atol = 1e-9
    @test occursin("not unique", sprint(show, MIME"text/plain"(), mle))

    # With the prior the two get the same weight, and the solution is unique.
    mode = synthesis_weights(design; modal_baseline = false)
    @test mode.converged && mode.unique
    @test mode.weights[2] ≈ mode.weights[4] rtol = 1e-9

    # Linearly dependent components, one of them at zero with a zero multiplier: mixtures of two
    # uniforms with weights 0.1, 0.2 and 0.9 on the first, against a reference with 0.11. The
    # weights [0.9, 0.1, 0] and [0.9875, 0, 0.0125] reproduce the reference, and so does every
    # point between them. The result called the first unique: the test looked at the final face
    # only, which leaves out the components at zero.
    halves(t) = MixtureModel([Uniform(0, 1), Uniform(1, 2)], [t, 1 - t])
    for modal in (true, false), order in ([0.2, 0.9], [0.9, 0.2])
        dependent = discretize(halves(0.11), halves.([0.1; order]))
        found = @test_logs (:warn, r"linearly dependent") synthesis_weights(dependent; epsilon = 0, modal_baseline = modal)
        @test found.converged && !found.unique
        @test found.emr ≈ 0.5 atol = 1e-12
        @test emr(dependent, [0.9875; order == [0.2, 0.9] ? [0.0, 0.0125] : [0.0125, 0.0]]) ≈ 0.5 atol = 1e-12
        @test synthesis_weights(dependent; modal_baseline = modal).unique
    end
    # Dependent components can have unique weights: a reference at an end of that segment.
    vertex = discretize(halves(0.1), halves.([0.1, 0.2, 0.9]))
    at_end = @test_logs synthesis_weights(vertex; epsilon = 0)
    @test at_end.unique && within(at_end.weights, [1.0, 0.0, 0.0], 1e-9)
    # Rounded to a lower precision, the masses are dependent only to their rounding. With the
    # tolerances of the search, a multiplier of 3.3e-8 at zero in Float32 called the weights
    # unique, and in Float16 a curvature of 7.6e-8 along the segment of optima.
    segment = discretize(halves(0.11), halves.([0.1, 0.2, 0.9]))
    for T in (Float16, Float32), modal in (true, false)
        rounded = EvaluationDesign(segment.nodes, T.(segment.β), T.(segment.M))
        rounded_mle = @test_logs (:warn, r"linearly dependent") synthesis_weights(rounded; epsilon = 0,
                                                                                   modal_baseline = modal)
        @test rounded_mle.converged && !rounded_mle.unique
        @test synthesis_weights(rounded; modal_baseline = modal).unique
    end
    # Many copies at zero: ten pairs, 21 components, where the baseline alone reproduces the
    # reference and every other component takes mass from the last node. The weights are unique.
    # The test tried the edges of the cone of allowed steps one by one, 167,960 of them, and
    # beyond 10⁵ answered without looking that they were not. So too seven triplets, 22
    # components. A copy of the baseline more can take weight from it, and then they are not.
    for (groups, per) in ((10, 2), (7, 3))
        n = groups + 6
        flat = fill(1 / n, n)
        M = repeat(flat, 1, groups * per + 1)
        for g in 1:groups, k in (per * (g - 1) + 2):(per * g + 1)
            M[g, k] += 1 / (2n)
            M[end, k] -= 1 / (2n)
        end
        fit = @test_logs synthesis_weights(EvaluationDesign(1:n, flat, M); epsilon = 0)
        @test fit.converged && fit.unique
        @test fit.weights[1] == 1
        @test fit.emr ≈ 0.5 atol = 1e-15
        copied = @test_logs (:warn, r"linearly dependent") synthesis_weights(EvaluationDesign(1:n, flat, hcat(M, flat));
                                                                             epsilon = 0)
        @test copied.converged && !copied.unique
    end
    # The test for a step of the allowed signs, on its own. A ray held by two opposite rows is a
    # step whichever way rounding tips them, an orthant holds one, and rows that close every way
    # out of the origin leave none.
    has_direction = ScenarioSynthesis._has_direction
    @test all(δ -> has_direction([1.0 0.0; -1.0 δ; 0.0 1.0]), (-1e-16, 0.0, 1e-16))
    @test has_direction([1.0 0.0; 0.0 1.0])
    @test !has_direction([1.0 0.0; 0.0 1.0; -1.0 -1.0])
    @test !has_direction([1.0 0.0; -1.0 0.0; 0.0 1.0; 0.0 -1.0])

    # A component that puts no mass on the nodes is given none, and adds nothing.
    rng = StableRNG(3)
    full = random_design(rng, 100, 3)
    padded = EvaluationDesign(1:100, full.β, hcat(full.M, zeros(100)))
    with_logger(NullLogger()) do
        a = synthesis_weights(full; epsilon = 0, modal_baseline = false)
        b = synthesis_weights(padded; epsilon = 0, modal_baseline = false)
        @test b.converged
        @test b.weights[4] == 0 && b.zero[4]
        @test within(b.weights[1:3], a.weights, 1e-9)
    end

    # One component: nothing to choose.
    single = synthesis_weights(discretize(Normal(), (Normal(1, 1),)))
    @test single.weights == [1.0] && single.converged
    @test single.emr ≈ emr(Normal(), Normal(1, 1)) atol = 1e-12

    # Where the reference has almost no mass, the EMR bends so sharply at zero that the best
    # weight is positive but far below anything measurable. The search must settle on zero rather
    # than chase it: the first-order condition at zero is violated by 0.3 here.
    δ = 1e-15
    bend = EvaluationDesign(1:3, [0.5 - δ / 2, 0.5 - δ / 2, δ], [0.5 0.4; 0.5 0.4; 0.0 0.2])
    sharp = synthesis_weights(bend; epsilon = 0, modal_baseline = false)
    @test sharp.converged && sharp.iterations < 50
    @test within(sharp.weights, [1.0, 0.0], 1e-9)
    @test all(a -> emr(bend, [1 - a, a]) <= sharp.emr + 1e-15, 10.0 .^ (-16:-1))
end

@testitem "Weights: near copies of a component" tags = [:weights] setup = [WeightsSetup] begin
    # The reference has weight on Normal(1 + gap, 1), and Normal(1, 1) is next to it: the weight
    # must not end on the wrong one of the two, whichever comes first. Left there, the copy at
    # zero has a multiplier of 5e-8 with a gap of 1e-3: moving weight to it from every component
    # gains 3e-15, too little to be measured, and from its twin alone 1.7e-9. With a gap of 1e-4
    # the multiplier, 5e-10, is within the solver's tolerance, and only the gain predicted along
    # the twin (1.7e-11) shows that the copy is the wrong one.
    for gap in (1e-3, 1e-4), swap in (false, true), modal in (false, true)
        twins = swap ? [Normal(1, 1), Normal(1 + gap, 1)] : [Normal(1 + gap, 1), Normal(1, 1)]
        reference = MixtureModel([Normal(0, 1), Normal(1 + gap, 1), TDist(5)], [0.5, 0.3, 0.2])
        design = discretize(reference, [Normal(0, 1); twins; TDist(5)])
        truth = swap ? [0.5, 0.0, 0.3, 0.2] : [0.5, 0.3, 0.0, 0.2]
        r = synthesis_weights(design; epsilon = 0, modal_baseline = modal)
        @test r.converged && r.unique
        @test within(r.weights, truth, 1e-9)
        @test r.zero == (truth .== 0)
    end

    # Random designs whose reference is a mixture of all the components but one, a near copy of
    # one of the others. The mixture's own weights give the EMR 0.5, and do better than the result
    # by no more than 1e-12 in log π. A near copy of the baseline that held weight while the
    # baseline was tied did worse by up to 8e-12 (at η = 1e-4 and 1e-5, in 5 of these 160 designs
    # with the constraint), until the solver could release a tie, or move weight from one
    # component to another, where the multipliers are within the tolerance but the move gains
    # measurably.
    rng = StableRNG(1729)
    for η in (1e-2, 1e-3, 1e-4, 1e-5), trial in 1:40
        K = rand(rng, 2:8)
        design, truth, source = twin_design(rng, 200, K, η)
        for modal in (false, true)
            base = argmax(truth)
            r = synthesis_weights(design; epsilon = 0, modal_baseline = modal, baseline = base)
            loss = log(emr(design, truth)) - log(r.emr)
            @test r.converged
            @test first_order(design, r).zero <= 1e-9
            @test loss <= 1e-12
            # The weights are the mixture's where the objective tells them apart. At η = 1e-5 it
            # often cannot: a copy can hold 0.06 of the weight at a cost of 1.3e-13, below what can
            # be measured (1.7e-13). At 1e-4 one design has a near copy of the baseline holding
            # 0.006 while the baseline is tied, at a cost of 1.3e-13: no move gains measurably.
            unmeasured = η < 1e-4 || (modal && source == base && any(r.tied) && loss < 1.7e-13)
            unmeasured || @test within(r.weights, truth, 1e-6)
        end
    end
end

@testitem "Weights: a near copy more does not lower the optimum" tags = [:weights] setup = [WeightsSetup] begin
    using Logging
    # A component added can only raise the optimum. Designs with up to three near copies, of
    # copies too, for every baseline with the constraint and once without it: the result is at
    # least that of the same design without one of its near copies, to 1e-12 in log π. Before the
    # last moves of the solver (a tie released, or weight moved from one component to another,
    # where the objective is so flat that every multiplier is within the tolerance), 7 of these
    # 150 designs fell short by up to 5.7e-11, and 3 ran to the limit of iterations, a release
    # refused and tried again every sixty steps.
    quiet(f) = with_logger(f, NullLogger())
    for seed in 1:150
        design = copies_design(StableRNG(seed))
        β, M = design.β, design.M
        K = size(M, 2)
        copies = filter(c -> any(k -> k != c && sum(abs, M[:, k] .- M[:, c]) < 1e-2, 1:K), 1:K)
        for (modal, base) in [[(true, j) for j in 1:K]; (false, 1)]
            full = quiet(() -> synthesis_weights(design; epsilon = 0, modal_baseline = modal, baseline = base))
            @test full.converged
            for c in copies
                (modal && c == base) && continue
                keep = filter(!=(c), 1:K)
                fewer = EvaluationDesign(1:length(β), β, M[:, keep])
                sub = quiet(() -> synthesis_weights(fewer; epsilon = 0, modal_baseline = modal,
                                                    baseline = modal ? findfirst(==(base), keep) : 1))
                @test log(full.emr) >= log(sub.emr) - 1e-12
            end
        end
    end
end

@testitem "Weights: arguments and display" tags = [:weights] setup = [WeightsSetup] begin
    design = random_design(StableRNG(5), 100, 4)

    @test default_epsilon(8) == 0.005 / 8
    @test default_epsilon(design) == 0.005 / 4
    @test_throws ArgumentError default_epsilon(0)
    @test_throws ArgumentError synthesis_weights(design; epsilon = -0.1)
    @test_throws ArgumentError synthesis_weights(design; epsilon = NaN)
    @test_throws ArgumentError synthesis_weights(design; epsilon = Inf)
    # Weights of the order of epsilon must square: with 1e-300 the smallest one shrank a
    # hundredfold a step until its square underflowed, and the search ended with a NaN residual
    # and the other weights wrong. 1e-150 is the smallest accepted, and it converges.
    @test_throws "epsilon = 0 for the maximum-likelihood" synthesis_weights(design; epsilon = 1e-300)
    @test_throws ArgumentError synthesis_weights(design; epsilon = 9e-151)
    @test synthesis_weights(design; epsilon = 1e-150).converged
    @test_throws ArgumentError synthesize(Normal(), Normal(0.2, 1.1), [Scenario("a", Normal(0.9, 0.8))];
                                          backstop = false, epsilon = 1e-200)
    # A design in a lower precision is solved in Float64 and its weights rounded back, where those
    # the prior keeps positive, at least epsilon / (1 + K epsilon), must not round to 0. A Float32
    # design with epsilon = 1e-50 had a weight of 0, not marked as zero, and an epsilon of 0.
    for (T, least) in ((Float32, 1e-44), (Float16, 1e-6))
        lone = EvaluationDesign([0.0, 1.0], T[0.5, 0.5], T[0.5 0.0; 0.5 0.0])
        @test_throws "told from zero in $T" synthesis_weights(lone; epsilon = least / 10)
        w = synthesis_weights(lone; epsilon = least)
        @test w.epsilon > 0 && w.weights[2] > 0
    end
    @test_throws ArgumentError synthesis_weights(design; baseline = 0)
    @test_throws ArgumentError synthesis_weights(design; baseline = 5)
    @test_throws ArgumentError synthesis_weights(design; maxiter = 0)

    # No overlap with the reference at all.
    @test_throws ArgumentError synthesis_weights(EvaluationDesign(1:2, [1.0, 0.0], reshape([0.0, 1.0], 2, 1)))

    # Too few iterations: a warning, and the result says so.
    short = @test_logs (:warn, r"did not converge") synthesis_weights(design; maxiter = 1)
    @test !short.converged && short.iterations == 1
    @test sum(short.weights) ≈ 1
    @test occursin("NOT converged", sprint(show, MIME"text/plain"(), short))

    r = synthesis_weights(design; baseline = 2)
    @test occursin("SynthesisWeights(", sprint(show, r))
    text = sprint(show, MIME"text/plain"(), r)
    @test occursin("4 components", text) && occursin("posterior mode", text)
    @test occursin("baseline: component 2", text) && occursin("converged in", text)
    @test occursin("maximum likelihood", sprint(show, MIME"text/plain"(), synthesis_weights(design; epsilon = 0)))

    # Integer epsilon, and the baseline in any position.
    @test synthesis_weights(design; epsilon = 0).weights == synthesis_weights(design; epsilon = 0.0).weights
    last = synthesis_weights(design; baseline = 4)
    @test all(last.weights .<= last.weights[4])

    # A design in Float32 is solved in Float64 and the weights rounded back. In Float32 the
    # search ran to `maxiter` (its tests are below what a Float32 resolves), with weights up to
    # 4e-4 off; without the modal constraint it then stopped on a MethodError (a step in Float64).
    exact = discretize(Normal(), [Normal(0.2, 1.1), Normal(0.9, 0.8), Normal(-0.7, 1.3)])
    single = EvaluationDesign(Float32.(exact.nodes), Float32.(exact.β), Float32.(exact.M))
    for modal in (true, false), ε in (0.0, default_epsilon(3))
        w = @test_logs synthesis_weights(single; epsilon = ε, modal_baseline = modal)
        @test w isa SynthesisWeights{Float32}
        @test w.converged
        @test maximum(abs, w.weights .- synthesis_weights(exact; epsilon = ε, modal_baseline = modal).weights) < 1e-6
    end
end
