#! format: off
# The Bayesian vector autoregression of Giannone, Lenza and Primiceri (2015): docs/method/bvar.md.
# Everything here is on simulated data; the comparison with the authors' results needs data that
# are not in the repository (bvar §12).

@testsnippet BVARSetup begin
    using Distributions
    using LinearAlgebra
    using StableRNGs

    within(a, b, tol) = size(a) == size(b) && all(abs.(a .- b) .<= tol)

    # Three variables, two lags, away from zero so that the artificial observations matter.
    function simulate_var(rng, T)
        A1 = [0.6 0.1 0.0; 0.0 0.5 0.1; 0.1 0.0 0.7]
        A2 = 0.2 * Matrix{Float64}(I, 3, 3)
        c = [1.0, 0.5, -0.3]
        L = cholesky([1.0 0.3 0.1; 0.3 0.5 0.0; 0.1 0.0 0.8]).L
        y = fill(5.0, T + 50, 3)
        for t in 3:(T + 50)
            y[t, :] = c + A1 * y[t - 1, :] + A2 * y[t - 2, :] + L * randn(rng, 3)
        end
        return y[51:end, :]
    end
    DATA = simulate_var(StableRNG(1), 120)

    model(; sum_of_coefficients = true, single_unit_root = true, estimate_psi = true, estimate_alpha = true,
          hyperpriors = true, stationary = Int[], constant_variance = 50.0) =
        ScenarioSynthesis._bvar_model(DATA; lags = 2, sum_of_coefficients, single_unit_root, estimate_psi,
                                      estimate_alpha, hyperpriors, stationary, constant_variance)
    HYPER = (lambda = 0.3, mu = 1.7, delta = 0.8, psi = [0.9, 0.4, 1.3], alpha = 1.5)
    sym(A) = Matrix(Symmetric(A))
end

@testitem "BVAR: the marginal likelihood" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _artificial, _omega, _posterior

    # log p(Y|γ) = log p(Y|B,Σ) + log p(B,Σ|γ) − log p(B,Σ|Y,γ) at any (B,Σ): a Gaussian
    # likelihood and two normal–inverse-Wishart densities, the prior being (4.1) updated by the
    # artificial observations (bvar §5). Nothing in it uses the closed form under test.
    function identity_sides(m)
        n, d, k = 3, 5, size(m.X, 2)
        post = _posterior(m, HYPER)
        ω = _omega(m, HYPER)
        Yd, Xd = _artificial(m, HYPER)
        P0 = Diagonal(1 ./ ω) + Xd' * Xd
        b0 = P0 \ (Diagonal(1 ./ ω) * m.prior_mean + Xd' * Yd)
        S0 = (Yd - Xd * b0)' * (Yd - Xd * b0) + (b0 - m.prior_mean)' * Diagonal(1 ./ ω) * (b0 - m.prior_mean)
        P1 = P0 + m.X' * m.X
        rng = StableRNG(7)
        Σ = rand(rng, InverseWishart(8.0, 5 .* [1.0 0.2 0.0; 0.2 0.7 0.1; 0.0 0.1 0.9]))
        B = post.coefficients + 0.05 * randn(rng, k, n)
        likelihood = sum(logpdf(MvNormal(zeros(n), Σ), m.Y[t, :] - B' * m.X[t, :]) for t in axes(m.Y, 1))
        prior = logpdf(InverseWishart(d + size(Yd, 1), sym(Diagonal(HYPER.psi) + S0)), Σ) +
                logpdf(MatrixNormal(b0, sym(inv(P0)), sym(Σ)), B)
        posterior = logpdf(InverseWishart(post.dof, Matrix(post.scale)), Σ) +
                    logpdf(MatrixNormal(post.coefficients, sym(inv(P1)), sym(Σ)), B)
        return post.logml, likelihood + prior - posterior
    end

    for (soc, sur) in ((false, false), (true, false), (false, true), (true, true))
        value, expected = identity_sides(model(; sum_of_coefficients = soc, single_unit_root = sur))
        @test value ≈ expected atol = 1e-8
    end
    # A variable with prior mean 0 on its own lag: the artificial observation of the
    # single-unit-root prior is then not fitted exactly by the prior mean, and the constant of
    # (5.4) is not the shortcut of bvar §5.
    value, expected = identity_sides(model(; stationary = [2]))
    @test value ≈ expected atol = 1e-8
    # The variance of the constant used in practice, 10^7.
    value, expected = identity_sides(model(; constant_variance = 1e7))
    @test value ≈ expected atol = 1e-7

    # The artificial observations matter: the three priors give different values.
    values = [_posterior(model(; sum_of_coefficients = soc, single_unit_root = sur), HYPER).logml
              for (soc, sur) in ((false, false), (true, false), (false, true))]
    @test allunique(round.(values; digits = 3))
end

@testitem "BVAR: the factorisation against the textbook formulas" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _artificial, _omega, _posterior

    m = model()
    post = _posterior(m, HYPER)
    ω = _omega(m, HYPER)
    Yd, Xd = _artificial(m, HYPER)
    X, Y = vcat(m.X, Xd), vcat(m.Y, Yd)
    P = X' * X + Diagonal(1 ./ ω)
    B = P \ (X' * Y + Diagonal(1 ./ ω) * m.prior_mean)                       # bvar (5.1)
    S = (Y - X * B)' * (Y - X * B) + (B - m.prior_mean)' * Diagonal(1 ./ ω) * (B - m.prior_mean)
    @test post.coefficients ≈ B rtol = 1e-9
    @test Matrix(post.scale) ≈ S + Diagonal(HYPER.psi) rtol = 1e-9
    @test post.R' * post.R ≈ P rtol = 1e-9
    @test post.dof == size(m.Y, 1) + 4 + 5                                   # T + T_d + d
    @test size(Yd) == (4, 3)                                                 # one row, then one a variable
    @test Yd ≈ Xd * m.prior_mean                                             # fitted by the prior mean

    # The prior variances (4.2): the constant, then lag by lag.
    @test ω[1] == 50.0
    @test ω[2:4] ≈ 0.3^2 ./ HYPER.psi
    @test ω[5:7] ≈ 0.3^2 ./ (2^1.5 .* HYPER.psi)

    # Shrinkage: a tight prior gives the random walk, a loose one least squares.
    tight = _posterior(m, merge(HYPER, (; lambda = 1e-4)))
    @test within(tight.coefficients[2:end, :], m.prior_mean[2:end, :], 1e-4)
    loose = _posterior(model(; sum_of_coefficients = false, single_unit_root = false, constant_variance = 1e9),
                       merge(HYPER, (; lambda = 5.0, alpha = 0.1)))
    @test within(loose.coefficients, m.X \ m.Y, 1e-3)
end

@testitem "BVAR: hyperpriors and bounds" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _BVAR_HYPERPRIORS, _ar1_variance, _bounds, _free, _gamma_from_mode,
                             _hyperparameters, _log_hyperprior, _start

    for (m, s) in ((0.2, 0.4), (1.0, 1.0), (3.0, 0.5))                       # bvar (6.2)
        g = _gamma_from_mode(m, s)
        @test mode(g) ≈ m
        @test std(g) ≈ s
    end
    @test mode(_BVAR_HYPERPRIORS.lambda) ≈ 0.2
    @test params(_BVAR_HYPERPRIORS.psi) == (0.02^2, 0.02^2)

    full = model()
    @test _free(full) == [:lambda, :psi, :psi, :psi, :delta, :mu, :alpha]
    lower, upper = _bounds(full)
    @test lower[[1, 5, 6, 7]] == [1e-4, 1e-4, 1e-4, 0.1]
    @test upper[[1, 5, 6, 7]] == [5.0, 50.0, 50.0, 5.0]
    @test upper[2:4] ≈ 1e4 .* lower[2:4]
    @test _start(full)[[1, 5, 6, 7]] == [0.2, 1.0, 1.0, 2.0]
    @test _start(full)[2:4] == full.ar_variance

    # The variance of a first-order autoregression, with T − 3 degrees of freedom.
    y = full.Y[:, 1]
    Z = hcat(ones(length(y) - 1), y[1:(end - 1)])
    e = y[2:end] - Z * (Z \ y[2:end])
    @test _ar1_variance(y) ≈ sum(abs2, e) / (length(y) - 3)

    # What is not estimated is fixed: ψ at those variances, α at 2, the priors that are off at ∞.
    small = model(; single_unit_root = false, estimate_psi = false, estimate_alpha = false)
    @test _free(small) == [:lambda, :mu]
    h = _hyperparameters(small, [0.25, 3.0])
    @test (h.lambda, h.mu, h.delta, h.alpha) == (0.25, 3.0, Inf, 2.0)
    @test h.psi == small.ar_variance
    h = _hyperparameters(full, [0.25, 1.0, 2.0, 3.0, 0.5, 4.0, 1.2])
    @test (h.lambda, h.psi, h.delta, h.mu, h.alpha) == (0.25, [1.0, 2.0, 3.0], 0.5, 4.0, 1.2)

    @test _log_hyperprior(small, h) ≈ logpdf(_BVAR_HYPERPRIORS.lambda, 0.25) + logpdf(_BVAR_HYPERPRIORS.mu, 4.0)
    @test _log_hyperprior(model(; hyperpriors = false), h) == 0.0
    @test _log_hyperprior(full, h) ≈ logpdf(_BVAR_HYPERPRIORS.lambda, 0.25) + logpdf(_BVAR_HYPERPRIORS.mu, 4.0) +
                                     logpdf(_BVAR_HYPERPRIORS.delta, 0.5) +
                                     sum(logpdf.(_BVAR_HYPERPRIORS.psi, [1.0, 2.0, 3.0]))
end

@testitem "BVAR: the mode of the hyperparameters" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _bounds, _central_gradient, _log_posterior

    for options in ((;), (; single_unit_root = false, estimate_psi = false), (; sum_of_coefficients = false),
                    (; hyperpriors = false, estimate_psi = false))
        fit = @test_logs fit_bvar(DATA; lags = 2, options...)                 # no mode on a bound
        @test fit isa BVARFit
        @test fit.converged
        lower, upper = _bounds(fit.model)
        @test all(lower .< fit.mode .< upper)
        objective(γ) = first(_log_posterior(fit.model, γ, lower, upper))
        gradient = _central_gradient(objective, copy(fit.mode); step = 1e-5)
        # Zero gradient, on the scale of each hyperparameter's posterior standard deviation.
        @test all(abs.(gradient) .* sqrt.(diag(inv(fit.curvature))) .< 1e-3)
        @test all(>(0), eigvals(Symmetric(fit.curvature)))
        @test fit.logposterior ≈ objective(fit.mode)
        @test all(objective(fit.mode .* (1 .+ 0.02 .* δ)) < fit.logposterior for δ in ([1, zeros(length(fit.mode) - 1)...],
                                                                                    [-1, zeros(length(fit.mode) - 1)...]))
        @test length(fit.names) == length(fit.mode) == size(fit.curvature, 1)
        @test size(fit.coefficients) == (7, 3)
        @test issymmetric(fit.covariance) && isposdef(fit.covariance)
    end

    fit = fit_bvar(DATA; lags = 2, single_unit_root = false, estimate_psi = false)
    @test fit.names == [:lambda, :mu]
    @test fit.hyperparameters.lambda == fit.mode[1]
    @test fit.hyperparameters.mu == fit.mode[2]
    @test fit.hyperparameters.delta == Inf
    @test fit.hyperparameters.alpha == 2.0
    @test fit.hyperparameters.psi == fit.model.ar_variance
    @test fit.logposterior > fit.logml - 10                                  # the hyperprior is a few units
    # A brute-force search over a grid finds no higher point.
    lower, upper = _bounds(fit.model)
    grid = [first(_log_posterior(fit.model, [l, μ], lower, upper)) for l in 0.05:0.01:0.6, μ in 0.2:0.05:5.0]
    @test maximum(grid) <= fit.logposterior + 1e-8
    @test maximum(grid) > fit.logposterior - 0.01
    @test occursin("3 variables, 2 lags, 118 observations", sprint(show, fit))
    @test occursin("mu = ", sprint(show, fit)) && !occursin("delta", sprint(show, fit))

    # The estimates are close to the process that generated the data: its first-lag matrix.
    @test within(fit.coefficients[2:4, :]', [0.6 0.1 0.0; 0.0 0.5 0.1; 0.1 0.0 0.7], 0.25)
end

@testitem "BVAR: the search for the mode where it used to fail" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _bfgs, _bounds, _log_posterior, _proposal_covariance

    # The first step was minus the gradient: here 1.8e4, to where the objective is flat and lower
    # than at the start. The search stopped there and reported convergence.
    x, _, converged, _ = _bfgs(x -> 1.0e4 * (tanh(x[1]) - 0.9)^2, [0.0])
    @test converged
    @test x[1] ≈ atanh(0.9) atol = 1e-4
    # Near the minimum the Armijo term is below the rounding of the value: a step that changed
    # nothing was taken a thousand times, and the search did not converge.
    x, _, converged, iterations = _bfgs(x -> (x[1] - 1)^2 + 1.0e-8 * sin(1.0e9 * x[1]), [5.0])
    @test converged
    @test iterations < 50
    @test abs(x[1] - 1) < 1e-3
    # A coordinate whose minimum is at infinity, like the logit of a hyperparameter whose mode is
    # on a bound. With the whole direction scaled down to its longest coordinate, that one took
    # the step and the other moved by a thousandth: no convergence in a thousand iterations.
    x, _, converged, _ = _bfgs(x -> (x[1] - 1)^2 + 1.0e6 * exp(-x[2]), [0.0, 0.0])
    @test converged
    @test x[1] ≈ 1 atol = 1e-4
    # The same in a model: random walks in very small units, where ψ ends on its upper bound, and
    # `fit_bvar` says so.
    tiny = @test_logs (:warn, r"psi\[1\] = .*\(upper bound\), psi\[2\] = .*, psi\[3\] = ") fit_bvar(
        cumsum(0.3 .+ randn(StableRNG(2), 120, 3); dims = 1) .* 1e-5; lags = 1)
    @test tiny.converged
    lower, upper = _bounds(tiny.model)
    psi = findall(==(:psi), tiny.names)
    @test length(psi) == 3 && tiny.mode[psi] == upper[psi]
    # From the bound of each ψ the posterior falls with a slope of about 5e4 divided by the
    # range: near the bound it is an exponential of mean 1/slope, far narrower than its second
    # difference says. The proposal follows the slope. It was a hundred times wider, and in λ, δ
    # and μ less than a ten-thousandth of the posterior's width: the eigenvalues of the
    # curvature, taken in the units of ψ, had rounding errors larger than theirs. The chain
    # accepted 4 proposals in 10,000.
    objective(γ) = first(_log_posterior(tiny.model, γ, lower, upper))
    inward(i) = (tiny.logposterior - objective(tiny.mode .- 1e-4 .* (upper .- lower) .* (axes(tiny.mode, 1) .== i))) /
                (1e-4 * (upper[i] - lower[i]))
    P = _proposal_covariance(tiny)
    @test all(isapprox(sqrt(P[i, i]) * inward(i), 1; rtol = 0.01) for i in psi)
    @test sqrt(P[1, 1] * tiny.curvature[1, 1]) ≈ 1 rtol = 0.01
    chain = bvar_draws(tiny, 5_000; rng = StableRNG(3))
    @test 0.05 < chain.acceptance < 0.5
    @test all(0.6 < mean(upper[i] .- chain.hyperparameters[:, i]) * inward(i) < 1.6 for i in psi)
    @test std(chain.hyperparameters[:, 1]) > 0.01

    # Twelve random walks with drift, the priors of [P2] with four lags: the search ended on the
    # lower bound of λ, four units of log posterior below the mode. Twelve series around a common
    # trend: two modes, and the search from the usual start ended on the lower one, 58.5 below.
    walks = cumsum(0.5 .+ randn(StableRNG(1), 200, 12); dims = 1) .+ 100
    rng = StableRNG(1)
    trend = cumsum(0.5 .+ randn(rng, 200))
    cointegrated = trend .+ 0.5 .* randn(rng, 200, 12) .+ 100
    for (data, away) in ((walks, fit -> fit.mode[1] > 0.01), (cointegrated, fit -> fit.mode[2] > 10))
        fit = @test_logs fit_bvar(data; lags = 4, single_unit_root = false, estimate_psi = false)
        @test fit.converged
        local lower, upper = _bounds(fit.model)
        @test all(lower .< fit.mode .< upper)
        @test away(fit)
        grid = [first(_log_posterior(fit.model, [l, μ], lower, upper))
                for l in exp.(range(log(1.5e-4), log(3.0); length = 40)), μ in exp.(range(log(2e-3), log(49.0); length = 40))]
        @test maximum(grid) <= fit.logposterior + 1e-8
    end
end

@testitem "BVAR: the rules for a mode on a bound" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _bound_side, _curvature, _onto_bounds!

    # On functions known in closed form, on [0, 1]²: one rising up to the upper bound of the
    # second coordinate, which the search left 1e-8 inside; one with a peak 1e-4 inside, which
    # stays where it is.
    rising(γ) = -(γ[1] - 0.5)^2 + 6 * γ[2] - γ[1] * γ[2] - 2 * γ[2]^2
    γ = _onto_bounds!(rising, [0.5, 1 - 1e-8], [0.0, 0.0], [1.0, 1.0])
    @test γ == [0.5, 1.0]
    @test _bound_side(γ, [0.0, 0.0], [1.0, 1.0]) == [0, 1]
    @test _bound_side([1e-9, 0.5], [0.0, 0.0], [1.0, 1.0]) == [-1, 0]
    peak(γ) = -(γ[1] - 0.5)^2 - 1e8 * (γ[2] - (1 - 1e-4))^2
    @test _onto_bounds!(peak, [0.5, 1 - 1e-4], [0.0, 0.0], [1.0, 1.0]) == [0.5, 1 - 1e-4]
    @test _bound_side([0.5, 1 - 1e-4], [0.0, 0.0], [1.0, 1.0]) == [0, 0]
    # A peak 3e-4 inside, where the search in logits stopped 7.4e-4 inside: the bound is higher
    # than that point, but the posterior falls toward it, so the mode is not on it. It was moved.
    near(γ) = -(γ[1] - 0.5)^2 - 10 * (γ[2] - (1 - 3e-4))^2
    @test near([0.5, 1.0]) > near([0.5, 1 - 7.4e-4])
    @test _onto_bounds!(near, [0.5, 1 - 7.4e-4], [0.0, 0.0], [1.0, 1.0]) == [0.5, 1 - 7.4e-4]
    # A quadratic: the one-sided differences give its Hessian without a point beyond the bound.
    @test within(_curvature(rising, γ, [0.0, 0.0], [1.0, 1.0], [0, 1]), [2.0 1.0; 1.0 4.0], 1e-6)
    # One that falls from the bound with a slope of 998 and a second derivative of 2: near the
    # bound it is an exponential of width 1/998, not a normal of width 1/√2, and the curvature
    # is the square of the slope. It was 2.
    steep(γ) = -(γ[1] - 0.5)^2 + 1000 * γ[2] - γ[2]^2
    @test _curvature(steep, [0.5, 1.0], [0.0, 0.0], [1.0, 1.0], [0, 1])[2, 2] ≈ 998^2 rtol = 1e-6
    @test _curvature(steep, [0.5, 1.0], [0.0, 0.0], [1.0, 1.0], [0, 1])[1, 1] ≈ 2 rtol = 1e-6
end

@testitem "BVAR: a mode on a bound" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _bounds, _log_posterior, _proposal_covariance

    lag1(x) = cor(x[1:(end - 1)], x[2:end])

    # A first-order process estimated with three lags: the more distant lags have no weight, and
    # the posterior of α, the decay of the prior variance with the lag, rises up to its upper
    # bound, 5. The search in logits stopped 4e-9 inside it with `converged = true`, nothing said
    # so, and the curvature in α came from steps of half that distance: rounding noise.
    function simulate_var1(rng, T)
        A1 = [0.6 0.1 0.0; 0.0 0.5 0.1; 0.1 0.0 0.7]
        y = fill(5.0, T + 50, 3)
        for t in 2:(T + 50)
            y[t, :] = [1.0, 0.5, -0.3] + A1 * y[t - 1, :] + randn(rng, 3)
        end
        return y[51:end, :]
    end
    data = simulate_var1(StableRNG(5), 120)
    fit = @test_logs (:warn, r"alpha = 5\.0 \(upper bound\)") fit_bvar(data; lags = 3, sum_of_coefficients = false,
                                                                           single_unit_root = false, estimate_psi = false,
                                                                           estimate_alpha = true)
    @test fit.names == [:lambda, :alpha]
    @test fit.converged
    @test fit.mode[2] == 5.0
    @test fit.hyperparameters.alpha == 5.0
    lower, upper = _bounds(fit.model)
    objective(γ) = first(_log_posterior(fit.model, γ, lower, upper))
    @test objective(fit.mode) ≈ fit.logposterior
    @test objective(fit.mode) > objective([fit.mode[1], 4.99])
    # The curvature in α is the one-sided second difference, here at steps twice as long (it was
    # 109,220 against 0.18).
    inward(h) = -(objective(fit.mode) - 2 * objective(fit.mode - [0, h]) + objective(fit.mode - [0, 2h])) / h^2
    @test fit.curvature[2, 2] ≈ inward(0.01) rtol = 0.05

    # The sampler, against the posterior integrated on a grid. From the noise its step in α was
    # 0.005: the chain of α stayed by the bound (mean 4.78 against 3.94, lag-1 autocorrelation 1).
    draws = bvar_draws(fit, 20_000; rng = StableRNG(6))
    α = draws.hyperparameters[:, 2]
    @test 0.1 < draws.acceptance < 0.6
    @test lag1(α) < 0.95
    λs, αs = range(0.05, 1.0; length = 120), range(0.1 + 4.9 / 300, 5 - 4.9 / 300; length = 150)
    weight = [exp(objective([l, a]) - fit.logposterior) for l in λs, a in αs]
    weight ./= sum(weight)
    @test mean(α) ≈ sum(weight .* αs') atol = 0.1
    @test std(α) ≈ sqrt(sum(weight .* αs' .^ 2) - sum(weight .* αs')^2) rtol = 0.15

    # White noise and flat hyperpriors: the sum-of-coefficients prior is not wanted, and μ runs to
    # its upper bound, 50, where the posterior is nearly flat. A curvature of 8e-6 gave a proposal
    # standard deviation of 350 (before the factor 2.38/√q) on a range of 50, and 1.8% of
    # proposals were accepted.
    noise = 5 .+ randn(StableRNG(1), 80, 3)
    flat = @test_logs (:warn, r"mu = 50\.0 \(upper bound\)") fit_bvar(noise; lags = 2, hyperpriors = false,
                                                                       single_unit_root = false, estimate_psi = false)
    @test flat.mode[2] == 50.0
    @test flat.curvature[2, 2] < 1e-3
    @test sqrt(_proposal_covariance(flat)[2, 2]) ≈ (50 - 1e-4) / 4
    draws = bvar_draws(flat, 20_000; rng = StableRNG(7))
    μ = draws.hyperparameters[:, 2]
    @test 0.2 < draws.acceptance < 0.6
    @test lag1(μ) < 0.9
    lower, upper = _bounds(flat.model)
    λs, μs = range(0.05, 1.5; length = 100), range(1e-4 + 50 / 400, 50 - 50 / 400; length = 200)
    weight = [exp(first(_log_posterior(flat.model, [l, m], lower, upper)) - flat.logposterior) for l in λs, m in μs]
    weight ./= sum(weight)
    @test mean(μ) ≈ sum(weight .* μs') atol = 1.5
end

@testitem "BVAR: a chain with many hyperparameters on their bounds" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _bounds, _reflect_into!

    # Sixteen random walks in very small units: every ψ ends on its upper bound (§7.2). The start
    # of the chain was a draw around the mode, drawn again until it fell inside the bounds, which
    # needs every ψ to move inward: one chance in 2^16. A thousand draws found none, at any
    # `scale`, and `bvar_draws` failed asking for a lower `scale`. The start is now one draw,
    # reflected at the bounds it crosses (§7.3).
    walks = cumsum(0.3 .+ randn(StableRNG(2), 60, 16); dims = 1) .* 1e-5
    fit = @test_logs (:warn, r"psi\[16\] = .*\(upper bound\)") fit_bvar(walks; lags = 1)
    lower, upper = _bounds(fit.model)
    psi = findall(==(:psi), fit.names)
    @test length(psi) == 16
    @test fit.mode[psi] == upper[psi]
    inside(chain) = all(lower[i] <= chain[t, i] <= upper[i] for t in axes(chain, 1), i in axes(chain, 2))
    @test inside(bvar_draws(fit, 4_000; rng = StableRNG(1)).hyperparameters)
    # At `scale = 1` such a chain can stay at its start for thousands of draws (it does here); at
    # a smaller scale it moves, though it mixes badly.
    draws = bvar_draws(fit, 4_000; scale = 0.3, rng = StableRNG(1))
    @test inside(draws.hyperparameters)
    @test draws.acceptance > 0.1
    @test size(unique(draws.hyperparameters; dims = 1), 1) > 400
    # A point inside is left as it is; one outside is folded back, however far out it is.
    @test _reflect_into!([0.5, 1.0, 0.0], zeros(3), ones(3)) == [0.5, 1.0, 0.0]
    @test _reflect_into!([1.25, -0.25, 2.5, -1.75], zeros(4), ones(4)) == [0.75, 0.25, 0.5, 0.25]
end

@testitem "BVAR: steps that round past a bound" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _bounds, _conjugate, _curvature, _omega, _reflect_into!

    # Two series, the second the first a period later, and ψ of both on its lower bound. The
    # curvature in a coordinate on a bound is centred one step inside it, and the step back
    # rounded to the number below the bound, where the posterior is -Inf: the curvature had NaN
    # in the row and column of ψ[1] and Inf on its diagonal, with `converged = true`, and
    # `bvar_draws` failed with "matrix contains Infs or NaNs".
    rng = StableRNG(1373)
    x1 = cumsum(randn(rng, 60)) .* 0.3
    x2 = vcat(0.0, x1[1:(end - 1)]) .+ 1e-3 .* randn(rng, 60)
    fit = @test_logs (:warn, r"psi\[1\] = .*\(lower bound\)") fit_bvar(hcat(x1, x2); lags = 1, sum_of_coefficients = false,
                                                                         single_unit_root = false)
    lower, upper = _bounds(fit.model)
    @test fit.converged
    @test fit.mode[2:3] == lower[2:3]
    @test all(isfinite, fit.curvature)
    draws = bvar_draws(fit, 2_000; rng = StableRNG(1))
    @test 0.05 < draws.acceptance < 0.8

    # The same on functions known in closed form, -Inf outside the bounds: one falling from its
    # lower bound with a slope of 1000, one from its upper bound with a slope of 1000 - 2u.
    l = 0.0009765172387018054
    @test (l + 1e-6) - 1e-6 < l                       # the step back from l + 1e-6 is below l
    falling(γ) = l <= γ[1] <= 10 ? -1000 * γ[1] - γ[1]^2 : -Inf
    @test _curvature(falling, [l], [l], [10.0], [-1])[1, 1] ≈ (1000 + 2l)^2 rtol = 1e-6
    u = 7.832285328335241
    @test (u - 1e-3 * u) + 1e-3 * u > u               # the step forward from u - h is above u
    rising(γ) = 0 <= γ[1] <= u ? 1000 * γ[1] - γ[1]^2 : -Inf
    @test _curvature(rising, [u], [0.0], [u], [1])[1, 1] ≈ (1000 - 2u)^2 rtol = 1e-6

    # A reflection is computed from the rounded width, and lower + width can round past the upper
    # bound: a tie of the subtraction rounded up, then one of the addition. -1 was reflected to
    # the number above the bound.
    lo, hi = 3 * 2.0^-53, 1 + 3 * 2.0^-52
    @test lo + (hi - lo) > hi
    @test lo <= _reflect_into!([-1.0], [lo], [hi])[1] <= hi
    @test lo <= _reflect_into!([nextfloat(hi)], [lo], [hi])[1] <= hi

    # In units of 1e-85, ψ is near 1e-170 and the product of two values of it underflows to 0:
    # the marginal likelihood divided by it was not a number. Scaling the data and the prior mean
    # by c and ψ by c² moves the log marginal likelihood by -nT log c and nothing else.
    m = model()
    ω, ψ = _omega(m, HYPER), HYPER.psi
    c = 1e-85
    plain = _conjugate(m.Y, m.X, m.prior_mean, ω, ψ, 5)
    small = _conjugate(c .* m.Y, m.X, c .* m.prior_mean, ω, c^2 .* ψ, 5)
    @test small.logm ≈ plain.logm - length(m.Y) * log(c) rtol = 1e-12
    @test small.B ≈ c .* plain.B rtol = 1e-10
end

@testitem "BVAR: data in extreme units" tags = [:bvar] setup = [BVARSetup] begin
    using Logging
    using ScenarioSynthesis: _bounds, _central_hessian, _proposal

    quiet(f) = with_logger(f, NullLogger())
    sd(fit) = ((scaled, unit) = _proposal(fit); sqrt.(diag(scaled)) ./ unit)
    walks = cumsum(randn(StableRNG(1), 40, 2); dims = 1)
    plain = quiet(() -> fit_bvar(walks; lags = 1))
    psi = findall(==(:psi), plain.names)
    others = setdiff(eachindex(plain.names), psi)

    # In units of 1e80, ψ is near 1e160. The square of a step overflowed and the curvature in ψ,
    # about 1e-321, was 0; the proposal was formed in the units of ψ, where its variance is near
    # 1e320, and `bvar_draws` failed with "matrix contains Infs or NaNs". Now the curvature and
    # the proposal are those of the walks in units of 1, with ψ in units of 1e160, up to the
    # digits of a subnormal number and the prior of ψ, which is not invariant to the units.
    large = quiet(() -> fit_bvar(walks .* 1e80; lags = 1))
    @test all(isapprox(large.curvature[i, i], plain.curvature[i, i] * 1e-320; rtol = 0.02) for i in psi)
    @test all(isapprox(sd(large)[i], sd(plain)[i] * 1e160; rtol = 0.02) for i in psi)
    @test all(isapprox(sd(large)[i], sd(plain)[i]; rtol = 1e-3) for i in others)
    lower, upper = _bounds(large.model)
    chain = bvar_draws(large, 2_000; rng = StableRNG(2))
    @test all(lower[i] <= γ <= upper[i] for i in eachindex(lower) for γ in chain.hyperparameters[:, i])
    @test 0.1 < chain.acceptance < 0.6
    # The differences, divided by one step at a time: -(x / 1e158)² / 2 with a step of 1e155.
    @test _central_hessian(x -> -(x[1] / 1e158)^2 / 2, [1e158], [1e155], [0.0], [1e160])[1, 1] ≈ -1e-316 rtol = 1e-6

    # In units of 1e-45 the slope of the prior of ψ at its bound is about 1e170, and its square
    # is beyond the largest number: the curvature is Inf there, and the sampler failed as above.
    # It takes the largest number instead. The posterior of ψ is narrower than the spacing of the
    # numbers at ψ, which stays on its bound.
    small = quiet(() -> fit_bvar(walks .* 1e-45; lags = 1))
    @test all(small.curvature[i, i] == Inf for i in psi)
    chain = bvar_draws(small, 500; rng = StableRNG(2))
    lower, upper = _bounds(small.model)
    @test all(lower[i] <= γ <= upper[i] for i in eachindex(lower) for γ in chain.hyperparameters[:, i])
    @test all(chain.hyperparameters[:, i] == fill(small.mode[i], 500) for i in psi)
    # In units of 1e-78, with flat hyperpriors, the second difference itself overflows; the
    # square of the step underflowed to 0 before. The chain samples ψ, if wastefully: the
    # proposal is that of a curvature of floatmax, wider than the posterior (acceptance 0.006).
    flat = quiet(() -> fit_bvar(walks .* 1e-78; lags = 1, hyperpriors = false))
    @test all(flat.curvature[i, i] == Inf for i in psi)
    chain = bvar_draws(flat, 2_000; rng = StableRNG(2))
    lower, upper = _bounds(flat.model)
    @test all(lower[i] <= γ <= upper[i] for i in eachindex(lower) for γ in chain.hyperparameters[:, i])
    @test chain.acceptance > 0.002
    @test all(std(chain.hyperparameters[:, i]) > 0 for i in psi)
end

@testitem "BVAR: draws from the posterior" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _bounds, _log_posterior, _posterior

    fit = fit_bvar(DATA; lags = 2, single_unit_root = false, estimate_psi = false)
    draws = bvar_draws(fit, 20_000; rng = StableRNG(3))
    @test draws isa BVARDraws
    @test size(draws.coefficients) == (7, 3, 20_000)
    @test size(draws.covariances) == (3, 3, 20_000)
    @test size(draws.hyperparameters) == (20_000, 2)
    @test 0.2 < draws.acceptance < 0.8
    lower, upper = _bounds(fit.model)
    @test all(lower[j] <= draws.hyperparameters[i, j] <= upper[j] for i in 1:20_000, j in 1:2)
    @test occursin("20000 draws", sprint(show, draws))

    # The chain against the posterior of the two hyperparameters integrated on a grid.
    λs, μs = range(0.02, 1.2; length = 240), range(0.05, 12.0; length = 400)
    logp = [first(_log_posterior(fit.model, [l, μ], lower, upper)) for l in λs, μ in μs]
    weight = exp.(logp .- maximum(logp))
    weight ./= sum(weight)
    @test mean(draws.hyperparameters[:, 1]) ≈ sum(weight .* λs) atol = 0.01
    @test mean(draws.hyperparameters[:, 2]) ≈ sum(weight .* μs') atol = 0.1
    @test std(draws.hyperparameters[:, 1]) ≈ sqrt(sum(weight .* λs .^ 2) - sum(weight .* λs)^2) rtol = 0.1

    # A larger step is accepted less often.
    @test bvar_draws(fit, 4_000; scale = 4, rng = StableRNG(3)).acceptance < draws.acceptance

    # With the hyperparameters held almost still, the draws are those of (5.2): the mean of the
    # coefficients is B̂ and the mean of the covariance its scale over ν − n − 1.
    still = bvar_draws(fit, 20_000; scale = 1e-6, rng = StableRNG(4))
    post = _posterior(fit.model, fit.hyperparameters)
    @test within(mean(still.coefficients; dims = 3)[:, :, 1], post.coefficients, 0.02)
    @test within(mean(still.covariances; dims = 3)[:, :, 1], Matrix(post.scale) ./ (post.dof - 3 - 1), 0.01)
    # Covariance of the coefficients of one equation: Σ_ii (X'X + Ω⁻¹)⁻¹.
    V = inv(post.R' * post.R) .* (post.scale[1, 1] / (post.dof - 3 - 1))
    @test within(cov(still.coefficients[2:end, 1, :]'), V[2:end, 2:end], 0.002)

    # The same generator gives the same draws; the generator is advanced.
    @test bvar_draws(fit, 50; rng = StableRNG(9)).coefficients == bvar_draws(fit, 50; rng = StableRNG(9)).coefficients
    rng = StableRNG(9)
    @test bvar_draws(fit, 50; rng).coefficients != bvar_draws(fit, 50; rng).coefficients

    @test_throws ArgumentError bvar_draws(fit, 0)
    @test_throws ArgumentError bvar_draws(fit, 10; burnin = -1)
    @test_throws ArgumentError bvar_draws(fit, 10; scale = 0)
end

@testitem "BVAR: predictive simulation" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _last_regressors, _simulate!

    fit = fit_bvar(DATA; lags = 2, single_unit_root = false, estimate_psi = false)
    B, Σ = fit.coefficients, fit.covariance
    start = _last_regressors(fit.model)
    @test start == vcat(1.0, DATA[end, :], DATA[end - 1, :])                 # bvar (8.1): the most recent first

    # Without shocks the path is the iterated point forecast.
    path = _simulate!(zeros(3, 3), similar(start), start, StableRNG(1), B, Σ; shocks = false)
    y1 = B' * start
    y2 = B' * vcat(1.0, y1, DATA[end, :])
    y3 = B' * vcat(1.0, y2, y1)
    @test path ≈ vcat(y1', y2', y3')

    # With them, one step ahead is N(y1, Σ).
    rng = StableRNG(2)
    steps = reduce(hcat, [vec(_simulate!(zeros(1, 3), similar(start), start, rng, B, Σ)) for _ in 1:40_000])
    @test within(vec(mean(steps; dims = 2)), y1, 0.02)
    @test within(cov(steps'), Σ, 0.03)

    draws = bvar_draws(fit, 4_000; rng = StableRNG(3))
    paths = bvar_forecast(draws, 8; rng = StableRNG(5))
    @test size(paths) == (8, 3, 4_000)
    # Uncertainty grows with the horizon, and the mean stays near the iterated forecast.
    spread = std(paths; dims = 3)[:, :, 1]
    @test all(spread[8, :] .> spread[1, :])
    point = _simulate!(zeros(8, 3), similar(start), start, StableRNG(1), B, Σ; shocks = false)
    @test within(mean(paths; dims = 3)[:, :, 1], point, 0.15)

    # Simulating while sampling gives the same distribution without keeping the coefficients.
    direct, acceptance = bvar_forecast(fit, 8; draws = 4_000, rng = StableRNG(6))
    @test size(direct) == (8, 3, 4_000)
    @test 0.2 < acceptance < 0.8
    @test within(mean(direct; dims = 3)[:, :, 1], mean(paths; dims = 3)[:, :, 1], 0.15)
    @test within(std(direct; dims = 3)[:, :, 1], spread, 0.15)

    @test_throws ArgumentError bvar_forecast(draws, 0)
    @test_throws ArgumentError bvar_forecast(fit, 0)
end

@testitem "BVAR: conditional forecasts against the Gaussian formulas" tags = [:bvar] setup = [BVARSetup] begin
    using ScenarioSynthesis: _forecast, _gain!, _last_regressors, _simulate!

    fit = fit_bvar(DATA; lags = 2, single_unit_root = false, estimate_psi = false)
    B, Σ = fit.coefficients, fit.covariance
    H, n, p = 6, 3, 2

    # The covariance of the path by the companion form, written without the package's recursion:
    # y(T+h) = … + Σ_s Ψ(h−s) ε(s), with Ψ(j) the upper-left block of the j-th power.
    F = zeros(n * p, n * p)
    for s in 1:p, i in 1:n, j in 1:n
        F[i, (s - 1) * n + j] = B[1 + (s - 1) * n + j, i]
    end
    F[(n + 1):end, 1:(n * (p - 1))] = Matrix{Float64}(I, n * (p - 1), n * (p - 1))
    Ψ(j) = (F^j)[1:n, 1:n]
    C = zeros(H, n, H, n)
    for h in 1:H, g in 1:H
        C[h, :, g, :] = sum(Ψ(h - s) * Σ * Ψ(g - s)' for s in 1:min(h, g))
    end

    # A combination of three variables at different periods.
    W = zeros(H, n)
    W[3:6, 1] .= 0.25
    W[1:2, 2] .= -0.5
    W[4, 3] = 1.0
    CW = [sum(C[h, i, g, j] * W[g, j] for g in 1:H, j in 1:n) for h in 1:H, i in 1:n]
    variance = sum(W .* CW)

    # (10.2): the variance of the combination and the covariance of the path with it.
    gain, work = zeros(H, n), zeros(H, n)
    @test _gain!(gain, work, B, Σ, W) ≈ variance rtol = 1e-12
    @test within(gain, CW ./ variance, 1e-12)
    @test sum(W .* gain) ≈ 1                                    # a unit of the combination moves it by one

    # Draws with the coefficients held fixed: the conditional mean and covariance of a normal
    # vector given a linear combination of it.
    start = _last_regressors(fit.model)
    point = _simulate!(zeros(H, n), similar(start), start, StableRNG(1), B, Σ; shocks = false)
    count = 40_000
    value = sum(W .* point) + 2 * sqrt(variance)                # two standard deviations above what is expected
    paths, _ = _forecast(fit.model, H, count, StableRNG(4), W => value) do visit
        for i in 1:count
            visit(i, B, Σ)
        end
    end
    @test all(abs(sum(W .* paths[:, :, i]) - value) < 1e-10 for i in 1:count)
    expected = point .+ CW .* ((value - sum(W .* point)) / variance)
    @test within(mean(paths; dims = 3)[:, :, 1], expected, 0.03)
    flat = reshape(paths, H * n, count)
    conditional = reshape(C, H * n, H * n) - vec(CW) * vec(CW)' ./ variance
    @test within(cov(flat'), conditional, 0.08)
    # The condition takes one dimension away, and is felt: a different mean, less variance.
    @test sum(W .* expected) ≈ value
    @test maximum(abs, expected - point) > 0.1
    @test sum(diag(conditional)) < sum(diag(reshape(C, H * n, H * n))) - 1
end

@testitem "BVAR: conditional forecasts" tags = [:bvar] setup = [BVARSetup] begin
    fit = fit_bvar(DATA; lags = 2, single_unit_root = false, estimate_psi = false)
    draws = bvar_draws(fit, 3_000; rng = StableRNG(3))
    count = 3_000

    # Average growth of the first variable over the next four periods on the four before:
    # the weights reach four observations back.
    W = zeros(8, 3)
    W[1:4, 1] .= -0.25
    W[5:8, 1] .= 0.25
    combination(paths) = [sum(paths[1:4, 1, i]) / 4 - sum(DATA[(end - 3):end, 1]) / 4 for i in axes(paths, 3)]

    free = bvar_forecast(draws, 4; rng = StableRNG(5))
    @test bvar_forecast(draws, 4; rng = StableRNG(5), condition = nothing) == free

    # A number: every draw meets it; nothing else about the draw changes but the move along
    # its gain, so the same generator gives the same unconditional path underneath.
    high = mean(combination(free)) + 1.0                        # more growth than the model expects
    fixed = bvar_forecast(draws, 4; rng = StableRNG(5), condition = W => high)
    @test size(fixed) == (4, 3, count)
    @test within(combination(fixed), fill(high, count), 1e-10)
    gap = abs.(high .- combination(free))
    moved = [maximum(abs, fixed[:, :, i] - free[:, :, i]) for i in 1:count]
    @test moved[argmin(gap)] < 0.05 * moved[argmax(gap)]        # a draw already there stays where it is
    @test mean(fixed[4, 1, :]) > mean(free[4, 1, :])            # and the level at the end is higher

    # One number a draw.
    values = collect(range(-1.0, 2.0; length = count))
    each = bvar_forecast(draws, 4; rng = StableRNG(5), condition = W => values)
    @test within(combination(each), values, 1e-10)

    # A distribution: the combination has its quantiles exactly, and the draws keep their order.
    target = SkewT(0.5, 1.2, -1.5, 8.0)
    mapped = bvar_forecast(draws, 4; rng = StableRNG(5), condition = W => target)
    @test sortperm(combination(mapped)) == sortperm(combination(free))
    @test within(sort(combination(mapped)), [quantile(target, (i - 0.5) / count) for i in 1:count], 1e-9)
    @test median(combination(mapped)) ≈ median(target) atol = 1e-3
    # The other variables follow through what the model says about them.
    @test cor(combination(mapped), mapped[4, 3, :]) ≈ cor(combination(free), free[4, 3, :]) atol = 0.1

    # A condition on the forecast only needs no rows for the past.
    end_level = zeros(4, 3)
    end_level[4, 2] = 1.0
    level = bvar_forecast(draws, 4; rng = StableRNG(5), condition = end_level => 3.0)
    @test within(level[4, 2, :], fill(3.0, count), 1e-10)
    @test std(level[3, 2, :]) < std(free[3, 2, :])              # the period before is tied to it

    # While sampling, without keeping the coefficients.
    direct, acceptance = bvar_forecast(fit, 4; draws = count, rng = StableRNG(6), condition = W => high)
    @test within(combination(direct), fill(high, count), 1e-10)
    @test 0.2 < acceptance < 0.8
    @test within(mean(direct; dims = 3)[:, :, 1], mean(fixed; dims = 3)[:, :, 1], 0.15)

    # What is refused, before any draw is taken.
    @test_throws ArgumentError bvar_forecast(draws, 4; condition = W)                       # not a pair
    @test_throws ArgumentError bvar_forecast(draws, 4; condition = [1.0, 2.0] => 1.5)       # not a matrix
    @test_throws DimensionMismatch bvar_forecast(draws, 4; condition = zeros(8, 2) => 1.5)  # variables
    @test_throws DimensionMismatch bvar_forecast(draws, 4; condition = zeros(3, 3) => 1.5)  # fewer rows than periods
    @test_throws DimensionMismatch bvar_forecast(draws, 4; condition = zeros(500, 3) => 1.5)
    @test_throws ArgumentError bvar_forecast(draws, 4; condition = zeros(8, 3) => 1.5)      # no weight
    past_only = zeros(8, 3)
    past_only[2, 1] = 1.0
    @test_throws ArgumentError bvar_forecast(draws, 4; condition = past_only => 1.5)
    @test_throws DimensionMismatch bvar_forecast(draws, 4; condition = W => [1.0, 2.0])
    @test_throws ArgumentError bvar_forecast(draws, 4; condition = W => NaN)
    @test_throws ArgumentError bvar_forecast(draws, 4; condition = W => "two")
    @test_throws ArgumentError bvar_forecast(fit, 4; draws = 10, condition = W => "two")
end

@testitem "BVAR: what is refused" tags = [:bvar] setup = [BVARSetup] begin
    @test_throws ArgumentError fit_bvar(DATA; lags = 0)
    @test_throws ArgumentError fit_bvar(DATA[1:5, :]; lags = 2)
    @test_throws ArgumentError fit_bvar(DATA; lags = 2, stationary = [4])
    @test_throws ArgumentError fit_bvar(DATA; lags = 2, stationary = [1, 1])
    @test_throws ArgumentError fit_bvar(DATA; lags = 2, constant_variance = 0)
    # Refused at once, with a reason; they failed later ("not finite at the starting point", an
    # InexactError, an UndefKeywordError).
    @test_throws "positive and finite" fit_bvar(DATA; lags = 2, constant_variance = Inf)
    @test_throws "whole numbers" fit_bvar(DATA; lags = 2, stationary = [1.5])
    @test fit_bvar(DATA; lags = 1, stationary = 1, estimate_psi = false).mode ==
          fit_bvar(DATA; lags = 1, stationary = [1], estimate_psi = false).mode
    broken = copy(DATA)
    broken[10, 2] = NaN
    @test_throws ArgumentError fit_bvar(broken; lags = 2)
    @test_throws ArgumentError fit_bvar(hcat(DATA, ones(size(DATA, 1))); lags = 2)   # a constant column
    @test_throws UndefKeywordError fit_bvar(DATA)                                   # the lags are not guessed
    # No variables: it failed inside, "reducing over an empty collection is not allowed".
    @test_throws "no variables" fit_bvar(zeros(10, 0); lags = 1)

    # The arguments of the sampler are checked before the arrays for the draws are made: a
    # negative number gave "invalid Array dimensions", and a bad `scale` with many draws ran
    # out of memory first.
    small = fit_bvar(DATA; lags = 1, estimate_psi = false)
    @test_throws "number of draws must be positive" bvar_draws(small, -1)
    @test_throws "`scale` must be positive" bvar_draws(small, 10^12; scale = 0)
    @test_throws "`burnin` cannot be negative" bvar_draws(small, 10^12; burnin = -1)
    @test_throws "`scale` must be positive" bvar_forecast(small, 4; draws = 10, scale = Inf)

    # Integers and views are data too.
    whole = round.(Int, 10 .* DATA)
    @test fit_bvar(whole; lags = 2, estimate_psi = false).mode ≈ fit_bvar(Float64.(whole); lags = 2, estimate_psi = false).mode
    @test fit_bvar(view(DATA, :, 1:2); lags = 1, estimate_psi = false).converged
end
