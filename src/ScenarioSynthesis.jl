"""
    ScenarioSynthesis

Scenario Synthesis of Adrian, Giannone, Luciani and West: weights on a baseline forecast and a
set of alternative scenarios chosen so that their mixture best matches a reference predictive
distribution, with concordance measured by the expected misclassification rate (EMR). The
package implements two papers: *Scenario Synthesis and Macroeconomic Risk* (2025,
arXiv:2505.05193), where a scenario is the baseline tilted to a point forecast, and *Risks and
Uncertainty in Monetary Policy* (2026, arXiv:2606.16708), where it is the baseline moved to it
and where two variables are analysed jointly.

[`synthesize`](@ref) does the whole analysis in one call, from a reference distribution, a
baseline and a list of [`Scenario`](@ref)s. Its parts can be used on their own: the skew-t
distribution [`SkewT`](@ref) and its fit to published percentiles, [`fit_skewt`](@ref);
entropic tilting on percentiles or on other expected values, [`tilt`](@ref), the
[`backstop`](@ref) scenario and the check for scenarios that cannot be told apart,
[`redundant`](@ref); the concordance measures [`emr`](@ref) and [`ess`](@ref), evaluated on an
[`EvaluationDesign`](@ref) built by [`discretize`](@ref), by quadrature or on draws
([`MonteCarlo`](@ref)); and the optimal weights,
[`synthesis_weights`](@ref). For the second paper: scenarios by [`location_shift`](@ref)
(`Scenario(name; median, method = :shift)`), joint distributions of several variables from
marginals and a Gaussian copula, [`GaussianCopulaDistribution`](@ref), which `synthesize` takes
like any other, and the [`residual_divergence`](@ref). The inputs of the two case studies are in
[`ScenarioSynthesis.Tealbook`](@ref) and [`ScenarioSynthesis.RisksAndUncertainty`](@ref). With a
Makie backend loaded, [`plot_synthesis`](@ref), [`plot_scenarios`](@ref),
[`plot_densities`](@ref), [`plot_cdfs`](@ref) and, for two variables, [`plot_contours`](@ref)
draw the results.

The second paper prepares some of its inputs with a large Bayesian vector autoregression with
the priors of Giannone, Lenza and Primiceri (2015). That model is here too, without its data:
[`fit_bvar`](@ref), [`bvar_draws`](@ref), [`bvar_forecast`](@ref).

Work in progress: see `docs/method/implementation.md` for what is done and what is not. The
specification is in `docs/method/methodology.md`, that of the vector autoregression in
`docs/method/bvar.md`.
"""
module ScenarioSynthesis

using Distributions: Distributions, ContinuousMultivariateDistribution,
                     ContinuousUnivariateDistribution, Chisq, MixtureModel
using LinearAlgebra: Diagonal, I, Symmetric, UpperTriangular, cholesky, diag, dot, eigen, eigmin, issuccess,
                     logdet, norm, nullspace, qr, rank
using Printf: @sprintf
using QuadGK: gauss, quadgk
using Random: AbstractRNG, default_rng
using SpecialFunctions: logbeta, loggamma
using StatsFuns: logtwo, normccdf, normcdf, norminvlogccdf, norminvlogcdf, normlogcdf, normlogpdf,
                 tdistinvcdf, tdistlogcdf

import Distributions: ccdf, cdf, cquantile, dof, insupport, kurtosis, location, logccdf, logcdf,
                      logpdf, mean, params, partype, pdf, quantile, scale, shape, skewness, var

include("distributions/skewt.jl")
include("distributions/tilted.jl")
include("distributions/score_tilt.jl")
include("distributions/moments.jl")
include("distributions/quantile_fit.jl")
include("distributions/copula.jl")
include("evaluation/design.jl")
include("evaluation/concordance.jl")
include("evaluation/quadrature.jl")
include("evaluation/montecarlo.jl")
include("evaluation/grid.jl")
include("optimize/objective.jl")
include("optimize/weights.jl")
include("scenarios/scenario.jl")
include("scenarios/redundancy.jl")
include("synthesis.jl")
include("plots.jl")
include("data/tealbook.jl")
include("data/risks_and_uncertainty.jl")
include("bvar/bvar.jl")

export SkewT, SkewTFit, fit_skewt, PercentileTilt, ScoreTilt, tilt, tilting_ess
export GaussianCopulaDistribution, location_shift
export EvaluationDesign, EvaluationMethod, Quadrature, MonteCarlo, captured_mass, discretize, emr, ess
export SynthesisWeights, default_epsilon, synthesis_weights
export Scenario, scenario_density, backstop, redundant
export SynthesisResult, synthesize, summary_table, mixture, residual_divergence
export plot_densities, plot_densities!, plot_cdfs, plot_cdfs!, plot_synthesis, plot_scenarios
export plot_contours, plot_contours!
export BVARFit, BVARDraws, fit_bvar, bvar_draws, bvar_forecast

end # module ScenarioSynthesis
