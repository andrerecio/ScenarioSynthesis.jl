"""
    ScenarioSynthesis

Scenario Synthesis of Adrian, Giannone, Luciani and West (2025, arXiv:2505.05193): weights on a
baseline forecast and a set of alternative scenarios chosen so that their mixture best matches a
reference predictive distribution, with concordance measured by the expected misclassification
rate (EMR).

[`synthesize`](@ref) does the whole analysis in one call, from a reference distribution, a
baseline and a list of [`Scenario`](@ref)s. Its parts can be used on their own: the skew-t
distribution [`SkewT`](@ref) and its fit to published percentiles, [`fit_skewt`](@ref);
entropic tilting on percentiles or on other expected values, [`tilt`](@ref), the
[`backstop`](@ref) scenario and the check for scenarios that cannot be told apart,
[`redundant`](@ref); the concordance measures [`emr`](@ref) and [`ess`](@ref), evaluated on an
[`EvaluationDesign`](@ref) built by [`discretize`](@ref), by quadrature or on draws
([`MonteCarlo`](@ref)); and the optimal weights,
[`synthesis_weights`](@ref). The inputs of the paper's case study are in
[`ScenarioSynthesis.Tealbook`](@ref). With a Makie backend loaded, [`plot_synthesis`](@ref),
[`plot_scenarios`](@ref), [`plot_densities`](@ref) and [`plot_cdfs`](@ref) draw the results.

Work in progress: see `docs/method/implementation.md` for what is done and what is not. The
specification is in `docs/method/methodology.md`.
"""
module ScenarioSynthesis

using Distributions: Distributions, ContinuousUnivariateDistribution, Chisq, MixtureModel
using LinearAlgebra: I, Symmetric, cholesky, diag, dot, issuccess
using Printf: @sprintf
using QuadGK: gauss, quadgk
using Random: AbstractRNG, default_rng
using SpecialFunctions: loggamma
using StatsFuns: logtwo, normlogcdf, normlogpdf, tdistinvcdf, tdistlogcdf, tdistlogpdf

import Distributions: ccdf, cdf, cquantile, dof, insupport, kurtosis, location, logccdf, logcdf,
                      logpdf, mean, params, partype, pdf, quantile, scale, shape, skewness, var

include("distributions/skewt.jl")
include("distributions/tilted.jl")
include("distributions/score_tilt.jl")
include("distributions/moments.jl")
include("distributions/quantile_fit.jl")
include("evaluation/design.jl")
include("evaluation/concordance.jl")
include("evaluation/quadrature.jl")
include("evaluation/montecarlo.jl")
include("optimize/objective.jl")
include("optimize/weights.jl")
include("scenarios/scenario.jl")
include("scenarios/redundancy.jl")
include("synthesis.jl")
include("plots.jl")
include("data/tealbook.jl")

export SkewT, SkewTFit, fit_skewt, PercentileTilt, ScoreTilt, tilt, tilting_ess
export EvaluationDesign, EvaluationMethod, Quadrature, MonteCarlo, captured_mass, discretize, emr, ess
export SynthesisWeights, default_epsilon, synthesis_weights
export Scenario, scenario_density, backstop, redundant
export SynthesisResult, synthesize, summary_table, mixture
export plot_densities, plot_densities!, plot_cdfs, plot_cdfs!, plot_synthesis, plot_scenarios

end # module ScenarioSynthesis
