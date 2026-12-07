# The figures of the case study of Adrian, Giannone, Luciani and West (2026), "Risks and
# Uncertainty in Monetary Policy", redrawn with the package (the numbers are the paper's):
#
#   figure3   December 2007: each of the two references, the baseline and the scenario densities;
#   figure4   December 2007: the synthesis against each reference;
#   figure5   December 2018, growth: each of the two references, the baseline and the scenarios;
#   figure6   December 2018, growth: the synthesis against each reference;
#   figure7   December 2018, growth and core PCE inflation: reference, baseline and scenarios,
#             variable by variable;
#   figure8   the joint reference with the point forecasts, and with the joint baseline;
#   figure9   the joint synthesis against the joint reference.
#
# Figures 1 and 2 of the paper are reproductions of Federal Reserve exhibits and are not redrawn.
#
# The synthesis drawn is the mixture with the maximum-likelihood weights, as in the paper's
# figures; its tables report the posterior mode (methodology §14, item 13). Against the Tealbook
# reference of 2018 the maximum-likelihood weights are all on the baseline, so in Figure 6 the
# synthesis is the baseline.
#
# The curves are exact densities. For two variables the lines are the outlines of the regions of
# highest density that hold 5, 25, 50, 75 and 95 percent of the probability, as the paper's
# captions say; the paper shades the regions of the reference, and here they are outlined, in
# dashes. They are not the paper's regions: the authors' code holds each probability of the mass
# inside the plotting box, which holds 97% of the reference, so that its "95 percent" region holds
# 92% and is narrower (growth from -2.52 to 6.26, here from -3.44 to 7.00; methodology §14,
# item 14). Figure 8 marks with a hollow point the scenario the paper leaves out as too close to
# the baseline.
#
# Usage, from the root of the repository (the plotting packages are in the docs environment):
#
#   julia --project=docs scripts/risks_figures.jl                 # PNG files into ./figures
#   julia --project=docs scripts/risks_figures.jl out/dir pdf     # directory, format (png, pdf, svg)

using CairoMakie
using Distributions
using ScenarioSynthesis

const RU = ScenarioSynthesis.RisksAndUncertainty

# Colours as in the package's own plots: reference in ink, baseline in blue, the synthesis in
# orange; the scenarios take the colours that are left.
const INK = "#191919"
const GREY = "#8a8a8a"
const BLUE = "#257de0"
const ORANGE = "#f47230"
const SCENARIO_COLOURS = ["#00a37a", "#b44fc4", "#d9a400", "#e0457b", "#5b5bd6", "#8a5a2b"]

const REGIONS = (0.05, 0.25, 0.5, 0.75, 0.95)
# Where the joint densities are evaluated, wide enough to hold the largest region, and what the
# panels show.
const JOINT_RANGE = ((-12.0, 14.0), (-2.0, 6.0))
const JOINT_VIEW = ((-4.5, 8.0), (-0.3, 4.3))

# The baseline of the paper: the 70 percent interval centred on the staff forecast.
symmetric(target) = fit_skewt(target; fixed = (location = last(target)[2], shape = 0, dof = 50)).distribution

"The densities of December 2018: the two references for growth, and the joint ones."
function densities_2018()
    data = RU.dec2018
    growth = fit_skewt(data.outlook_at_risk).distribution
    tealbook = fit_skewt(data.tealbook_risk; fixed = (dof = data.tealbook_risk_dof,)).distribution
    probs, cpi = data.outlook_at_risk_cpi
    core = RU.core_pce_percentiles(cpi, data.var_quantiles.cpi, data.var_quantiles.core_pce;
                                   shift = last(data.baseline_inflation)[2] - data.cpi_projection)
    inflation = fit_skewt(probs => core; fixed = (dof = data.inflation_dof,)).distribution
    baseline = symmetric(data.baseline)
    return (; growth, tealbook, baseline,
            reference = GaussianCopulaDistribution([growth, inflation], data.correlation),
            joint_baseline = GaussianCopulaDistribution([baseline, symmetric(data.baseline_inflation)],
                                                        data.correlation))
end

# The synthesis the paper's figures draw: the maximum-likelihood mixture.
synthesis_density(result) = mixture(result; weights = :mle)

# One panel of reference, baseline and scenario densities.
function inputs_panel!(ax, reference, baseline, scenarios; limits)
    plot_densities!(ax, "Reference" => reference; limits, color = INK)
    plot_densities!(ax, "Baseline" => baseline; limits, color = BLUE, linestyle = :dashdot)
    for (k, (name, d)) in enumerate(scenarios)
        plot_densities!(ax, name => d; limits, color = SCENARIO_COLOURS[k], linestyle = :dash, linewidth = 1.5)
    end
    ylims!(ax; low = 0)
    return ax
end

# Two panels, one for each reference, with the same baseline and scenarios, and one legend.
function inputs_figure(references, baseline, scenarios; limits, xlabel)
    fig = Figure(; size = (1100, 520))
    named = [s.name => scenario_density(baseline, s) for s in scenarios]
    axes = [Axis(fig[1, column]; title, xlabel, ylabel = column == 1 ? "Density" : "")
            for (column, (title, _)) in enumerate(references)]
    for (ax, (_, reference)) in zip(axes, references)
        inputs_panel!(ax, reference, baseline, named; limits)
    end
    linkyaxes!(axes...)
    Legend(fig[2, 1:2], axes[1]; orientation = :horizontal, nbanks = 2, framevisible = false)
    return fig
end

# Two panels, one for each reference: the reference, the baseline and the synthesis against it.
function synthesis_figure(references, baseline, scenarios; limits, xlabel)
    fig = Figure(; size = (1100, 480))
    axes = Axis[]
    for (column, (title, reference)) in enumerate(references)
        result = synthesize(reference, baseline, scenarios; backstop = false)
        ax = Axis(fig[1, column]; title, xlabel, ylabel = column == 1 ? "Density" : "")
        plot_densities!(ax, "Reference" => reference; limits, color = INK)
        plot_densities!(ax, "Baseline" => baseline; limits, color = BLUE, linestyle = :dashdot, linewidth = 1.5)
        plot_densities!(ax, "Synthesis" => synthesis_density(result); limits, color = ORANGE)
        ylims!(ax; low = 0)
        push!(axes, ax)
    end
    linkyaxes!(axes...)
    Legend(fig[2, 1:2], axes[1]; orientation = :horizontal, framevisible = false)
    return fig
end

references_2007() = ["Blackbook reference" => RU.dec2007.blackbook,
                     "Survey of Professional Forecasters reference" => RU.dec2007.spf]
references_2018(d = densities_2018()) = ["Outlook-at-Risk reference" => d.growth,
                                         "Tealbook reference" => d.tealbook]

"December 2007: each reference with the baseline and the six scenarios, moved to their forecasts."
figure3() = inputs_figure(references_2007(), symmetric(RU.dec2007.baseline), RU.dec2007.scenarios;
                          limits = (-6, 8), xlabel = "Real GDP growth in 2008, percent")

"December 2007: the synthesis against each reference."
figure4() = synthesis_figure(references_2007(), symmetric(RU.dec2007.baseline), RU.dec2007.scenarios;
                             limits = (-6, 8), xlabel = "Real GDP growth in 2008, percent")

"December 2018, growth: each reference with the baseline and the four scenarios."
function figure5()
    d = densities_2018()
    return inputs_figure(references_2018(d), d.baseline, RU.dec2018.scenarios;
                         limits = (-4, 8), xlabel = "Real GDP growth in 2019, percent")
end

"December 2018, growth: the synthesis against each reference."
function figure6()
    d = densities_2018()
    return synthesis_figure(references_2018(d), d.baseline, RU.dec2018.scenarios;
                            limits = (-4, 8), xlabel = "Real GDP growth in 2019, percent")
end

"""
    figure7()

December 2018, the two variables one at a time: the reference, the baseline and the five
scenarios of the joint analysis, for growth and for core PCE inflation.
"""
function figure7()
    d = densities_2018()
    data = RU.dec2018
    scenarios = [s.name => scenario_density(d.joint_baseline, s) for s in data.joint_scenarios]
    fig = Figure(; size = (1100, 520))
    axes = Axis[]
    for (k, (variable, limits)) in enumerate(zip(data.variables, ((-4, 8), (-0.5, 4.5))))
        ax = Axis(fig[1, k]; title = variable, xlabel = "Percent", ylabel = k == 1 ? "Density" : "")
        inputs_panel!(ax, d.reference.marginals[k], d.joint_baseline.marginals[k],
                      [name => joint.marginals[k] for (name, joint) in scenarios]; limits)
        push!(axes, ax)
    end
    Legend(fig[2, 1:2], axes[1]; orientation = :horizontal, nbanks = 2, framevisible = false)
    return fig
end

# An axis for the two variables, showing the part of the range where the densities are.
function joint_axis(position; title)
    variables = RU.dec2018.variables
    ax = Axis(position; title, xlabel = variables[1] * ", percent", ylabel = variables[2] * ", percent")
    xlims!(ax, JOINT_VIEW[1]...)
    ylims!(ax, JOINT_VIEW[2]...)
    return ax
end

reference_regions!(ax, reference) =
    plot_contours!(ax, reference; probs = REGIONS, limits = JOINT_RANGE, npoints = 300, color = GREY,
                   linestyle = :dash, linewidth = 1.5)

"""
    figure8()

The joint reference of December 2018 by its regions of highest density. On the left with the
point forecasts of the baseline and of the scenarios; on the right with the joint baseline.
"""
function figure8()
    d = densities_2018()
    data = RU.dec2018
    fig = Figure(; size = (1100, 560))

    left = joint_axis(fig[1, 1]; title = "Baseline and scenarios as point forecasts")
    reference_regions!(left, d.reference)
    scatter!(left, [median(m) for m in d.joint_baseline.marginals]...; color = BLUE, markersize = 15,
             label = "Baseline")
    for (k, s) in enumerate(data.joint_scenarios)
        forecast = [median(m) for m in scenario_density(d.joint_baseline, s).marginals]
        scatter!(left, forecast...; color = SCENARIO_COLOURS[k], markersize = 13, label = s.name)
    end
    for (name, forecast) in data.joint_excluded
        scatter!(left, forecast...; color = :white, strokecolor = INK, strokewidth = 1.5, markersize = 11,
                 label = name * " (left out)")
    end

    right = joint_axis(fig[1, 2]; title = "Baseline as a joint distribution")
    reference_regions!(right, d.reference)
    plot_contours!(right, d.joint_baseline; probs = REGIONS, limits = JOINT_RANGE, npoints = 300, color = BLUE)

    Legend(fig[2, 1], left; orientation = :horizontal, nbanks = 4, framevisible = false)
    Legend(fig[2, 2],
           [LineElement(; color = GREY, linestyle = :dash, linewidth = 1.5), LineElement(; color = BLUE, linewidth = 2)],
           ["Reference", "Baseline"]; orientation = :horizontal, framevisible = false)
    return fig
end

"The joint synthesis of December 2018 against the joint reference."
function figure9()
    d = densities_2018()
    data = RU.dec2018
    result = synthesize(d.reference, d.joint_baseline, data.joint_scenarios; backstop = false,
                        variables = data.variables)
    fig = Figure(; size = (640, 600))
    ax = joint_axis(fig[1, 1]; title = "Scenario synthesis")
    reference_regions!(ax, d.reference)
    plot_contours!(ax, synthesis_density(result); probs = REGIONS, limits = JOINT_RANGE, npoints = 300, color = ORANGE)
    Legend(fig[2, 1],
           [LineElement(; color = GREY, linestyle = :dash, linewidth = 1.5), LineElement(; color = ORANGE, linewidth = 2)],
           ["Reference", "Synthesis"]; orientation = :horizontal, framevisible = false)
    return fig
end

"All the figures, as `name => figure`."
figures() = ["figure3" => figure3(), "figure4" => figure4(), "figure5" => figure5(), "figure6" => figure6(),
             "figure7" => figure7(), "figure8" => figure8(), "figure9" => figure9()]

function main(args = ARGS; io = stdout)
    directory = length(args) >= 1 ? args[1] : "figures"
    format = length(args) >= 2 ? args[2] : "png"
    mkpath(directory)
    for (name, fig) in figures()
        file = joinpath(directory, "risks_" * name * "." * format)
        save(file, fig)
        println(io, file)
    end
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
