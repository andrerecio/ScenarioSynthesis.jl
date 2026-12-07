# The result tables of Adrian, Giannone, Luciani and West (2026), "Risks and Uncertainty in
# Monetary Policy", computed two ways and set against the published numbers:
#
#   exact      the densities of the paper — references fitted to percentiles or taken from the
#              authors' files, a symmetric baseline, scenarios as the baseline moved to their
#              forecasts — evaluated by quadrature, on a grid for two variables: what the
#              package does by default, with no sampling error;
#   on draws   the procedure of the paper: draws from the reference and importance weights from
#              the densities, which are known in closed form. Repeated several times with
#              different draws, it shows how much of a published digit is sampling error.
#
# The paper has three result tables with five panels, one for each reference: December 2007
# against the Blackbook and against the Survey of Professional Forecasters, December 2018 growth
# against the Outlook-at-Risk and against the Tealbook's own assessment, and December 2018
# growth and core inflation jointly. The tables of skew-t parameters are printed first.
#
# On each sample the weights are the exact optimum for that sample. The authors' optimiser stops
# at its default tolerances, which is one more source of difference in a published weight.
#
# Usage, from the root of the repository:
#
#   julia --project=. scripts/replicate_risks.jl                # 10^6 draws, 4 runs
#   julia --project=. scripts/replicate_risks.jl 200000 8       # draws, runs
#
# See docs/method/methodology.md, §12 for the method, §13 for the inputs and the tables, and §14
# for where the text of the paper, its tables and its code differ.

using ScenarioSynthesis
using Distributions
using Printf
using Random

const RU = ScenarioSynthesis.RisksAndUncertainty

const COLUMNS = ["ESS%", "EMR", "Weight"]
const DECIMALS = [1, 3, 3]                             # as printed in the paper

# Published tables (methodology §13.4): one row for each component — effective sample size
# relative to the reference, expected misclassification rate, posterior-mode weight — then the
# synthesis, which has no weight.
const BLANK = NaN
const BLACKBOOK_2007 = [57.9 0.396 0.238
                        54.0 0.383 0.009
                        37.1 0.313 0.238
                        61.5 0.407 0.238
                        62.7 0.410 0.238
                        56.9 0.393 0.011
                        60.3 0.404 0.027
                        69.3 0.430 BLANK]
const SPF_2007 = [61.1 0.419 0.313
                  47.4 0.379 0.007
                  14.3 0.221 0.013
                  76.7 0.456 0.313
                  83.2 0.469 0.313
                  57.1 0.408 0.009
                  71.0 0.443 0.031
                  74.5 0.452 BLANK]
const OAR_2018 = [90.6 0.481 0.476
                  15.5 0.229 0.069
                  62.7 0.434 0.153
                  79.2 0.465 0.133
                  83.0 0.471 0.169
                  96.0 0.492 BLANK]
const TVMR_2018 = [91.8 0.493 0.871
                    0.2 0.137 0.003
                   62.9 0.464 0.086
                   33.3 0.426 0.018
                   39.9 0.438 0.022
                   88.6 0.491 BLANK]
const JOINT_2018 = [69.5 0.459 0.376
                    13.1 0.225 0.060
                    48.2 0.415 0.152
                    17.3 0.347 0.006
                    60.8 0.444 0.030
                    70.1 0.462 0.376
                    79.9 0.477 BLANK]

# The baseline of the paper: the 70 percent interval centred on the staff forecast, no skewness,
# 50 degrees of freedom, the scale from the width of the interval.
symmetric(target) = fit_skewt(target; fixed = (location = last(target)[2], shape = 0, dof = 50)).distribution

"""
    densities()

The reference and baseline densities of the paper, as the package builds them: for each date
the baseline, and each reference under the name the paper gives it. For December 2018 also the
inflation reference, from the percentiles of CPI inflation converted to core PCE inflation, and
the joint reference and baseline.
"""
function densities()
    d07, d18 = RU.dec2007, RU.dec2018
    growth = fit_skewt(d18.outlook_at_risk).distribution
    probs, cpi = d18.outlook_at_risk_cpi
    core = RU.core_pce_percentiles(cpi, d18.var_quantiles.cpi, d18.var_quantiles.core_pce;
                                   shift = last(d18.baseline_inflation)[2] - d18.cpi_projection)
    inflation = fit_skewt(probs => core; fixed = (dof = d18.inflation_dof,)).distribution
    baseline18 = symmetric(d18.baseline)
    inflation_baseline = symmetric(d18.baseline_inflation)
    return (dec2007 = (baseline = symmetric(d07.baseline), blackbook = d07.blackbook, spf = d07.spf),
            dec2018 = (baseline = baseline18, outlook_at_risk = growth,
                       tealbook_risk = fit_skewt(d18.tealbook_risk;
                                                 fixed = (dof = d18.tealbook_risk_dof,)).distribution,
                       inflation = inflation, inflation_baseline = inflation_baseline,
                       core_pce_percentiles = probs => core,
                       joint = GaussianCopulaDistribution([growth, inflation], d18.correlation),
                       joint_baseline = GaussianCopulaDistribution([baseline18, inflation_baseline],
                                                                   d18.correlation)))
end

"""
    cases()

The five panels of the published tables: for each, the reference, the baseline, the scenarios
and the published numbers.
"""
function cases()
    d07, d18 = RU.dec2007, RU.dec2018
    d = densities()
    names(scenarios) = ["Baseline"; [s.name for s in scenarios]; "Synthesis"]
    return [(title = "December 2007, growth: Blackbook reference",
             reference = d.dec2007.blackbook, baseline = d.dec2007.baseline, scenarios = d07.scenarios,
             names = names(d07.scenarios), published = BLACKBOOK_2007),
            (title = "December 2007, growth: Survey of Professional Forecasters reference",
             reference = d.dec2007.spf, baseline = d.dec2007.baseline, scenarios = d07.scenarios,
             names = names(d07.scenarios), published = SPF_2007),
            (title = "December 2018, growth: Outlook-at-Risk reference",
             reference = d.dec2018.outlook_at_risk, baseline = d.dec2018.baseline, scenarios = d18.scenarios,
             names = names(d18.scenarios), published = OAR_2018),
            (title = "December 2018, growth: Tealbook reference",
             reference = d.dec2018.tealbook_risk, baseline = d.dec2018.baseline, scenarios = d18.scenarios,
             names = names(d18.scenarios), published = TVMR_2018),
            (title = "December 2018, growth and core PCE inflation: Outlook-at-Risk reference",
             reference = d.dec2018.joint, baseline = d.dec2018.joint_baseline,
             scenarios = d18.joint_scenarios, names = names(d18.joint_scenarios), published = JOINT_2018)]
end

# A result of the package in the layout of the published tables. There is no backstop in them.
synthesis(case; method = Quadrature()) =
    synthesize(case.reference, case.baseline, case.scenarios; backstop = false, method)

function table(result::SynthesisResult)
    return [hcat(100 .* ess(result.design), emr(result.design), result.mode.weights)
            100 * result.mode.ess result.mode.emr NaN]
end

"""
    agreement(published, values)

How many of the published numbers `values` reproduces: to the printed digit, within one unit of
the last printed digit, further away.

The distance is that between the published number and the unrounded value. "To the printed
digit" is half a unit of the last printed digit or less, ties included (with a margin of 1e-9 of
a unit for the rounding of the arithmetic), so that the published number is the value rounded
one way or the other: an unrounded input such as the median 0.95 counts as reproducing a
printed 0.9 as well as a 1.0. "Within one unit" is one unit or less. Inputs reproduced by
construction (scenario medians, bands) are counted with the rest. The same rule counts the
tables of the first paper, in `scripts/replicate_paper.jl`.
"""
function agreement(published, values)
    counts = [0, 0, 0]
    for c in axes(published, 2), i in axes(published, 1)
        isnan(published[i, c]) && continue
        distance = abs(values[i, c] - published[i, c]) * 10.0^DECIMALS[c]      # in units of the last digit
        counts[distance <= 0.5 + 1.0e-9 ? 1 : distance <= 1 + 1.0e-9 ? 2 : 3] += 1
    end
    return counts
end

"""
    replicate(case; n = 10^6, runs = 4, seed = 2026)

The table of `case` computed the two ways described at the top of this file. Returns the
published table, the exact one, the tables of each run on `n` draws from the reference (a
`rows × 3 × runs` array), and the residual divergence of the exact synthesis.
"""
function replicate(case; n::Integer = 10^6, runs::Integer = 4, seed::Integer = 2026)
    result = synthesis(case)
    sampled = cat((table(synthesis(case; method = MonteCarlo(n; rng = Xoshiro(seed + r)))) for r in 1:runs)...;
                  dims = 3)
    return (; case.title, case.names, case.published, exact = table(result), sampled,
            residual = residual_divergence(result), mle = result.mle.weights)
end

# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------

cell(x, decimals) = isnan(x) ? "" : @sprintf("%.*f", decimals, round(x; digits = decimals) + 0.0)

function print_table(io, names, values; decimals = DECIMALS, width = 9, label = maximum(textwidth, names))
    for (i, name) in enumerate(names)
        print(io, "  ", rpad(name, label))
        for c in axes(values, 2)
            print(io, lpad(cell(values[i, c], decimals[c]), width))
        end
        println(io)
    end
    return nothing
end

"The skew-t parameters printed in the paper next to those the tables are computed with."
function report_parameters(io)
    d = densities()
    printed07, printed18 = RU.dec2007.published, RU.dec2018.published
    rows = ["2007  Blackbook reference" => (printed07.blackbook, d.dec2007.blackbook),
            "2007  Survey reference" => (printed07.spf, d.dec2007.spf),
            "2007  Baseline" => (printed07.baseline, d.dec2007.baseline),
            "2018  Outlook-at-Risk reference" => (printed18.outlook_at_risk, d.dec2018.outlook_at_risk),
            "2018  Tealbook reference" => (printed18.tealbook_risk, d.dec2018.tealbook_risk),
            "2018  Baseline" => (printed18.baseline, d.dec2018.baseline)]
    label = maximum(textwidth ∘ first, rows)
    heading = ["location", "scale", "shape", "dof"]
    println(io, "\nSkew-t parameters: printed in the paper, and used here")
    println(io, "  ", rpad("", label), join(lpad.(heading, 9)), "   ", join(lpad.(heading, 9)))
    for (name, (printed, used)) in rows
        println(io, "  ", rpad(name, label), join((@sprintf("%9.1f", x) for x in params(printed))), "   ",
                join((@sprintf("%9.4f", x) for x in params(used))))
    end
    println(io, "  ", rpad("2018  Inflation reference", label), " "^36, "   ",
            join((@sprintf("%9.4f", x) for x in params(d.dec2018.inflation))))
    println(io, "  ", rpad("2018  Inflation baseline", label), " "^36, "   ",
            join((@sprintf("%9.4f", x) for x in params(d.dec2018.inflation_baseline))))
    println(io, "The references of 2007 are those of the authors' files; the others are fitted to the")
    println(io, "published percentiles, for inflation after their conversion from CPI to core PCE.")
    return nothing
end

function report(io, r; n, runs)
    label = maximum(textwidth, r.names)
    header = "  " * rpad("", label) * join(lpad.(COLUMNS, 9))
    lowest = dropdims(minimum(r.sampled; dims = 3); dims = 3)
    highest = dropdims(maximum(r.sampled; dims = 3); dims = 3)
    average = dropdims(sum(r.sampled; dims = 3); dims = 3) ./ runs

    println(io, "\n", "="^max(length(header), length(r.title)), "\n", r.title, "\n",
            "="^max(length(header), length(r.title)))
    for (title, values) in (("Published", r.published), ("Exact: quadrature", r.exact),
                            ("On draws from the reference: average of $runs runs of $n", average))
        println(io, "\n", title, "\n", header)
        print_table(io, r.names, values)
    end

    # Largest distance from the published table, column by column, and the spread of the runs.
    gap(values) = [maximum(x -> isnan(x) ? 0.0 : abs(x), values[:, c] .- r.published[:, c]) for c in 1:3]
    spread = [maximum(x -> isnan(x) ? 0.0 : x, highest[:, c] .- lowest[:, c]) for c in 1:3]
    println(io, "\nLargest difference from the published table, by column\n", header)
    print_table(io, ["exact", "on draws, average", "on draws, widest range"],
                permutedims(hcat(gap(r.exact), gap(average), spread)); decimals = DECIMALS .+ 1, label)

    # The effective sample size is the number a sample determines least.
    println(io, "\nESS% in detail", " "^(label - 12),
            join(lpad.(["published", "exact", "average", "lowest", "highest"], 11)))
    for i in axes(r.published, 1)
        println(io, "  ", rpad(r.names[i], label),
                join(lpad.(cell.([r.published[i, 1], r.exact[i, 1], average[i, 1], lowest[i, 1],
                                  highest[i, 1]], 2), 11)))
    end

    same, close, far = agreement(r.published, r.exact)
    println(io, "\nOf the ", same + close + far, " published numbers, the exact computation gives ", same,
            " to the printed digit, ", close, " within one unit of the last digit, ", far, " further away.")

    # Published entries that sampling does not account for: further from the average of the runs
    # than three of their standard deviations, allowing for rounding.
    deviation = sqrt.(dropdims(sum(abs2, r.sampled .- average; dims = 3); dims = 3) ./ max(runs - 1, 1))
    outside = String[]
    for c in 1:3, i in axes(r.published, 1)
        published = r.published[i, c]
        isnan(published) && continue
        half = 0.5 * 10.0^(-DECIMALS[c])
        abs(published - average[i, c]) <= 3 * deviation[i, c] + half && continue
        push!(outside, @sprintf("  %s, %s: published %s; runs %s to %s, average %s; exact %s", r.names[i],
                                COLUMNS[c], cell(published, DECIMALS[c]), cell(lowest[i, c], DECIMALS[c] + 1),
                                cell(highest[i, c], DECIMALS[c] + 1), cell(average[i, c], DECIMALS[c] + 1),
                                cell(r.exact[i, c], DECIMALS[c] + 1)))
    end
    if isempty(outside)
        println(io, "Every published entry is within three standard deviations of the average of the ",
                runs, " runs, allowing for rounding.")
    else
        println(io, "Published entries more than three standard deviations from the average of the ",
                runs, " runs:")
        foreach(line -> println(io, line), outside)
    end
    @printf(io, "Residual divergence of the synthesis, 0.5 − EMR: %.4f. Incompleteness, 100 − ESS%%: %.1f.\n",
            r.residual, 100 - r.exact[end, 1])
    println(io, "Maximum-likelihood weights: ", join((@sprintf("%.3f", w) for w in r.mle), "  "))
    return nothing
end

function main(args = ARGS; io = stdout)
    n = length(args) >= 1 ? parse(Int, args[1]) : 10^6
    runs = length(args) >= 2 ? parse(Int, args[2]) : 4
    println(io, "Risks and Uncertainty in Monetary Policy: the result tables")
    println(io, "ESS%: effective sample size relative to the reference; EMR: expected misclassification rate;")
    println(io, "Weight: posterior-mode weight, with the baseline required to weigh most and no backstop.")
    report_parameters(io)
    total = [0, 0, 0]
    for (k, case) in enumerate(cases())
        r = replicate(case; n, runs, seed = 2026 + 100k)
        report(io, r; n, runs)
        total .+= agreement(r.published, r.exact)
    end
    println(io, "\nAll five panels: of the ", sum(total), " published numbers, the exact computation gives ",
            total[1], " to the printed digit, ", total[2], " within one unit of the last digit, ", total[3],
            " further away.")
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
