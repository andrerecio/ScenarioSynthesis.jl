# The result tables of Adrian, Giannone, Luciani and West (2025), "Scenario Synthesis and
# Macroeconomic Risk" (Tables 4, 5 and 6), computed three ways and set against the published
# numbers:
#
#   exact        densities fitted to the published percentiles, tilts in closed form, quadrature
#                — what the package does by default, with no sampling error;
#   Monte Carlo  the same densities evaluated on draws from the reference (`MonteCarlo`);
#   authors'     the procedure of the authors' replication files: the tilts are estimated on a
#                sample from the baseline, and the percentiles come from resampling. Repeated
#                several times, it shows how much of a published digit is sampling error.
#
# Usage, from the root of the repository:
#
#   julia --project=. scripts/replicate_paper.jl                # 10^6 draws, 8 runs; a few minutes
#   julia --project=. scripts/replicate_paper.jl 200000 4       # draws, runs
#
# See docs/method/methodology.md, §8 for the procedure and §10 for the tables.

using ScenarioSynthesis
using Distributions
using Printf
using Random

const TB = ScenarioSynthesis.Tealbook

const COLUMNS = ["P15", "P50", "P85", "ET%", "IS%", "EMR", "MLE", "Mode"]
const DECIMALS = [1, 1, 1, 1, 1, 2, 2, 2]              # as printed in the paper
const REPORTED = [0.15, 0.50, 0.85]

# Published tables (methodology §10.4): one row for each component, then the synthesis under the
# maximum-likelihood weights and under the posterior-mode weights. NaN where the paper is blank.
const BLANK = NaN
const TABLE4_2007 = [ 0.1  1.3  2.5  100.0  62.6  0.41  0.31  0.27
                     -0.1  0.9  2.3   94.3  57.4  0.40  0.00  0.02
                     -1.0 -0.4  2.0   28.7  30.9  0.36  0.08  0.08
                      0.3  1.7  2.7   92.6  65.4  0.42  0.00  0.04
                      0.4  1.9  2.9   84.3  65.2  0.42  0.31  0.27
                      0.0  1.2  2.5   99.5  61.3  0.41  0.00  0.02
                      0.2  1.6  2.6   97.1  64.8  0.41  0.00  0.03
                     -1.0  1.4  2.9   56.4  67.2  0.43  0.31  0.27
                     -0.2  1.4  2.7  BLANK  71.5  0.43  BLANK BLANK
                     -0.2  1.4  2.7  BLANK  71.2  0.43  BLANK BLANK]
const TABLE4_2018 = [ 1.2  2.4  3.9  100.0  88.5  0.47  0.74  0.64
                     -1.0 -0.6  3.1    0.6   8.4  0.35  0.04  0.04
                      1.4  3.1  4.4   84.6  67.5  0.45  0.00  0.04
                      0.7  1.5  3.4   69.4  70.3  0.45  0.13  0.11
                      0.8  1.6  3.5   75.3  74.5  0.46  0.02  0.10
                     -1.0  1.6  4.4    2.1  37.9  0.43  0.07  0.08
                      0.9  2.2  3.8  BLANK  91.4  0.48  BLANK BLANK
                      0.9  2.2  3.8  BLANK  90.9  0.48  BLANK BLANK]
const TABLE5_2018 = [ 1.2  2.4  3.9  100.0  77.7  0.49  1.00  0.89
                     -1.0 -0.6  3.1    0.6   0.8  0.33  0.00  0.01
                      1.4  3.1  4.4   84.7  51.0  0.47  0.00  0.05
                      0.7  1.5  3.4   69.6  56.3  0.44  0.00  0.02
                      0.8  1.6  3.5   75.4  61.3  0.45  0.00  0.02
                     -1.0  1.6  4.4    2.1   3.2  0.40  0.00  0.01
                      1.2  2.4  3.9  BLANK  77.7  0.49  BLANK BLANK
                      1.2  2.4  3.9  BLANK  76.1  0.49  BLANK BLANK]
const TABLE6_2007 = [ 0.1  1.3  2.5  100.0  62.6  0.41  0.30  0.26
                     -0.2  1.0  2.2   92.3  57.2  0.39  0.00  0.01
                     -1.5 -0.3  0.9   20.0  31.6  0.32  0.10  0.11
                      0.5  1.7  2.9   90.1  65.9  0.42  0.00  0.07
                      0.7  1.9  3.1   79.3  66.1  0.42  0.30  0.26
                      0.0  1.2  2.4   99.4  61.2  0.40  0.00  0.01
                      0.4  1.6  2.8   96.0  65.0  0.42  0.00  0.03
                     -1.5  1.4  3.1   27.7  62.4  0.43  0.30  0.26
                     -0.3  1.4  2.8  BLANK  73.0  0.44  BLANK BLANK
                     -0.3  1.4  2.8  BLANK  72.7  0.44  BLANK BLANK]

"""
    cases()

The four published tables: for each, the reference and the baseline fitted to the published
percentiles, the percentiles that define each alternative scenario, and the published numbers.
"""
function cases()
    d07, d18 = TB.dec2007, TB.dec2018
    fit_baseline(data) = fit_skewt(data.baseline; fixed = (dof = 50,)).distribution
    fit_reference(targets) = fit_skewt(targets).distribution
    medians(data) = [s.spec.values[1] for s in data.scenarios]
    names(data) = ["Baseline"; [s.name for s in data.scenarios]; "Backstop";
                   "Synthesis (maximum likelihood)"; "Synthesis (posterior mode)"]
    return [(title = "Table 4, December 2007: medians, Outlook-at-Risk reference",
             reference = fit_reference(d07.outlook_at_risk), baseline = fit_baseline(d07),
             inputs = last(d07.baseline), medians = medians(d07), band = false, names = names(d07),
             published = TABLE4_2007),
            (title = "Table 4, December 2018: medians, Outlook-at-Risk reference",
             reference = fit_reference(d18.outlook_at_risk), baseline = fit_baseline(d18),
             inputs = last(d18.baseline), medians = medians(d18), band = false, names = names(d18),
             published = TABLE4_2018),
            (title = "Table 5, December 2018: medians, Tealbook reference",
             reference = fit_reference(d18.tealbook_risk), baseline = fit_baseline(d18),
             inputs = last(d18.baseline), medians = medians(d18), band = false, names = names(d18),
             published = TABLE5_2018),
            (title = "Table 6, December 2007: P15, P50 and P85, Outlook-at-Risk reference",
             reference = fit_reference(d07.outlook_at_risk), baseline = fit_baseline(d07),
             inputs = last(d07.baseline), medians = medians(d07), band = true, names = names(d07),
             published = TABLE6_2007)]
end

# The scenarios of a case for `synthesize`: a median alone, or a median with the baseline's band.
function scenarios(case)
    return [case.band ? Scenario(name; median, band = (0.15, 0.85)) : Scenario(name; median)
            for (name, median) in zip(case.names[2:(end - 3)], case.medians)]
end

# A result of the package in the layout of the published tables.
function table(result::SynthesisResult)
    t = summary_table(result)
    number(x) = ismissing(x) ? NaN : Float64(x)
    return hcat(t.P15, t.P50, t.P85, 100 .* number.(t.tilting_ess), 100 .* t.ess, t.emr,
                number.(t.mle), number.(t.mode))
end

# ---------------------------------------------------------------------------------------------
# The authors' procedure (AGLW_main.m; methodology §8.1)
# ---------------------------------------------------------------------------------------------

# Interval of `v` between the targets: 1 up to and including the first, …, q + 1 above the last.
interval(values, v) = searchsortedfirst(values, v)

# Tilt of a sample `x` from the baseline to the targets: the factor by which each interval is
# reweighted, and the effective sample size of those weights. The authors find the tilting vector
# by twenty Newton steps on the sample; with indicator scores the solution is this ratio of the
# target probability of each interval to the share of the sample in it.
#
# An interval with a target probability and no draw has no tilt, and is an error. Its factor was
# Inf: the scenario row came out with the percentiles of the baseline (a median of +0.14 for a
# target of -3, on 50 draws), an ET% of 0 and a weight, or the design refused a reference draw
# in it with "component masses must be finite and non-negative". The December 2018 scenarios of
# Table 4 met it at 200 draws in 28 runs of 40; at the default of a million draws no interval is
# empty.
function sample_tilt(x, probs, values)
    target = diff([0.0; probs; 1.0])
    share = zeros(length(target))
    for v in x
        share[interval(values, v)] += 1
    end
    for k in eachindex(share)
        (share[k] == 0 && target[k] > 0) || continue
        where = k == 1 ? "at or below $(values[1])" :
                k > length(values) ? "above $(values[end])" : "in ($(values[k - 1]), $(values[k])]"
        error("none of the $(length(x)) baseline draws is $where, to which the targets $values at " *
              "$probs give a probability of $(target[k]): the sample cannot be tilted to them. " *
              "Use more draws")
    end
    share ./= length(x)
    return target ./ share, inv(sum(target .^ 2 ./ share))
end

# The reported percentiles of a sample as MATLAB's `prctile` computes them, which the authors' code
# calls: the order statistics placed at probabilities (i − 1/2) / n and interpolated linearly,
# type 5 of Hyndman and Fan. Julia's default places them at (i − 1) / (n − 1), type 7: the 15th
# percentile of [1, 2, 3, 4] is 1.1 in MATLAB and 1.45 by default in Julia.
percentiles(x) = quantile(x, REPORTED; alpha = 0.5, beta = 0.5)

# `n` draws with replacement from `values`, with probabilities proportional to `weights`.
function resample(rng, values, weights)
    cumulative = cumsum(weights)
    n = length(values)
    return [values[min(n, searchsortedfirst(cumulative, rand(rng) * cumulative[end]))] for _ in 1:n]
end

"""
    authors_procedure(case; n, rng)

One run of the Monte Carlo procedure of the paper as coded in the authors' replication files, on
`n` draws, in the layout of the published tables:

1. a sample `y` from the reference and a sample `x` from the baseline;
2. baseline weights on `y`, proportional to the ratio of the two densities;
3. for each scenario, the tilt estimated on `x`, its percentiles from a resample of `x`, and its
   weights on `y` as the baseline weights times the tilt;
4. the backstop, tilted to the lowest P15, the median P50 and the highest P85 of those resamples;
5. the weights that maximise the sample expected misclassification rate, and the percentiles of
   the synthesis from a resample of `y`.

Only step 5 uses the package beyond its densities: the weights are found by `synthesis_weights`
instead of MATLAB's `fmincon`. Sample percentiles are MATLAB's, as `percentiles` computes them.
"""
function authors_procedure(case; n::Integer, rng::AbstractRNG)
    reference, baseline = case.reference, case.baseline
    y = rand(rng, reference, n)
    x = rand(rng, baseline, n)
    w0 = exp.(logpdf.(baseline, y) .- logpdf.(reference, y))
    w0 ./= sum(w0)

    J = length(case.medians)
    K = J + 2                                          # baseline, scenarios, backstop
    W = Matrix{Float64}(undef, n, K)
    W[:, 1] = w0
    out = fill(NaN, K + 2, 8)
    out[1, 1:3] = percentiles(x)
    out[1, 4] = 100.0

    function add!(row, probs, values)
        factor, tilting_ess = sample_tilt(x, probs, values)
        out[row, 1:3] = percentiles(resample(rng, x, [factor[interval(values, v)] for v in x]))
        out[row, 4] = 100 * tilting_ess
        w = [w0[i] * factor[interval(values, y[i])] for i in 1:n]
        W[:, row] = w ./ sum(w)
        return nothing
    end
    for (j, median) in enumerate(case.medians)
        if case.band        # the baseline's distances from its median, (6.5)
            add!(j + 1, REPORTED, median .+ (case.inputs .- case.inputs[2]))
        else
            add!(j + 1, [0.5], [median])
        end
    end
    alternatives = out[2:(J + 1), 1:3]
    add!(K, REPORTED, [minimum(alternatives[:, 1]), Distributions.median(alternatives[:, 2]),
                       maximum(alternatives[:, 3])])

    design = EvaluationDesign(y, fill(1 / n, n), W)
    mle = synthesis_weights(design; epsilon = 0)
    mode = synthesis_weights(design)
    out[1:K, 5] = 100 .* ess(design)
    out[1:K, 6] = emr(design)
    out[1:K, 7] = mle.weights
    out[1:K, 8] = mode.weights
    for (row, weights) in ((K + 1, mle), (K + 2, mode))
        out[row, 1:3] = percentiles(resample(rng, y, W * weights.weights))
        out[row, 5] = 100 * weights.ess
        out[row, 6] = weights.emr
    end
    return out
end

# ---------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------

"""
    replicate(case; n = 10^6, runs = 8, seed = 2025)

The table of `case` computed the three ways described at the top of this file. Returns the
published table, the exact one, the one from the Monte Carlo evaluator, and the tables of each
run of the authors' procedure (a `rows × 8 × runs` array).
"""
function replicate(case; n::Integer = 10^6, runs::Integer = 8, seed::Integer = 2025)
    exact = table(synthesize(case.reference, case.baseline, scenarios(case)))
    sampled = table(synthesize(case.reference, case.baseline, scenarios(case);
                               method = MonteCarlo(n; rng = Xoshiro(seed))))
    authors = cat((authors_procedure(case; n, rng = Xoshiro(seed + r)) for r in 1:runs)...; dims = 3)
    return (; case.title, case.names, case.published, exact, sampled, authors)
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
tables of the second paper, in `scripts/replicate_risks.jl`.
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

cell(x, decimals) = isnan(x) ? "" : @sprintf("%.*f", decimals, round(x; digits = decimals) + 0.0)

function print_table(io, names, values; decimals = DECIMALS)
    width = maximum(textwidth, names)
    for (i, name) in enumerate(names)
        print(io, "  ", rpad(name, width))
        for c in 1:8
            print(io, lpad(cell(values[i, c], decimals[c]), 8))
        end
        println(io)
    end
    return nothing
end

function report(io, r; n, runs)
    width = maximum(textwidth, r.names)
    header = "  " * rpad("", width) * join(lpad.(COLUMNS, 8))
    lowest = dropdims(minimum(r.authors; dims = 3); dims = 3)
    highest = dropdims(maximum(r.authors; dims = 3); dims = 3)
    average = dropdims(sum(r.authors; dims = 3); dims = 3) ./ runs

    println(io, "\n", "="^length(header), "\n", r.title, "\n", "="^length(header))
    for (label, values) in (("Published", r.published),
                            ("Exact: quadrature, tilts in closed form", r.exact),
                            ("Monte Carlo evaluator, $n draws, tilts in closed form", r.sampled),
                            ("Authors' procedure, average of $runs runs of $n draws", average))
        println(io, "\n", label, "\n", header)
        print_table(io, r.names, values)
    end

    # Largest distance from the published table, column by column, and the spread of the runs.
    gap(values) = [maximum(x -> isnan(x) ? 0.0 : abs(x), values[:, c] .- r.published[:, c]) for c in 1:8]
    spread = [maximum(x -> isnan(x) ? 0.0 : x, highest[:, c] .- lowest[:, c]) for c in 1:8]
    println(io, "\nLargest difference from the published table, by column\n", header)
    extra = DECIMALS .+ 1
    print_table(io, ["exact", "Monte Carlo evaluator", "authors' procedure, average",
                     "authors' procedure, widest range"],
                permutedims(hcat(gap(r.exact), gap(r.sampled), gap(average), spread)); decimals = extra)

    # The effective sample size relative to the reference is where the three differ most.
    println(io, "\nIS% in detail", " "^(width - 11), join(lpad.(["published", "exact", "evaluator", "authors'",
                                                                "lowest", "highest"], 11)))
    for i in axes(r.published, 1)
        println(io, "  ", rpad(r.names[i], width),
                join(lpad.(cell.([r.published[i, 5], r.exact[i, 5], r.sampled[i, 5], average[i, 5],
                                  lowest[i, 5], highest[i, 5]], 1), 11)))
    end

    same, close, far = agreement(r.published, r.exact)
    println(io, "\nOf the ", same + close + far, " published numbers, the exact computation gives ", same,
            " to the printed digit, ", close, " within one unit of the last digit, ", far, " further away.")

    # Published entries that the authors' procedure does not account for: further from the
    # average of the runs than three of their standard deviations, allowing for rounding.
    deviation = sqrt.(dropdims(sum(abs2, r.authors .- average; dims = 3); dims = 3) ./ max(runs - 1, 1))
    outside = String[]
    for c in 1:8, i in axes(r.published, 1)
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
                runs, " runs of the authors' procedure, allowing for rounding.")
    else
        println(io, "Published entries more than three standard deviations from the average of the ",
                runs, " runs of the authors' procedure:")
        foreach(line -> println(io, line), outside)
    end
    return nothing
end

function main(args = ARGS; io = stdout)
    n = length(args) >= 1 ? parse(Int, args[1]) : 10^6
    runs = length(args) >= 2 ? parse(Int, args[2]) : 8
    println(io, "Scenario Synthesis and Macroeconomic Risk: Tables 4 to 6")
    println(io, "ET%: effective sample size relative to the baseline; IS%: relative to the reference;")
    println(io, "EMR: expected misclassification rate; MLE, Mode: maximum-likelihood and posterior-mode weights.")
    total = [0, 0, 0]
    for (k, case) in enumerate(cases())
        r = replicate(case; n, runs, seed = 2025 + 100k)
        report(io, r; n, runs)
        total .+= agreement(r.published, r.exact)
    end
    println(io, "\nAll four tables: of the ", sum(total), " published numbers, the exact computation gives ",
            total[1], " to the printed digit, ", total[2], " within one unit of the last digit, ", total[3],
            " further away.")
    return nothing
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
