# Builds the documentation site. From the root of the repository:
#
#   julia --project=docs -e 'using Pkg; Pkg.instantiate()'    # once
#   julia --project=docs docs/make.jl                         # into docs/build
#
# The examples in the pages are run, figures included, so the build is also a test of them.

using CairoMakie
using Documenter
using ScenarioSynthesis

CairoMakie.activate!(; type = "png", px_per_unit = 2)

const REPOSITORY = "github.com/andrerecio/ScenarioSynthesis.jl"

# The specification of the method is kept in docs/method, where it is read on GitHub and by
# whoever works on the code. The site shows the same text: a copy is made at each build, with
# the display formulas, written between double dollar signs, turned into the fenced blocks that
# Documenter understands, the links to its own sections turned into cross-references, and the
# links to files of the repository pointed at GitHub.
github_anchor(heading) = replace(replace(lowercase(heading), r"[^\p{L}\p{N} _-]" => ""), ' ' => '-')

function method_page()
    text = read(joinpath(@__DIR__, "method", "methodology.md"), String)
    # A display formula on one line with its dollar signs became a fenced block on one line,
    # which Julia's Markdown reads as inline code: it showed as "math\pi_{pf}=…".
    for (i, line) in enumerate(split(text, '\n'))
        occursin(r"\$\$.*\S.*\$\$", line) &&
            error("docs/method/methodology.md:$i: put the double dollar signs of a display formula on lines of their own")
    end
    text = replace(text, r"\$\$(.*?)\$\$"s => s"```math\1```")
    # Inline math that opens a paragraph or a list item, `$x$ …`, is read by Julia's Markdown as
    # a display formula, and the rest of the line becomes a paragraph of its own (five such lines
    # made 45 math blocks of 40). Written as ``x`` it stays inline. Within a paragraph it is
    # inline already.
    lines = split(text, '\n')
    for i in eachindex(lines)
        m = match(r"^(\s*(?:[-*+] |\d+\. )?)\$([^$]+)\$(.*)$", lines[i])
        m === nothing && continue
        opens = occursin(r"[-*+] |\d+\. ", m[1]) || i == 1 || isempty(strip(lines[i - 1])) ||
                endswith(strip(lines[i - 1]), "```")
        opens && (lines[i] = m[1] * "``" * m[2] * "``" * m[3])
    end
    text = join(lines, '\n')
    headings = Dict(github_anchor(m[1]) => m[1] for m in eachmatch(r"^#+ (.+)$"m, text))
    text = replace(text, r"\]\(#[^)]+\)" => function (link)
        anchor = link[4:(end - 1)]
        haskey(headings, anchor) ||
            error("docs/method/methodology.md links to a section that does not exist: #$anchor")
        return "](@ref \"" * headings[anchor] * "\")"
    end)
    text = replace(text, r"\]\((implementation\.md[^)]*)\)" =>
                             SubstitutionString("](https://$REPOSITORY/blob/main/docs/method/\\1)"))
    header = """
             ```@meta
             EditURL = "https://$REPOSITORY/blob/main/docs/method/methodology.md"
             ```

             """
    write(joinpath(@__DIR__, "src", "methodology.md"), header * text)
    return nothing
end
method_page()

makedocs(;
    sitename = "ScenarioSynthesis.jl",
    authors = "Andrea Recine",
    modules = [ScenarioSynthesis],
    # The canonical address of each page is its page in /stable/: the root of the site holds
    # only the redirect to it, and a page under the root (…/ScenarioSynthesis.jl/api/) is a 404.
    format = Documenter.HTML(; canonical = "https://andrerecio.github.io/ScenarioSynthesis.jl/stable",
                             edit_link = "main", prettyurls = get(ENV, "CI", "false") == "true",
                             size_threshold_ignore = ["methodology.md", "api.md"]),
    pages = ["Home" => "index.md",
             "The case study of the paper" => "case_study.md",
             "A new forecast round: November 2019" => "tealbook_2019.md",
             "The second paper: location shifts and two variables" => "risks_and_uncertainty.md",
             "Building blocks" => "guide.md",
             "The vector autoregression" => "bvar.md",
             "Plots" => "plots.md",
             "Method" => "methodology.md",
             "Reference" => "api.md"],
    checkdocs = :exports,
)

deploydocs(; repo = REPOSITORY * ".git", devbranch = "main", push_preview = false)
