using TestItemRunner

const ROOT = dirname(@__DIR__)

# Only the files of this test directory are read: JuliaTestItems.toml, at the root, keeps
# the runner out of every other directory. That matters for a copy of the repository inside
# it (a git worktree under .claude/, say): the runner reads all test snippets and modules
# before it filters the items, and those of the copy, with the same names, would replace
# ours. The filter below checks the items once more; the trailing separator keeps out a
# sibling directory such as test_old/.
const TESTDIR = joinpath(ROOT, "test", "")

# Optional selection through the environment:
#   TI_TAGS=core,skewt   items carrying at least one of these tags
#   TI_NAME=Aqua         items whose name contains this text
const TAGS = Symbol.(filter(!isempty, strip.(split(get(ENV, "TI_TAGS", ""), ','))))
const NAME = get(ENV, "TI_NAME", "")

# A selection that matches nothing is most likely misspelt (`replicaton`, `:core`, `Core`), and
# the run would pass with no item at all. The tags seen and the items selected are counted, and
# the run fails when a tag in TI_TAGS has no item or when nothing is selected.
const SEEN = Set{Symbol}()
const SELECTED = Ref(0)

function selected(ti)
    startswith(ti.filename, TESTDIR) || return false
    union!(SEEN, ti.tags)
    keep = (isempty(TAGS) || any(in(ti.tags), TAGS)) && (isempty(NAME) || occursin(NAME, ti.name))
    SELECTED[] += keep
    return keep
end

@run_package_tests filter = selected

unknown = setdiff(TAGS, SEEN)
isempty(unknown) ||
    error("TI_TAGS names tags that no test item has: ", join(unknown, ", "), ". The tags are: ",
          join(sort!(collect(SEEN)), ", "))
SELECTED[] > 0 ||
    error("no test item matches TI_TAGS = \"", get(ENV, "TI_TAGS", ""), "\" and TI_NAME = \"", NAME, "\"")
