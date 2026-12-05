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

@run_package_tests filter = ti -> startswith(ti.filename, TESTDIR) &&
                                  (isempty(TAGS) || any(in(ti.tags), TAGS)) &&
                                  (isempty(NAME) || occursin(NAME, ti.name))
