using TestItemRunner

const ROOT = dirname(@__DIR__)

# Only the items of this test directory: a copy of the repository inside it (a git
# worktree under .claude/, say) has test files of its own, which the runner would find too.
const TESTDIR = joinpath(ROOT, "test")

# Optional selection through the environment:
#   TI_TAGS=core,skewt   items carrying at least one of these tags
#   TI_NAME=Aqua         items whose name contains this text
const TAGS = Symbol.(filter(!isempty, strip.(split(get(ENV, "TI_TAGS", ""), ','))))
const NAME = get(ENV, "TI_NAME", "")

@run_package_tests filter = ti -> startswith(ti.filename, TESTDIR) &&
                                  (isempty(TAGS) || any(in(ti.tags), TAGS)) &&
                                  (isempty(NAME) || occursin(NAME, ti.name))
