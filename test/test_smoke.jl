@testitem "Aqua" tags = [:aqua] begin
    using Aqua
    Aqua.test_all(ScenarioSynthesis)
end

@testitem "package loads" tags = [:core] begin
    @test ScenarioSynthesis isa Module
    @test pkgversion(ScenarioSynthesis) isa VersionNumber
end

@testitem "Test runner: a copy of the repository inside it is not read" tags = [:core] begin
    # A mock package with this repository's runtests.jl and JuliaTestItems.toml, a copy of
    # itself under .claude/worktrees/ whose snippet and module have the names of the main
    # ones, and a sibling directory test_old/. The runner reads every snippet and module it
    # finds before it filters the items, so the copy's would replace the main ones.
    root = pkgdir(ScenarioSynthesis)
    config = joinpath(root, "JuliaTestItems.toml")
    @test isfile(config)
    mock = mktempdir()
    copy = joinpath(mock, ".claude", "worktrees", "copy")
    for dir in (mock, copy)
        mkpath(joinpath(dir, "test"))
        write(joinpath(dir, "Project.toml"),
              "name = \"MockPackage\"\nuuid = \"6b1e3c2a-9f4d-4c1b-8e2a-1d2c3b4a5f60\"\n")
        cp(joinpath(root, "test", "runtests.jl"), joinpath(dir, "test", "runtests.jl"))
        isfile(config) && cp(config, joinpath(dir, "JuliaTestItems.toml"))
    end
    shared(value) = """
        @testsnippet Shared begin
            VALUE = :$value
        end
        @testmodule SharedModule begin
            const VALUE = :$value
        end
        """
    write(joinpath(mock, "test", "test_a.jl"), shared("main") * """
        @testitem "snippet" setup = [Shared] default_imports = false begin
            using Test
            @test VALUE === :main
            touch(joinpath(dirname(@__DIR__), "ran_snippet"))
        end
        @testitem "module" setup = [SharedModule] default_imports = false begin
            using Test
            @test SharedModule.VALUE === :main
            touch(joinpath(dirname(@__DIR__), "ran_module"))
        end
        """)
    write(joinpath(copy, "test", "test_a.jl"), shared("copy"))
    mkpath(joinpath(mock, "test_old"))
    write(joinpath(mock, "test_old", "test_b.jl"), """
        @testitem "outside test" default_imports = false begin
            using Test
            @test false
        end
        """)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())
           $(joinpath(mock, "test", "runtests.jl"))`
    cmd = addenv(cmd, "TI_TAGS" => "", "TI_NAME" => "")
    mock_tests_pass = success(pipeline(cmd; stdout = devnull, stderr = devnull))
    @test mock_tests_pass
    @test isfile(joinpath(mock, "ran_snippet"))
    @test isfile(joinpath(mock, "ran_module"))

    # A selection that matches nothing fails the run instead of passing with no item: a tag no
    # item has, and a name no item contains.
    for (tags, name, says) in (("snipet", "", "no test item has: snipet"), ("", "no such item", "no test item matches"))
        selection = addenv(cmd, "TI_TAGS" => tags, "TI_NAME" => name)
        log = joinpath(mock, "selection.log")
        @test !success(pipeline(selection; stdout = devnull, stderr = log))
        @test occursin(says, read(log, String))
    end
end
