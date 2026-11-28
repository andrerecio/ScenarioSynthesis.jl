@testitem "Aqua" tags = [:aqua] begin
    using Aqua
    Aqua.test_all(ScenarioSynthesis)
end

@testitem "package loads" tags = [:core] begin
    @test ScenarioSynthesis isa Module
    @test pkgversion(ScenarioSynthesis) isa VersionNumber
end
