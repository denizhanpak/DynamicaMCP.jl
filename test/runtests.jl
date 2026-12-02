using DynamicaMCP
using DynamicaMCP: parse_model, TOOLS
using Dynamica
using Test

# A tool by name, and a call that returns the handler's result (a Dict, or a CallToolResult on error).
tool(name) = only(filter(t -> t.name == name, TOOLS))
call(name, args) = tool(name).handler(args)

const CUBIC = Dict{String, Any}(
    "states" => [Dict("name" => "x", "min" => -5, "max" => 5)],
    "parameters" => [Dict("name" => "c", "min" => -5, "max" => 5, "value" => 0),
                     Dict("name" => "d", "min" => -5, "max" => 5, "value" => 5)],
    "rhs" => ["-x^3 + d*x + c"])

@testset "DynamicaMCP" begin
    @testset "server" begin
        s = DynamicaMCP.server()
        @test length(s.tools) == length(TOOLS)
        @test allunique(t.name for t in TOOLS)
    end

    @testset "parse_model" begin
        m = parse_model(CUBIC)
        @test statenames(m) == [:x] && paramnames(m) == [:c, :d]
        @test m.p == (c = 0.0, d = 5.0)
        @test m.f([1.0], m.p) ≈ [4.0]
        @test_throws ArgumentError parse_model(merge(CUBIC, Dict("rhs" => ["run(`ls`)"])))
        @test_throws ArgumentError parse_model(merge(CUBIC, Dict("rhs" => ["y + 1"])))
        @test_throws DimensionMismatch parse_model(merge(CUBIC, Dict("rhs" => ["x", "x"])))
        @test_throws ArgumentError parse_model(merge(CUBIC, Dict("states" => [Dict("name" => "u", "min" => -1, "max" => 1)])))
    end

    for f in readdir(joinpath(@__DIR__, "tools"); join = true)
        include(f)
    end
end
