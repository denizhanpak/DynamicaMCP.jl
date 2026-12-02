@testset "equilibria" begin
    re(z) = z["re"]
    im(z) = z["im"]

    @testset "cubic x' = -x^3 + 5x" begin
        r = call("equilibria", Dict{String, Any}("model" => CUBIC))
        @test r["parameters"] == Dict("c" => 0.0, "d" => 5.0)
        @test r["count"] == 3
        eqs = r["equilibria"]
        @test [e["state"]["x"] for e in eqs] ≈ [-√5, 0, √5] atol = 1e-9
        @test [e["stability"] for e in eqs] == ["stable", "unstable", "stable"]
        @test all(e -> e["type"] == "node", eqs)
        # f'(x) = -3x^2 + 5: -10 at ±√5, 5 at 0
        @test [re(only(e["eigenvalues"])) for e in eqs] ≈ [-10, 5, -10] atol = 1e-8
        @test all(e -> im(only(e["eigenvalues"])) == 0, eqs)
        @test !haskey(eqs[1], "eigenvectors")
    end

    @testset "no equilibria in the box" begin
        box = merge(CUBIC, Dict("states" => [Dict("name" => "x", "min" => 3, "max" => 5)]))
        r = call("equilibria", Dict{String, Any}("model" => box))
        @test r["count"] == 0 && isempty(r["equilibria"])
    end

    @testset "damped Duffing: saddle and two stable foci" begin
        duffing = Dict{String, Any}(
            "states" => [Dict("name" => "x", "min" => -2, "max" => 2), Dict("name" => "y", "min" => -2, "max" => 2)],
            "parameters" => [Dict("name" => "k", "min" => 0, "max" => 1, "value" => 0.5)],
            "rhs" => ["y", "x - x^3 - k*y"])
        eqs = call("equilibria", Dict{String, Any}("model" => duffing))["equilibria"]
        @test length(eqs) == 3
        @test [e["state"]["x"] for e in eqs] ≈ [-1, 0, 1] atol = 1e-9
        @test all(e -> abs(e["state"]["y"]) < 1e-9, eqs)
        @test [e["stability"] for e in eqs] == ["stable", "saddle", "stable"]
        @test [e["type"] for e in eqs] == ["spiral", "node", "spiral"]
        # at (±1, 0): λ = -1/4 ± i√(2 - 1/16); at the origin: λ = -1/4 ± √(1 + 1/16)
        λ = eqs[3]["eigenvalues"]
        @test re.(λ) ≈ [-0.25, -0.25] && sort(im.(λ)) ≈ [-√(2 - 1 / 16), √(2 - 1 / 16)]
        @test re.(eqs[2]["eigenvalues"]) ≈ [-0.25 - √(1 + 1 / 16), -0.25 + √(1 + 1 / 16)]
    end

    @testset "linear saddle with eigenvectors" begin
        saddle = Dict{String, Any}(
            "states" => [Dict("name" => "x", "min" => -1, "max" => 1), Dict("name" => "y", "min" => -1, "max" => 1)],
            "rhs" => ["x", "-2*y"])
        r = call("equilibria", Dict{String, Any}("model" => saddle, "eigenvectors" => true))
        @test isempty(r["parameters"])
        e = only(r["equilibria"])
        @test e["state"] == Dict("x" => 0.0, "y" => 0.0)  # -0.0 == 0.0
        @test e["stability"] == "saddle"
        @test re.(e["eigenvalues"]) ≈ [-2, 1]
        # stable direction is y, unstable is x
        @test [abs(re(z)) for z in e["eigenvectors"][1]] ≈ [0, 1]
        @test [abs(re(z)) for z in e["eigenvectors"][2]] ≈ [1, 0]
    end

    @testset "errors" begin
        bad = call("equilibria", Dict{String, Any}("model" => merge(CUBIC, Dict("rhs" => ["-x^3 + q"]))))
        @test bad isa DynamicaMCP.CallToolResult && bad.is_error
        @test occursin("unknown name", only(bad.content)["text"])  # MCP stores content as Dicts
        @test call("equilibria", Dict{String, Any}("model" => CUBIC, "tol" => -1)).is_error
    end
end
