# Hopf normal form (Stuart–Landau): for mu > 0 a stable cycle of radius √mu and period 2π;
# its nontrivial Floquet multiplier is exp(-2 mu T) = exp(-4π mu). For mu < 0 the origin is stable.
function _cycle_test_model(mu)
    Dict{String, Any}(
        "states" => [Dict("name" => "x", "min" => -2, "max" => 2), Dict("name" => "y", "min" => -2, "max" => 2)],
        "parameters" => [Dict("name" => "mu", "min" => -1, "max" => 1, "value" => mu)],
        "rhs" => ["mu*x - y - x*(x^2 + y^2)", "x + mu*y - y*(x^2 + y^2)"])
end

@testset "limit_cycle" begin
    @testset "cycle at mu = 1" begin
        r = call("limit_cycle", Dict{String, Any}("model" => _cycle_test_model(1.0), "mesh_intervals" => 20, "max_points" => 25))
        @test r["found"] === true
        @test r["period"] ≈ 2π atol = 1e-6
        @test r["stable"] === true && r["stability"] == "stable"
        μ = sort(r["floquet_multipliers"]; rev = true)
        @test μ[1] ≈ 1 atol = 1e-6
        @test μ[2] ≈ exp(-4π) rtol = 1e-3
        o = r["orbit"]
        @test length(o["x"]) == length(o["y"]) == length(o["t"]) <= 25
        @test hypot.(o["x"], o["y"]) ≈ ones(length(o["x"])) atol = 1e-6
        @test o["t"][1] == 0 && o["t"][end] ≈ r["period"]
        @test r["amplitude"]["x"]["max"] ≈ 1 atol = 1e-3
        @test r["amplitude"]["y"]["min"] ≈ -1 atol = 1e-3
        @test r["parameters"] == Dict("mu" => 1.0)
    end

    @testset "branch in mu: radius √mu" begin
        r = call("limit_cycle", Dict{String, Any}("model" => _cycle_test_model(0.5), "parameter" => "mu",
                                                  "initial_state" => Dict("x" => 0.3), "mesh_intervals" => 20, "max_points" => 30))
        @test r["found"] === true
        @test r["amplitude"]["x"]["max"] ≈ sqrt(0.5) atol = 1e-3
        br = r["branch"]
        @test r["branch_parameter"] == "mu"
        @test 10 <= length(br) <= 30
        P = [b["parameter_value"] for b in br]
        @test minimum(P) < 0.05 && maximum(P) ≈ 1
        @test all(b -> b["period"] ≈ 2π, br)
        @test all(b -> b["stable"] === true, br)
        far = filter(b -> b["parameter_value"] > 0.05, br)
        @test [b["amplitude"]["x"]["max"] for b in far] ≈ sqrt.([b["parameter_value"] for b in far]) rtol = 2e-3
        @test any(s -> occursin("Hopf", s), r["branch_special_points"])
    end

    @testset "fold of cycles" begin
        # r' = mu r + r^3 - r^5: stable and unstable cycles meet at mu = -1/4 (r² = 1/2);
        # the unstable one shrinks into the origin at a subcritical Hopf point mu = 0
        m = Dict{String, Any}(
            "states" => [Dict("name" => "x", "min" => -2, "max" => 2), Dict("name" => "y", "min" => -2, "max" => 2)],
            "parameters" => [Dict("name" => "mu", "min" => -1, "max" => 1, "value" => 0.0)],
            "rhs" => ["mu*x - y + x*(x^2 + y^2) - x*(x^2 + y^2)^2", "x + mu*y + y*(x^2 + y^2) - y*(x^2 + y^2)^2"])
        r = call("limit_cycle", Dict{String, Any}("model" => m, "parameter" => "mu", "initial_state" => Dict("x" => 0.5),
                                                  "mesh_intervals" => 20))
        @test r["found"] === true && r["stable"] === true
        @test r["amplitude"]["x"]["max"] ≈ 1 atol = 1e-3
        @test minimum(b["parameter_value"] for b in r["branch"]) ≈ -0.25 atol = 5e-3
        @test any(b -> b["stable"] === false, r["branch"])
        @test any(s -> occursin("fold of cycles", s), r["branch_special_points"])
        @test any(s -> occursin("Hopf", s), r["branch_special_points"])
    end

    @testset "no cycle for mu < 0" begin
        r = call("limit_cycle", Dict{String, Any}("model" => _cycle_test_model(-0.5), "mesh_intervals" => 20))
        @test r isa Dict && r["found"] === false
        @test occursin("converged to an equilibrium", r["message"])
    end

    @testset "argument errors" begin
        r = call("limit_cycle", Dict{String, Any}("model" => _cycle_test_model(0.5), "parameter" => "nu"))
        @test r.is_error
        r = call("limit_cycle", Dict{String, Any}("model" => _cycle_test_model(0.5), "initial_state" => Dict("z" => 1)))
        @test r.is_error
    end
end
