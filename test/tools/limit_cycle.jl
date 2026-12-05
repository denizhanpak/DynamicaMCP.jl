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
        @test isempty(r["cycle_ends"])   # no period blow-up on this branch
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

    @testset "single loop: the branch ends where the closed form says" begin
        # The cycle born at the Hopf point s = 0 ends at a homoclinic loop at s = 1 - √(1 - w²) for
        # |w| < √3/2, and at a SNIC on the fold s = w² - 1/4 for |w| > √3/2. On a fixed collocation
        # mesh the branch ran past the homoclinic end (to s = 0.137 at w = 0.5) or wandered back
        # (to s = 0.104), with spurious period doublings on the way.
        loop(s, w) = Dict{String, Any}(
            "states" => [Dict("name" => "x", "min" => -2, "max" => 2), Dict("name" => "y", "min" => -2, "max" => 2)],
            "parameters" => [Dict("name" => "s", "min" => -0.5, "max" => 1.5, "value" => s),
                             Dict("name" => "w", "min" => -1.2, "max" => 1.2, "value" => w)],
            "rhs" => ["x*(s + x - (x^2 + y^2)) - 3*y*(w - y)", "y*(s + x - (x^2 + y^2)) + 3*x*(w - y)"])
        for (w, s0, kind, exact, tol) in ((0.5, 0.05, "homoclinic", 1 - sqrt(1 - 0.5^2), 1e-6),
                                          (1.0, 0.3, "snic", 1.0^2 - 1 / 4, 1e-6),
                                          (0.8, 0.2, "homoclinic", 1 - sqrt(1 - 0.8^2), 1e-4))
            r = call("limit_cycle", Dict{String, Any}("model" => loop(s0, w), "parameter" => "s"))
            @test r["found"] === true
            e = only(r["cycle_ends"])
            @test e["kind"] == kind
            @test abs(e["parameter_value"] - exact) < tol
            # the error estimate is honest, up to the collocation error (about 1e-10 with 40 mesh intervals)
            @test abs(e["parameter_value"] - exact) <= e["error_estimate"] + 1e-8
            @test abs(e["last_parameter_value"] - exact) < 0.01 && e["last_period"] > 0.9 * 10 * r["period"]
            @test length(e["equilibria"]) == 1
            kind == "snic" && @test e["equilibria"][1]["x"] ≈ 0.5 atol = 1e-6   # the saddle-node at (1/2, w)
            P = [b["parameter_value"] for b in r["branch"]]
            @test maximum(P) <= exact + 1e-6           # does not run past the end
            @test 0 <= minimum(P) < 0.01                # starts at the Hopf point s = 0
            notes = r["branch_special_points"]
            @test any(n -> startswith(n, "Hopf bifurcation"), notes)
            @test count(n -> occursin(kind == "snic" ? "SNIC" : "homoclinic bifurcation", n), notes) == 1
            @test !any(n -> occursin(kind == "snic" ? "homoclinic" : "SNIC", n), notes)
            @test !any(n -> occursin("period doubling", n) || occursin("Neimark", n) || occursin("fold of cycles", n), notes)
        end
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
