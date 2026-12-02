_pp_test_json(r) = DynamicaMCP.ModelContextProtocol.JSON3.read(r[2].text, Dict{String, Any})

_pp_box(names, lo, hi) = [Dict("name" => n, "min" => lo, "max" => hi) for n in names]

@testset "phase_portrait" begin
    @testset "bistable: two fixed points, saddle manifolds, nullclines" begin
        # x' = x - x^3, y' = -y: stable nodes at (±1, 0), a saddle at the origin whose stable
        # manifold x = 0 separates the two basins
        m = Dict{String, Any}("states" => _pp_box(["x", "y"], -2, 2), "rhs" => ["x - x^3", "-y"])
        path = joinpath(mktempdir(), "pp.png")
        r = call("phase_portrait", Dict{String, Any}("model" => m, "nullclines" => true, "stable_manifolds" => true,
                                                     "unstable_manifolds" => true, "save_path" => path))
        @test r isa Vector && r[1] isa DynamicaMCP.ModelContextProtocol.ImageContent
        @test isfile(path) && filesize(path) > 1000
        s = _pp_test_json(r)
        @test s["attractor_count"] == 2
        A = s["attractors"]
        @test all(a -> a["type"] == "fixed_point", A)
        @test sort([a["point"]["x"] for a in A]) ≈ [-1, 1] atol = 1e-6
        @test all(a -> abs(a["point"]["y"]) < 1e-6, A)
        @test all(a -> abs(a["basin_fraction"] - 0.5) < 0.1, A)
        @test sum(a["basin_fraction"] for a in A) ≈ 1
        @test all(a -> a["matched_equilibrium"]["stability"] == "stable", A)
        @test s["diverging_fraction"] == 0
        @test sort([e["stability"] for e in s["equilibria"]]) == ["saddle", "stable", "stable"]
        sm = only(s["saddle_manifolds"])
        @test sort(sm["drawn"]) == ["stable", "unstable"]
        @test isempty(s["notes"])
        @test s["plotted_states"] == ["x", "y"]
    end

    @testset "Stuart-Landau: one limit cycle of radius 1" begin
        m = Dict{String, Any}(
            "states" => _pp_box(["x", "y"], -2, 2),
            "parameters" => [Dict("name" => "mu", "min" => -1, "max" => 1, "value" => 1.0)],
            "rhs" => ["mu*x - y - x*(x^2 + y^2)", "x + mu*y - y*(x^2 + y^2)"])
        s = _pp_test_json(call("phase_portrait", Dict{String, Any}("model" => m, "stable_manifolds" => true)))
        a = only(s["attractors"])
        @test a["type"] == "periodic"
        @test a["period"] ≈ 2π rtol = 1e-2
        @test abs(a["lyapunov_exponent"]) < 0.01   # ≈ 0 on a limit cycle
        @test a["basin_fraction"] ≈ 1
        @test hypot(a["point"]["x"], a["point"]["y"]) ≈ 1 atol = 1e-3
        @test a["extent"]["x"]["max"] ≈ 1 atol = 1e-3
        @test a["extent"]["y"]["min"] ≈ -1 atol = 1e-3
        @test only(s["equilibria"])["stability"] == "unstable"
        @test any(n -> occursin("no saddle", n), s["notes"])
    end

    lorenz = Dict{String, Any}(
        "states" => [Dict("name" => "x", "min" => -30, "max" => 30), Dict("name" => "y", "min" => -30, "max" => 30),
                     Dict("name" => "z", "min" => 0, "max" => 60)],
        "parameters" => [Dict("name" => "sigma", "min" => 0, "max" => 20, "value" => 10),
                         Dict("name" => "rho", "min" => 0, "max" => 50, "value" => 28),
                         Dict("name" => "beta", "min" => 0, "max" => 5, "value" => 8 / 3)],
        "rhs" => ["sigma*(y - x)", "x*(rho - z) - y", "x*y - beta*z"])

    @testset "Lorenz: one complex attractor, 3D" begin
        s = _pp_test_json(call("phase_portrait", Dict{String, Any}("model" => lorenz, "unstable_manifolds" => true,
                                                                   "nullclines" => true)))
        a = only(s["attractors"])
        @test a["type"] == "complex"
        @test a["basin_fraction"] ≈ 1
        @test a["extent"]["z"]["max"] > 40 && a["extent"]["x"]["min"] < -15 && a["extent"]["x"]["max"] > 15
        @test s["plotted_states"] == ["x", "y", "z"]
        @test length(s["equilibria"]) == 3
        # only the origin has a 1D unstable manifold; C± have 2D unstable manifolds
        @test count(sm -> sm["drawn"] == ["unstable"], s["saddle_manifolds"]) == 1
        @test a["lyapunov_exponent"] > 0.5   # ≈ 0.9 for these parameters
    end

    @testset "Lorenz: a near-return of the chaotic orbit is not called a limit cycle" begin
        # with these parameter names the recurrence test alone reported a cycle; the Lyapunov check must override it
        renamed = merge(lorenz, Dict{String, Any}(
            "parameters" => [Dict("name" => "s", "min" => 0, "max" => 20, "value" => 10),
                             Dict("name" => "r", "min" => 0, "max" => 50, "value" => 28),
                             Dict("name" => "b", "min" => 0, "max" => 5, "value" => 8 / 3)],
            "rhs" => ["s*(y - x)", "x*(r - z) - y", "x*y - b*z"]))
        a = only(_pp_test_json(call("phase_portrait", Dict{String, Any}("model" => renamed)))["attractors"])
        @test a["type"] == "complex"
        @test !haskey(a, "period")
    end

    @testset "projection: nullclines skipped with a note" begin
        s = _pp_test_json(call("phase_portrait", Dict{String, Any}("model" => lorenz, "states" => ["x", "z"],
                                                                   "nullclines" => true, "n_samples" => 50)))
        @test s["plotted_states"] == ["x", "z"]
        @test any(n -> occursin("nullclines skipped", n), s["notes"])
    end

    @testset "argument errors" begin
        m = Dict{String, Any}("states" => _pp_box(["x", "y"], -2, 2), "rhs" => ["x - x^3", "-y"])
        @test call("phase_portrait", Dict{String, Any}("model" => m, "states" => ["x", "w"])).is_error
        @test call("phase_portrait", Dict{String, Any}("model" => m, "n_samples" => 0)).is_error
        @test call("phase_portrait", Dict{String, Any}("model" => m, "nullclines" => "yes")).is_error
        @test call("phase_portrait", Dict{String, Any}("model" => m, "grid_points" => 3)).is_error
        @test call("phase_portrait", Dict{String, Any}("model" => m, "grid_points" => 5000)).is_error
        @test call("phase_portrait", Dict{String, Any}("model" => m, "n_samples" => 10^9)).is_error
        @test call("phase_portrait", Dict{String, Any}("model" => m, "save_path" => "/tmp/pp.txt")).is_error
        one = Dict{String, Any}("states" => _pp_box(["x"], -2, 2), "rhs" => ["x - x^3"])
        @test call("phase_portrait", Dict{String, Any}("model" => one)).is_error
    end
end
