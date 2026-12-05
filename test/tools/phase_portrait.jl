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

    @testset "3-neuron CTRNN (tutorial 4.3): bounded time, the right attractors" begin
        # With Attractors.jl's automatic time step (about 0.6 here, a seventh of the period) the
        # recurrence search at (w, s) = (-16.67, 1.667) ran for more than 15 minutes; the automatic
        # step can also throw a BoundsError when several searches run on threads at once.
        ctrnn(w, s) = Dict{String, Any}(
            "states" => _pp_box(["y1", "y2", "y3"], -25, 25),
            "parameters" => [Dict("name" => "w", "min" => -20, "max" => 0, "value" => w),
                             Dict("name" => "s", "min" => 0, "max" => 10, "value" => s),
                             Dict("name" => "theta", "min" => 0, "max" => 20, "value" => 10)],
            "rhs" => ["-y1 + s/(1 + exp(-(y1 + theta))) + w/(1 + exp(-(y3 + theta)))",
                      "-y2 + s/(1 + exp(-(y2 + theta))) + w/(1 + exp(-(y1 + theta)))",
                      "-y3 + s/(1 + exp(-(y3 + theta))) + w/(1 + exp(-(y2 + theta)))"])
        pp(w, s) = _pp_test_json(call("phase_portrait", Dict{String, Any}("model" => ctrnn(w, s))))
        # one travelling-wave cycle around the saddle (period 4.339 by collocation, see limit_cycle)
        t = @elapsed s1 = pp(-16.67, 1.667)
        @test t < 120
        a = only(s1["attractors"])
        @test a["type"] == "periodic" && a["basin_fraction"] ≈ 1
        @test a["period"] ≈ 4.339 rtol = 1e-2
        @test only(s1["equilibria"])["stability"] == "saddle"
        @test s1["settings"]["recurrence_time_step"] < 0.2   # capped by the saddle's oscillation frequency
        # bistable: rest and oscillation (period 22.30)
        s2 = pp(-15.83, 8.333)
        @test sort([a["type"] for a in s2["attractors"]]) == ["fixed_point", "periodic"]
        @test only(filter(a -> a["type"] == "periodic", s2["attractors"]))["period"] ≈ 22.30 rtol = 1e-2
        @test only(filter(a -> a["type"] == "fixed_point", s2["attractors"]))["matched_equilibrium"]["stability"] == "stable"
        # the symmetric rest state and its three rotated asymmetric ones
        s3 = pp(-15.0, 9.583)
        @test length(s3["attractors"]) == 4 && all(a -> a["type"] == "fixed_point", s3["attractors"])
        @test all(a -> a["matched_equilibrium"]["stability"] == "stable", s3["attractors"])
        @test count(e -> e["stability"] == "stable", s3["equilibria"]) == 4
        @test sum(a["basin_fraction"] for a in s3["attractors"]) ≈ 1
        # several portraits at once, as the server runs tool calls on threads
        t = @elapsed rs = fetch.([Threads.@spawn call("phase_portrait", Dict{String, Any}("model" => ctrnn(w, 1.667)))
                                  for w in (-20.0, -19.0, -18.0, -17.0, -16.67, -15.0)])
        @test all(r -> r isa Vector, rs)
        @test all(r -> only(_pp_test_json(r)["attractors"])["type"] == "periodic", rs)
        @test t < 180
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
