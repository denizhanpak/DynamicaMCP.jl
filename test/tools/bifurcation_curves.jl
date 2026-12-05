@testset "bifurcation_curves" begin
    quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

    @testset "cubic: fold curves and cusp" begin
        r = call("bifurcation_curves", Dict("model" => CUBIC, "parameters" => ["c", "d"], "max_points" => 15))
        @test r["parameters"] == ["c", "d"]
        folds = filter(c -> c["kind"] == "fold", r["curves"])
        @test !isempty(folds)
        @test !any(c -> c["kind"] == "hopf", r["curves"])
        pts = [p for c in folds for p in c["points"]]
        @test all(c -> length(c["points"]) <= 15 && c["total_points"] >= length(c["points"]), folds)
        # fold curves c = ±2(d/3)^(3/2), d ≥ 0
        @test all(p -> p["d"] >= -1e-6 && isapprox(abs(p["c"]), 2 * (max(p["d"], 0) / 3)^1.5; atol = 1e-4), pts)
        # both branches are present and reach the top of the range
        @test any(p -> p["c"] < -4 && p["d"] ≈ 5, pts) && any(p -> p["c"] > 4 && p["d"] ≈ 5, pts)
        cusp = only(filter(q -> q["kind"] == "cusp", r["codim2_points"]))
        @test hypot(cusp["c"], cusp["d"]) < 1e-2
        @test abs(cusp["state"]["x"]) < 1e-2
        # the downsampled curve keeps the cusp
        @test any(p -> hypot(p["c"] - cusp["c"], p["d"] - cusp["d"]) < 1e-9, pts)
        @test r["summary"]["codim2_points"]["cusp"] == 1
        @test r["summary"]["curves"]["fold"] == length(folds)
    end

    @testset "Bogdanov-Takens normal form" begin
        bt = Dict{String, Any}(
            "states" => [Dict("name" => "x", "min" => -2, "max" => 2), Dict("name" => "y", "min" => -2, "max" => 2)],
            "parameters" => [Dict("name" => "beta1", "min" => -1.5, "max" => 0.5),
                             Dict("name" => "beta2", "min" => -1, "max" => 1)],
            "rhs" => ["y", "beta1 + beta2*y + x^2 + x*y"])
        r = quiet(() -> call("bifurcation_curves", Dict("model" => bt, "parameters" => ["beta1", "beta2"])))
        q = only(filter(q -> q["kind"] == "bogdanov-takens", r["codim2_points"]))
        @test hypot(q["beta1"], q["beta2"]) < 1e-3
        @test hypot(q["state"]["x"], q["state"]["y"]) < 1e-3
        fold = [p for c in r["curves"] if c["kind"] == "fold" for p in c["points"]]
        hopf = [p for c in r["curves"] if c["kind"] == "hopf" for p in c["points"]]
        @test !isempty(fold) && !isempty(hopf)
        @test all(p -> abs(p["beta1"]) < 1e-6, fold)                                    # fold: beta1 = 0
        @test all(p -> p["beta2"] >= -1e-6 && isapprox(p["beta1"], -p["beta2"]^2; atol = 1e-5), hopf)  # Hopf: beta1 = -beta2², beta2 > 0
        @test r["summary"]["curves"]["hopf"] >= 1
        # lines along both parameters seed the curves, so the other order finds the same curves and point
        r2 = quiet(() -> call("bifurcation_curves", Dict("model" => bt, "parameters" => ["beta2", "beta1"])))
        @test r2["summary"] == r["summary"]
        q2 = only(filter(q -> q["kind"] == "bogdanov-takens", r2["codim2_points"]))
        @test hypot(q2["beta1"] - q["beta1"], q2["beta2"] - q["beta2"]) < 1e-6
    end

    @testset "errors" begin
        for ps in (["c"], ["c", "c"], ["c", "nope"], ["c", "d", "c"])
            r = quiet(() -> call("bifurcation_curves", Dict("model" => CUBIC, "parameters" => ps)))
            @test r isa DynamicaMCP.CallToolResult && r.is_error
        end
        r = quiet(() -> call("bifurcation_curves", Dict("model" => CUBIC, "parameters" => ["c", "d"], "max_points" => 1)))
        @test r isa DynamicaMCP.CallToolResult && r.is_error
    end
end
