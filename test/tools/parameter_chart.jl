_pc_json(r) = DynamicaMCP.ModelContextProtocol.JSON3.read(r[2].text, Dict{String, Any})

# region label of the single loop (model A, chart_regions.jl) → exact (stable eq, cycles, other)
const _pc_SIG = Dict("1 stable eq" => (1, 0, 0), "2 stable eq" => (2, 0, 0), "1 cycle" => (0, 1, 0),
                     "1 stable eq + 1 cycle" => (1, 1, 0))
const _pc_STAGES = ["curves", "cycle_ends", "regions", "drawing"]

@testset "parameter_chart" begin
    quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
    base = Dict{String, Any}("model" => _rg_A, "parameters" => ["s", "w"])

    @testset "single loop, every stage on (small)" begin
        path = joinpath(mktempdir(), "chart.png")
        r = call("parameter_chart", merge(base, Dict{String, Any}("grid" => 8, "sweep_lines" => 4, "save_path" => path)))
        @test r isa Vector && r[1] isa DynamicaMCP.ModelContextProtocol.ImageContent
        png = r[1].data
        @test png[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
        s = _pc_json(r)
        # a 720 px wide figure at 2 px per unit; the height grows with the caption
        @test DynamicaMCP.png_size(png) == (s["image"]["width"], s["image"]["height"])
        @test s["image"]["width"] == 1440 && 1500 <= s["image"]["height"] <= 1700
        @test s["saved_to"] == path && read(path) == png
        @test all(k -> s["stages"][k]["status"] == "ok" && s["stages"][k]["seconds"] >= 0, _pc_STAGES)
        @test s["seconds"] >= maximum(s["stages"][k]["seconds"] for k in _pc_STAGES)
        @test s["parameters"] == ["s", "w"] && isempty(s["fixed_parameters"])

        # the fold, the Hopf line s = 0 (two curves meeting at the origin) and the degenerate point at the
        # origin, where the Jacobian vanishes: a double zero, not a Bogdanov-Takens point
        @test s["curves"] == Dict("fold" => 1, "hopf" => 2)
        dz = only(s["codim2_points"])
        @test dz["kind"] == "double-zero" && dz["s"] == 0 && abs(dz["w"]) < 1e-3   # s computed as 4e-17
        # cycle ends from the sweep following s (lines w = ±1.1, ±0.367) and the one following w (lines
        # s = -0.45, 0, 0.45, 0.9): every point lies on its closed form, homoclinic on s = 1 - √(1 - w²) for
        # |w| < √3/2 and SNIC on the fold s = w² - 1/4 beyond (each run here has one or two points). Homoclinic
        # ends near the degenerate origin are extrapolated less accurately (5e-7 at w = ±0.367).
        ce = s["cycle_ends"]
        @test ce["points_by_kind"] == Dict("homoclinic" => 4, "snic" => 2)
        ends = [(run["kind"], q) for run in ce["runs"] for q in unique([run["from"], run["to"]])]
        @test length(ends) == 6
        for (kind, q) in ends
            @test kind == (abs(q["w"]) < sqrt(3) / 2 ? "homoclinic" : "snic")
            @test abs(q["s"] - (kind == "snic" ? q["w"]^2 - 1 / 4 : 1 - sqrt(1 - q["w"]^2))) < (kind == "snic" ? 1e-8 : 1e-5)
        end
        # which lines found them: w = ±0.367 following s, s = 0.45 (homoclinic) and 0.9 (SNIC) following w
        @test sort([q["w"] for (k, q) in ends if isapprox(q["s"], 1 - sqrt(1 - (1.1 - 2.2 / 3)^2); atol = 1e-8)]) ≈ [-1, 1] .* (1.1 - 2.2 / 3)
        @test count(((k, q),) -> q["s"] == 0.45 && k == "homoclinic", ends) == 2
        @test count(((k, q),) -> q["s"] == 0.9 && k == "snic", ends) == 2

        # regions: labels as the exact chart at each representative point, key for the regions marked by id
        R = s["regions"]
        @test issubset(Set(g["label"] for g in R), keys(_pc_SIG))
        @test issubset(["1 stable eq", "2 stable eq", "1 cycle"], [g["label"] for g in R])
        @test all(g -> _pc_SIG[g["label"]] == _rg_exactA(g["point"]["s"], g["point"]["w"]), R)
        @test sort([g["id"] for g in R]) == 1:length(R)
        @test 0.9 < sum(g["area_fraction"] for g in R) <= 1 + 1e-3
        marked = filter(g -> g["marked_by"] != "label", R)
        @test Set(keys(s["region_key"])) == Set(g["marked_by"] for g in marked) == Set("R$(g["id"])" for g in marked)
        @test all(g -> startswith(s["region_key"][g["marked_by"]], g["label"]), marked)
        @test s["settings"]["grid"] == 8 && s["settings"]["sweep_lines"] == 4 && s["settings"]["interior_grid"] == 3
        @test s["settings"]["cycle_ends"] === true && s["settings"]["regions"] === true && s["settings"]["max_period"] == 80
        @test s["settings"]["follow"] == "both"
    end

    @testset "stages turned off" begin
        s = _pc_json(call("parameter_chart", merge(base, Dict{String, Any}("cycle_ends" => false, "regions" => false))))
        @test s["stages"]["cycle_ends"] == Dict("status" => "off") && s["stages"]["regions"] == Dict("status" => "off")
        @test s["stages"]["curves"]["status"] == "ok" && s["curves"]["fold"] >= 1
        @test !haskey(s, "cycle_ends") && !haskey(s, "regions") && !haskey(s, "region_key")
        @test s["image"]["width"] == 1440

        s = _pc_json(call("parameter_chart", merge(base, Dict{String, Any}("cycle_ends" => false, "grid" => 6))))
        @test s["stages"]["regions"]["status"] == "ok" && !isempty(s["regions"]) && !haskey(s, "cycle_ends")

        # two lines per sweep: following s on w = ±1.1 the cycles reach the edge of the s range (no end);
        # following w, s = -0.45 has no cycle and on s = 0.9 the cycle ends at SNICs on the fold w = ±√(s + 1/4)
        s = _pc_json(call("parameter_chart", merge(base, Dict{String, Any}("regions" => false, "sweep_lines" => 2))))
        @test s["stages"]["cycle_ends"]["status"] == "ok" && !haskey(s, "regions")
        ce = s["cycle_ends"]
        @test ce["points_by_kind"] == Dict("snic" => 2) && all(r -> r["from"] == r["to"] && r["from"]["s"] == 0.9, ce["runs"])
        @test sort([r["from"]["w"] for r in ce["runs"]]) ≈ [-1, 1] .* sqrt(0.9 + 1 / 4) atol = 1e-8
        @test any(n -> occursin("following s: no cycle end found on any of the 2 lines w = -1.1 … 1.1", n), s["notes"])

        # the figure has a legend for the curve kinds even without cycle ends
        m = parse_model(_rg_A)
        bc = quiet(() -> bifurcation_curves(m, (:s, :w); interior_grid = 3))
        fig, key = DynamicaMCP._pc_figure(m, (:s, :w), bc, nothing, nothing)
        @test count(c -> c isa DynamicaMCP.CairoMakie.Legend, fig.content) == 1
        @test isempty(key)
    end

    @testset "a failing stage: the chart is drawn without it" begin
        # trajectories started at x < -4 hit sqrt of a negative number, so the region census throws
        one = Dict{String, Any}("states" => [Dict("name" => "x", "min" => -5, "max" => 5)],
                                "parameters" => [Dict("name" => "c", "min" => -1, "max" => 1), Dict("name" => "d", "min" => -1, "max" => 1)],
                                "rhs" => ["c + d*x - x^3 + 0*sqrt(x + 4)"])
        r = quiet(() -> call("parameter_chart", Dict{String, Any}("model" => one, "parameters" => ["c", "d"], "cycle_ends" => false,
                                                                  "interior_grid" => 0, "grid" => 5)))
        @test r isa Vector && r[1] isa DynamicaMCP.ModelContextProtocol.ImageContent
        s = _pc_json(r)
        @test s["stages"]["regions"]["status"] == "failed"
        @test occursin("DomainError", s["stages"]["regions"]["error"]) && occursin("sqrt", s["stages"]["regions"]["error"])
        @test s["stages"]["curves"]["status"] == "ok" && s["curves"]["fold"] >= 1     # the cusp's fold curve
        @test !haskey(s, "regions")
        @test any(n -> occursin("region stage failed", n), s["notes"])
    end

    @testset "argument errors (before any computation)" begin
        bad = [Dict("parameters" => ["s"]), Dict("parameters" => ["s", "nope"]), Dict("grid" => 3), Dict("grid" => 100),
               Dict("sweep_lines" => 1), Dict("max_period" => -1), Dict("interior_grid" => -1), Dict("interior_grid" => 2.5),
               Dict("max_step" => 0), Dict("cycle_ends" => "yes"), Dict("regions" => 1), Dict("save_path" => "/tmp/chart.txt"),
               Dict("save_path" => "/no/such/directory/chart.png"), Dict("follow" => "x")]
        t = @elapsed for b in bad
            r = quiet(() -> call("parameter_chart", merge(base, Dict{String, Any}(b))))
            @test r isa DynamicaMCP.CallToolResult && r.is_error
        end
        @test t < 10
        r = quiet(() -> call("parameter_chart", merge(base, Dict{String, Any}("save_path" => "/no/such/directory/chart.png"))))
        @test occursin("does not exist", r.content[1]["text"])
    end

    @testset "registered" begin
        @test issubset(["cycle_end_curves", "parameter_chart"], [t.name for t in TOOLS]) && length(TOOLS) == 9
    end
end
