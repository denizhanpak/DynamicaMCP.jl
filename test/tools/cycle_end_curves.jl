# The single loop (model A of chart_regions.jl) with w restricted to [0.5, 1]: the cycle born at
# the Hopf curve s = 0 ends at a homoclinic loop s = 1 - √(1 - w²) for w < √3/2 and on the fold
# s = w² - 1/4 (a SNIC) beyond.
const _ce_A = merge(_rg_A, Dict{String, Any}(
    "parameters" => [Dict("name" => "s", "min" => -0.45, "max" => 0.9), Dict("name" => "w", "min" => 0.5, "max" => 1.0)]))
_ce_hom(w) = 1 - sqrt(1 - w^2)
_ce_fold(w) = w^2 - 1 / 4

@testset "cycle_end_curves" begin
    quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

    @testset "single loop: homoclinic then SNIC, against the closed forms" begin
        # follow = "both" (the default): a sweep following s on the lines w = 0.5, 0.75, 1 and one
        # following w on the lines s = -0.45, 0.225, 0.9, merged into one curve; the SNIC run is
        # extended along the fold toward the saddle-node loop point w = √3/2
        r = call("cycle_end_curves", Dict{String, Any}("model" => _ce_A, "parameters" => ["s", "w"], "sweep_lines" => 3))
        @test r["parameters"] == ["s", "w"] && r["followed"] == "both"
        @test r["settings"]["follow"] == "both" && r["settings"]["extend_snic"] === true
        @test r["settings"]["sweep_values"] == Dict("w" => [0.5, 0.75, 1.0], "s" => [-0.45, 0.225, 0.9])
        cv = only(r["curves"])
        P = cv["points"]
        @test cv["total_points"] == length(P) >= 5
        # every point is on its closed form (the values carry 10 significant digits) and of the right kind
        for p in P
            @test p["kind"] == (p["w"] < sqrt(3) / 2 ? "homoclinic" : "snic")
            exact = p["kind"] == "snic" ? _ce_fold(p["w"]) : _ce_hom(p["w"])
            @test abs(p["s"] - exact) < 1e-8
            @test p["error_estimate"] < (p["kind"] == "snic" ? 1e-3 : 1e-9)
            @test 0.9 * 80 <= p["period"] <= 100
            # a point lies on a line of the sweep that found it (w = 0.5, 0.75, 1 following s, s = 0.225
            # following w), or is a SNIC extension point, verified by a sweep through it, on the fold
            @test (p["followed"] == "s" ? p["w"] in (0.5, 0.75, 1.0) : p["s"] in (0.225,)) ||
                  (p["kind"] == "snic" && sqrt(3) / 2 < p["w"] < 1)
        end
        # ordered along the curve: homoclinic up to w = 0.75, then SNIC from beyond √3/2 to w = 1
        @test issorted([p["w"] for p in P])
        @test [p["w"] for p in P if p["followed"] == "s" && p["w"] in (0.5, 0.75, 1.0)] == [0.5, 0.75, 1.0]
        @test any(p -> p["followed"] == "w" && p["kind"] == "homoclinic", P)       # the w-sweep's end at s = 0.225
        ext = [p for p in P if p["kind"] == "snic" && p["w"] < 1]                  # the extension along the fold
        @test !isempty(ext) && all(p -> sqrt(3) / 2 < p["w"] < 1, ext)
        @test [k["kind"] for k in cv["kinds"]] == ["homoclinic", "snic"]
        @test any(n -> startswith(n, "SNIC run extended along the fold"), r["notes"])
        # the runs, with their ends
        h, sn = r["runs"]
        @test h["kind"] == "homoclinic" && h["curve"] == 1 && h["from"]["w"] == 0.5 && h["to"]["w"] == 0.75
        @test sn["kind"] == "snic" && sn["from"] == Dict("s" => ext[1]["s"], "w" => ext[1]["w"]) && sn["to"]["w"] == 1.0
        s = r["summary"]
        @test s["curve_count"] == 1 && s["point_count"] == length(P)
        @test s["points_by_kind"] == Dict("homoclinic" => count(p -> p["kind"] == "homoclinic", P), "snic" => count(p -> p["kind"] == "snic", P))
        @test s["runs_by_kind"] == Dict("homoclinic" => 1, "snic" => 1)
        @test r["seconds"] > 0
        # the lines s = -0.45 (left of the Hopf line) and 0.9 (beyond the fold) have no cycle end
        @test any(n -> startswith(n, "following w: no cycle end on the line(s) s = -0.45, 0.9"), r["notes"])

        # one sweep following s, without simulation seeds (cycles start at the Hopf points) and without
        # extending the SNIC run: exactly one end per sweep line
        r2 = call("cycle_end_curves", Dict{String, Any}("model" => _ce_A, "parameters" => ["s", "w"], "sweep_lines" => 3,
                                                         "follow" => "s", "simulation_seeds" => false, "extend_snic" => false))
        P2 = only(r2["curves"])["points"]
        @test [(p["kind"], p["w"], p["followed"]) for p in P2] == [("homoclinic", 0.5, "s"), ("homoclinic", 0.75, "s"), ("snic", 1.0, "s")]
        @test all(p -> abs(p["s"] - (p["kind"] == "snic" ? _ce_fold(p["w"]) : _ce_hom(p["w"]))) < 1e-8, P2)
        @test r2["followed"] == "s" && r2["settings"]["sweep_values"] == Dict("w" => [0.5, 0.75, 1.0])
        @test r2["settings"]["simulation_seeds"] === false && r2["settings"]["extend_snic"] === false
        @test isempty(r2["notes"])
    end

    @testset "no limit cycles: empty, with a note" begin
        r = call("cycle_end_curves", Dict{String, Any}("model" => CUBIC, "parameters" => ["c", "d"], "sweep_lines" => 2,
                                                        "follow" => "d", "simulation_seeds" => false))
        @test r["followed"] == "d" && r["settings"]["sweep_values"] == Dict("c" => [-5.0, 5.0])
        @test isempty(r["curves"]) && isempty(r["runs"]) && r["summary"]["curve_count"] == 0
        @test startswith(r["notes"][1], "no cycle end found")
        @test any(n -> startswith(n, "following d: no cycle end found on any of the 2 lines c = -5.0 … 5.0"), r["notes"])
    end

    @testset "argument errors" begin
        base = Dict{String, Any}("model" => _ce_A, "parameters" => ["s", "w"])
        bad = [Dict("parameters" => ["s"]), Dict("parameters" => ["s", "s"]), Dict("parameters" => ["s", "nope"]),
               Dict("sweep_lines" => 1), Dict("sweep_lines" => 500), Dict("sweep_lines" => 2.5), Dict("follow" => "x"),
               Dict("follow" => 1), Dict("max_period" => 0), Dict("max_period" => "long"), Dict("max_points" => 1),
               Dict("simulation_seeds" => "yes"), Dict("extend_snic" => 1)]
        for b in bad
            r = quiet(() -> call("cycle_end_curves", merge(base, Dict{String, Any}(b))))
            @test r isa DynamicaMCP.CallToolResult && r.is_error
        end
        r = quiet(() -> call("cycle_end_curves", merge(base, Dict{String, Any}("follow" => "x"))))
        @test occursin("follow must be \"both\" or one of the two parameters", r.content[1]["text"])
    end
end
