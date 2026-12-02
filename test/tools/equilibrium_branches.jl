@testset "equilibrium_branches" begin
    # S-shaped curve of x' = -x^3 + d x + c: folds at c = ±2 (d/3)^(3/2)
    r = call("equilibrium_branches", Dict{String, Any}("model" => CUBIC, "parameter" => "c", "max_points" => 20))
    @test r isa Dict
    @test r["parameter"] == "c" && r["range"] == [-5.0, 5.0] && r["fixed_parameters"] == Dict("d" => 5.0)
    @test r["summary"]["n_branches"] == length(r["branches"]) >= 1
    @test r["summary"]["bifurcations"] == Dict("fold" => 2)
    cfold = 2 * (5 / 3)^(3 / 2)
    folds = [sp for b in r["branches"] for sp in b["special_points"] if sp["type"] == "fold"]
    @test sort([sp["parameter"] for sp in folds]) ≈ [-cfold, cfold] atol = 1e-2
    for sp in folds   # x at the fold solves -3x^2 + d = 0
        @test abs(sp["state"]["x"]) ≈ sqrt(5 / 3) atol = 2e-2
    end
    for b in r["branches"]
        pts = b["points"]
        n = length(pts["parameter"])
        @test n <= 20 + length(b["special_points"])
        @test length(pts["states"]["x"]) == length(pts["stable"]) == length(pts["n_unstable"]) == n
        @test all(pts["stable"] .== (pts["n_unstable"] .== 0))
        # every reported point is an equilibrium
        @test all(abs.(-pts["states"]["x"] .^ 3 .+ 5 .* pts["states"]["x"] .+ pts["parameter"]) .< 1e-6)
        # special points are kept among the reported points
        @test all(sp -> sp["parameter"] in pts["parameter"], b["special_points"])
    end
    @test any(b -> any(!, b["points"]["stable"]), r["branches"])   # the unstable middle of the S

    # Hopf normal form: origin loses stability at mu = 0, supercritical, frequency 1
    hopf = Dict{String, Any}(
        "states" => [Dict("name" => "x", "min" => -2, "max" => 2), Dict("name" => "y", "min" => -2, "max" => 2)],
        "parameters" => [Dict("name" => "mu", "min" => -1, "max" => 1)],
        "rhs" => ["mu*x - y - x*(x^2 + y^2)", "x + mu*y - y*(x^2 + y^2)"])
    r = call("equilibrium_branches", Dict{String, Any}("model" => hopf, "parameter" => "mu"))
    @test r["summary"]["bifurcations"] == Dict("hopf" => 1)
    h = only(sp for b in r["branches"] for sp in b["special_points"] if sp["type"] == "hopf")
    @test h["parameter"] ≈ 0 atol = 1e-3
    @test abs(h["state"]["x"]) < 1e-8 && abs(h["state"]["y"]) < 1e-8
    @test h["criticality"] == "supercritical"
    @test h["frequency"] ≈ 1 atol = 1e-3
    b = only(r["branches"])
    @test b["points"]["stable"][argmin(b["points"]["parameter"])] && !b["points"]["stable"][argmax(b["points"]["parameter"])]

    # pitchfork x' = r x - x^3: told apart from a fold, and branch switching finds the parabola
    pf = Dict{String, Any}("states" => [Dict("name" => "x", "min" => -2, "max" => 2)],
                           "parameters" => [Dict("name" => "r", "min" => -1, "max" => 1)], "rhs" => ["r*x - x^3"])
    r = call("equilibrium_branches", Dict{String, Any}("model" => pf, "parameter" => "r"))
    @test r["summary"]["bifurcations"] == Dict("pitchfork" => 1)
    @test only(sp["parameter"] for b in r["branches"] for sp in b["special_points"]) ≈ 0 atol = 1e-3
    @test any(b -> maximum(abs, b["points"]["states"]["x"]) > 0.5, r["branches"])

    # errors
    for bad in (Dict{String, Any}("model" => CUBIC, "parameter" => "nope"),
                Dict{String, Any}("model" => CUBIC, "parameter" => "c", "max_points" => 1))
        e = call("equilibrium_branches", bad)
        @test e isa DynamicaMCP.CallToolResult && e.is_error
    end
    e = call("equilibrium_branches", Dict{String, Any}("model" => CUBIC, "parameter" => "nope"))
    @test occursin("unknown parameter", e.content[1]["text"]) && occursin("\"c\"", e.content[1]["text"])
end
