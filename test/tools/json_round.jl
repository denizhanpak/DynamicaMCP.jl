using DynamicaMCP: json_round, json_state, json_parameter, json_parameters

# every number in a tool's JSON output
_jr_numbers(x::AbstractDict) = reduce(vcat, [_jr_numbers(v) for v in values(x)]; init = Float64[])
_jr_numbers(x::AbstractVector) = reduce(vcat, [_jr_numbers(v) for v in x]; init = Float64[])
_jr_numbers(x::Bool) = Float64[]
_jr_numbers(x::Real) = [Float64(x)]
_jr_numbers(x) = Float64[]
# floating-point noise: more than 10 significant digits, or a value next to 0 that should be 0
_jr_noisy(r) = filter(v -> v != round(v; sigdigits = 10) || 0 < abs(v) < 1e-12, _jr_numbers(r))

@testset "json_round" begin
    @testset "the helper" begin
        @test json_round(0.1 + 0.2) === 0.3
        @test json_round(-10.000000000000004) === -10.0
        @test json_round(2.23606797749979) === 2.236067977
        @test json_round(4.4e-17) === 4.4e-17                  # no scale: kept
        @test json_round(4.4e-17; scale = 1.35) === 0.0        # below 1e-10 of the range: 0
        @test json_round(-3.9e-24; scale = 4) === 0.0          # not -0.0
        @test json_round(6.9e-6; scale = 2.2) === 6.9e-6       # numerical error, not noise: kept
        @test json_round(1234.5678; sigdigits = 3) === 1230.0
        @test json_round(NaN) == "NaN" && json_round(-Inf) == "-Inf"
        @test json_round(0.05 + 1.4999999999999998im) == Dict("re" => 0.05, "im" => 1.5)
        @test json_round(-1.5 + 1e-17im) == Dict("re" => -1.5, "im" => 0.0)
        m = parse_model(Dict{String, Any}("states" => [Dict("name" => "x", "min" => -2, "max" => 2), Dict("name" => "y", "min" => 0, "max" => 1)],
                                          "parameters" => [Dict("name" => "a", "min" => 0, "max" => 1, "value" => 0.1 + 0.2)],
                                          "rhs" => ["a - x", "-y"]))
        @test json_state(m, [-2.1e-25, 0.30000000000000004]) == Dict("x" => 0.0, "y" => 0.3)
        @test json_parameter(m, :a, 1e-17) === 0.0
        @test json_parameters(m) == Dict("a" => 0.3)
    end

    @testset "tool outputs carry no floating-point noise" begin
        # the single loop's degenerate codim-2 point at the origin: s came out as 4e-17
        r = call("bifurcation_curves", Dict{String, Any}("model" => _rg_A, "parameters" => ["s", "w"]))
        @test isempty(_jr_noisy(r))
        q = only(r["codim2_points"])
        @test q["s"] === 0.0 && abs(q["w"]) < 1e-3
        # the cubic: eigenvalues -10.000000000000004 at x = ±√5
        r = call("equilibria", Dict{String, Any}("model" => CUBIC))
        @test isempty(_jr_noisy(r))
        @test sort([e["eigenvalues"][1]["re"] for e in r["equilibria"]]) == [-10.0, -10.0, 5.0]
        # the single loop's origin at (-2e-25, -4e-24), eigenvalues 0.05 ± 1.4999999999999998i
        loop = merge(_rg_A, Dict{String, Any}("parameters" => [Dict("name" => "s", "min" => -0.45, "max" => 0.9, "value" => 0.05),
                                                               Dict("name" => "w", "min" => -1.1, "max" => 1.1, "value" => 0.5)]))
        r = call("equilibria", Dict{String, Any}("model" => loop, "eigenvectors" => true))
        @test isempty(_jr_noisy(r))
        o = only(filter(e -> e["type"] == "spiral", r["equilibria"]))
        @test o["state"] == Dict("x" => 0.0, "y" => 0.0)
        @test Set(o["eigenvalues"]) == Set([Dict("re" => 0.05, "im" => 1.5), Dict("re" => 0.05, "im" => -1.5)])
        for (name, args) in (("equilibrium_branches", Dict{String, Any}("model" => CUBIC, "parameter" => "c")),
                             ("limit_cycle", Dict{String, Any}("model" => loop)),
                             ("chart_regions", Dict{String, Any}("model" => _rg_A, "parameters" => ["s", "w"], "grid" => 5, "repair" => false)))
            @test isempty(_jr_noisy(call(name, args)))
        end
    end
end
