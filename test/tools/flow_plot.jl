using ModelContextProtocol: ImageContent, TextContent, CallToolResult
using ModelContextProtocol.JSON3: JSON3

const _FLOW_PNG_MAGIC = UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]

# Check a flow_plot result is [PNG image, JSON summary] and return the summary.
function _flow_check(r)
    @test r isa AbstractVector && length(r) == 2
    img, txt = r
    @test img isa ImageContent && img.mime_type == "image/png"
    @test length(img.data) > 1000 && img.data[1:8] == _FLOW_PNG_MAGIC
    @test txt isa TextContent
    return JSON3.read(txt.text, Dict{String, Any})
end

@testset "flow_plot" begin
    @testset "2D: linear focus" begin
        m = Dict{String, Any}(
            "states" => [Dict("name" => "x", "min" => -2, "max" => 2), Dict("name" => "y", "min" => -2, "max" => 2)],
            "parameters" => [Dict("name" => "a", "min" => -1, "max" => 1, "value" => -0.2)],
            "rhs" => ["a*x - y", "x + a*y"])
        path = joinpath(mktempdir(), "flow.png")
        s = _flow_check(call("flow_plot", Dict{String, Any}("model" => m, "lattice_points" => 4, "save_path" => path)))
        @test s["plotted_states"] == ["x", "y"] && s["dims"] == 2
        @test s["n_trajectories"] == 16
        @test s["lattice_states"] == ["x", "y"] && s["lattice_points_per_state"] == 4
        @test s["lattice"]["x"]["min"] ≈ -1.5 && s["lattice"]["x"]["max"] ≈ 1.5   # cell centres
        @test isempty(s["fixed_states"])
        @test s["integration_time"] == 20 && s["backward"] === true
        @test s["left_box_forward"] == 0          # a stable focus: nothing escapes forward
        @test s["left_box_backward"] == 16        # ... but everything does backward
        @test s["parameters"] == Dict("a" => -0.2)
        @test s["saved_to"] == path && isfile(path) && read(path)[1:8] == _FLOW_PNG_MAGIC
        # forward only, default 10×10 lattice
        s = _flow_check(call("flow_plot", Dict{String, Any}("model" => m, "backward" => false,
                                                            "show_initial_conditions" => false)))
        @test s["n_trajectories"] == 100 && s["backward"] === false && s["left_box_backward"] == 0
    end

    @testset "3D: Lorenz, default first three states" begin
        m = Dict{String, Any}(
            "states" => [Dict("name" => "x", "min" => -25, "max" => 25), Dict("name" => "y", "min" => -30, "max" => 30),
                         Dict("name" => "z", "min" => 0, "max" => 55)],
            "parameters" => [Dict("name" => "s", "min" => 0, "max" => 20, "value" => 10),
                             Dict("name" => "r", "min" => 0, "max" => 40, "value" => 28),
                             Dict("name" => "b", "min" => 0, "max" => 5, "value" => 8 / 3)],
            "rhs" => ["s*(y - x)", "x*(r - z) - y", "x*y - b*z"])
        s = _flow_check(call("flow_plot", Dict{String, Any}("model" => m, "lattice_points" => 3, "integration_time" => 5)))
        @test s["plotted_states"] == ["x", "y", "z"] && s["dims"] == 3
        @test s["n_trajectories"] == 27
        @test s["integration_time"] == 5
        # dims = 2 → the first two states
        s = _flow_check(call("flow_plot", Dict{String, Any}("model" => m, "dims" => 2, "lattice_points" => 3,
                                                            "integration_time" => 5)))
        @test s["plotted_states"] == ["x", "y"] && s["dims"] == 2
        @test s["n_trajectories"] == 9 && s["fixed_states"] == Dict("z" => 27.5)
    end

    @testset "projection of a 4-state system" begin
        # two uncoupled linear oscillators
        m = Dict{String, Any}(
            "states" => [Dict("name" => "x$i", "min" => -1, "max" => 1) for i in 1:4],
            "rhs" => ["-0.1*x1 - x2", "x1 - 0.1*x2", "-0.5*x3 + x4", "-x3 - 0.5*x4"])
        s = _flow_check(call("flow_plot", Dict{String, Any}("model" => m, "states" => ["x3", "x1"],
            "lattice_states" => ["x1", "x2", "x4"], "lattice_points" => 3,
            "initial_state" => Dict("x3" => 0.25, "x1" => 0.9))))   # x1 is a lattice state: ignored
        @test s["plotted_states"] == ["x3", "x1"] && s["dims"] == 2
        @test s["lattice_states"] == ["x1", "x2", "x4"] && s["n_trajectories"] == 27
        @test s["fixed_states"] == Dict("x3" => 0.25)
        # all states on the lattice, 3D projection
        s = _flow_check(call("flow_plot", Dict{String, Any}("model" => m, "states" => ["x4", "x2", "x1"],
            "lattice_states" => ["x1", "x2", "x3", "x4"], "lattice_points" => 2, "backward" => false)))
        @test s["dims"] == 3 && s["n_trajectories"] == 16 && isempty(s["fixed_states"])
        # default: 3D over the first three states, x4 at its centre
        s = _flow_check(call("flow_plot", Dict{String, Any}("model" => m, "lattice_points" => 2)))
        @test s["plotted_states"] == ["x1", "x2", "x3"] && s["fixed_states"] == Dict("x4" => 0.0)
    end

    @testset "argument errors" begin
        m = Dict{String, Any}(
            "states" => [Dict("name" => "x", "min" => -1, "max" => 1), Dict("name" => "y", "min" => -1, "max" => 1)],
            "rhs" => ["-y", "x"])
        err(args) = (r = call("flow_plot", merge(Dict{String, Any}("model" => m), args)); r isa CallToolResult && r.is_error)
        @test err(Dict("states" => ["x", "w"]))
        @test err(Dict("lattice_states" => ["q"]))
        @test err(Dict("initial_state" => Dict("z" => 1)))
        @test err(Dict("lattice_points" => 1))
        @test err(Dict("integration_time" => -1))
        @test err(Dict("dims" => 3))
        r = call("flow_plot", Dict{String, Any}("model" => m, "lattice_points" => 50))
        @test r.is_error && occursin("fewer lattice_points", r.content[1]["text"])
        # a fixed value outside its range
        m3 = Dict{String, Any}("states" => [Dict("name" => n, "min" => -1, "max" => 1) for n in ("x", "y", "z")],
                               "rhs" => ["-y", "x", "-z"])
        r = call("flow_plot", Dict{String, Any}("model" => m3, "dims" => 2, "initial_state" => Dict("z" => 5)))
        @test r.is_error && occursin("outside its range", r.content[1]["text"])
    end

    @testset "time colouring spans start → end" begin
        m = parse_model(Dict{String, Any}(
            "states" => [Dict("name" => "x", "min" => -2, "max" => 2), Dict("name" => "y", "min" => -2, "max" => 2)],
            "rhs" => ["-y", "x"]))
        for backward in (false, true)
            _, ts, _, _ = DynamicaMCP._flow_integrate(m, [[0.5, 0.5]], 5.0, backward, [1, 2])
            t = filter(!isnan, ts)
            @test issorted(t) && first(t) ≈ 0 && last(t) ≈ 1
        end
    end
end
