# A single loop (model A of the region study): for s < 0 the origin is a stable focus, and a
# saddle-node pair appears inside the fold s = w² - 1/4 (bistability there); for s > 0 the origin
# is an unstable focus inside a stable cycle (Hopf at s = 0). The fold creates a stable node on the
# cycle; the cycle survives until a homoclinic loop at s = 1 - √(1 - w²) for |w| < √3/2.
const _rg_A = Dict{String, Any}(
    "states" => [Dict("name" => "x", "min" => -1.5, "max" => 2.0), Dict("name" => "y", "min" => -1.5, "max" => 1.5)],
    "parameters" => [Dict("name" => "s", "min" => -0.45, "max" => 0.9), Dict("name" => "w", "min" => -1.1, "max" => 1.1)],
    "rhs" => ["x*(s + x - (x^2 + y^2)) - 3*y*(w - y)", "y*(s + x - (x^2 + y^2)) + 3*x*(w - y)"])

# exact (stable equilibria, limit cycles, other attractors) of model A
function _rg_exactA(s, w)
    fold = w^2 - 1 / 4
    s < 0 && return s < fold ? (1, 0, 0) : (2, 0, 0)
    s < fold && return (0, 1, 0)
    (abs(w) < sqrt(3) / 2 && s < 1 - sqrt(1 - w^2)) && return (1, 1, 0)
    return (1, 0, 0)
end

# Bogdanov-Takens normal form: a stable equilibrium for beta1 < 0 below the (subcritical) Hopf
# curve beta2 = √(-beta1); everywhere else every trajectory leaves the box.
const _rg_BT = Dict{String, Any}(
    "states" => [Dict("name" => "x", "min" => -2, "max" => 2), Dict("name" => "y", "min" => -2, "max" => 2)],
    "parameters" => [Dict("name" => "beta1", "min" => -1.5, "max" => 0.5), Dict("name" => "beta2", "min" => -1, "max" => 1)],
    "rhs" => ["y", "beta1 + beta2*y + x^2 + x*y"])

_rg_sig(c) = (c["stable_equilibria"], c["limit_cycles"], c["other_attractors"])

# the handler's result, checking that it printed nothing to stdout (the MCP message stream)
function _rg_call(args)
    r, printed = DynamicaMCP.capture_stdout(() -> call("chart_regions", args))
    @test isempty(printed)
    return r
end

@testset "chart_regions" begin
    quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

    @testset "capture_stdout" begin
        @test DynamicaMCP.capture_stdout(() -> (print("noise"); 42)) == (42, "noise")
    end

    @testset "single loop: every grid point labelled as the exact regions" begin
        r = _rg_call(Dict{String, Any}("model" => _rg_A, "parameters" => ["s", "w"], "grid" => 12))
        @test r["parameters"] == ["s", "w"]
        S, W = r["grid"]["s"], r["grid"]["w"]
        @test length(S) == length(W) == 12
        @test S[1] ≈ -0.45 && S[end] ≈ 0.9 && W[1] ≈ -1.1 && W[end] ≈ 1.1
        R = Dict(g["id"] => g for g in r["regions"])
        @test sort(collect(keys(R))) == 1:length(R) == 1:r["summary"]["region_count"]
        @test Set(g["label"] for g in r["regions"]) == Set(["1 stable eq", "2 stable eq", "1 cycle", "1 stable eq + 1 cycle"])
        # label_grid[i][j] is the region at w = W[i], s = S[j]
        G = r["label_grid"]
        @test length(G) == 12 && all(row -> length(row) == 12, G)
        @test all(G[i][j] > 0 && _rg_sig(R[G[i][j]]["counts"]) == _rg_exactA(S[j], W[i]) for i in 1:12, j in 1:12)
        @test r["summary"]["points_on_curves"] == 0
        @test sum(g["area_fraction"] for g in r["regions"]) ≈ 1 atol = 1e-3
        @test sum(g["cells"] for g in r["regions"]) == 144
        @test all(g -> g["escaped_fraction"] == 0, r["regions"])   # the box holds everything
        # each representative point lies inside its region
        @test all(g -> _rg_sig(g["counts"]) == _rg_exactA(g["point"]["s"], g["point"]["w"]), r["regions"])
        # by = "full": the unstable sets are counted
        two = only(g for g in r["regions"] if g["label"] == "2 stable eq")
        @test two["counts"]["saddles"] == 1 && two["detail"] == "1 saddle" && two["point"]["s"] < 0
        @test all(g -> g["counts"]["unstable_equilibria"] == 1, filter(g -> g["counts"]["limit_cycles"] == 1, r["regions"]))
        # the cycle region is split by the stable-node region into a top and a bottom part
        cyc = only(l for l in r["summary"]["labels"] if l["label"] == "1 cycle")
        @test length(cyc["regions"]) == 2
        @test sort([sign(R[i]["point"]["w"]) for i in cyc["regions"]]) == [-1, 1]
        # the band with both a node and a cycle is thin: small regions next to the fold, with a note
        band = filter(g -> g["label"] == "1 stable eq + 1 cycle", r["regions"])
        @test !isempty(band) && all(g -> g["small"], band)
        @test all(g -> 0 < g["point"]["s"] < 0.3, band)
        @test any(n -> occursin("small", n), r["notes"])
        @test r["settings"]["grid"] == 12 && r["settings"]["by"] == "full" && r["settings"]["repair"] === true
    end

    @testset "Bogdanov-Takens: trajectories escape the box" begin
        args = Dict{String, Any}("model" => _rg_BT, "parameters" => ["beta1", "beta2"], "grid" => 8)
        r = _rg_call(args)
        B1, B2 = r["grid"]["beta1"], r["grid"]["beta2"]
        R = Dict(g["id"] => g for g in r["regions"])
        G = r["label_grid"]
        expect(b1, b2) = b1 < 0 && b2 < sqrt(-b1) ? "1 stable eq" : "no attractor in box"
        @test all(R[G[i][j]]["label"] == expect(B1[j], B2[i]) for i in 1:8, j in 1:8)
        stable = only(g for g in r["regions"] if g["label"] == "1 stable eq")
        @test stable["counts"]["saddles"] == 1
        @test 0 < stable["escaped_fraction"] < 1           # outside the stable node's basin, trajectories leave
        none = filter(g -> g["label"] == "no attractor in box", r["regions"])
        @test length(none) == 2                              # no equilibria (beta1 > 0) / a saddle and an unstable focus
        @test all(g -> g["escaped_fraction"] == 1, none)
        @test Set(g["detail"] for g in none) == Set(["", "1 saddle, 1 unstable eq"])
        @test any(n -> occursin("left the state box", n), r["notes"])

        # by = "attractors": regions that differ only in unstable sets merge
        a = _rg_call(merge(args, Dict{String, Any}("by" => "attractors", "repair" => false)))
        @test a["summary"]["region_count"] == 2
        @test Set(g["label"] for g in a["regions"]) == Set(["1 stable eq", "no attractor in box"])
        @test all(g -> !haskey(g["counts"], "saddles") && g["detail"] == "", a["regions"])
        Ra = Dict(g["id"] => g for g in a["regions"])
        @test all(Ra[a["label_grid"][i][j]]["label"] == expect(B1[j], B2[i]) for i in 1:8, j in 1:8)
        @test a["settings"]["by"] == "attractors" && a["settings"]["repair"] === false
    end

    @testset "argument errors" begin
        base = Dict{String, Any}("model" => _rg_A, "parameters" => ["s", "w"])
        bad = [Dict("parameters" => ["s"]), Dict("parameters" => ["s", "s"]), Dict("parameters" => ["s", "nope"]),
               Dict("grid" => 3), Dict("grid" => 100), Dict("grid" => 12.5), Dict("by" => "equilibria"),
               Dict("n_samples" => 0), Dict("n_samples" => 10^6), Dict("integration_time" => -1),
               Dict("integration_time" => "long"), Dict("repair" => "yes")]
        for b in bad
            r = quiet(() -> call("chart_regions", merge(base, Dict{String, Any}(b))))
            @test r isa DynamicaMCP.CallToolResult && r.is_error
        end
        r = quiet(() -> call("chart_regions", merge(base, Dict{String, Any}("grid" => 3))))
        @test occursin("grid must be an integer between 5 and 60", r.content[1]["text"])
    end

    @testset "Julia API: census, table and drawing" begin
        m = parse_model(_rg_A)
        c = DynamicaMCP.attractor_census(m(; s = 0.5, w = 1.0))
        @test (c.stable, length(c.cycles), length(c.other)) == (0, 1, 0)
        @test c.unstable == 1 && c.cycles[1].period > 0

        cr = DynamicaMCP.chart_regions(m, (:s, :w); n = 8, repair = 0)
        @test cr isa DynamicaMCP.ChartRegions
        @test size(cr.region) == (8, 8) && cr.values[1] ≈ range(-0.45, 0.9; length = 8)
        @test all(_rg_sig(t["counts"]) == (r.key.stable, r.key.cycles, r.key.other)
                  for (t, r) in zip(DynamicaMCP.region_table(cr), cr.regions))

        fig = DynamicaMCP.Figure(size = (500, 460))
        ax = DynamicaMCP.CairoMakie.Axis(fig[1, 1]; limits = (-0.45, 0.9, -1.1, 1.1))
        DynamicaMCP.CairoMakie.lines!(ax, [-0.45, 0.9], [0, 0]; color = :black)   # drawn before the overlay
        key = DynamicaMCP.chart_regions!(ax, cr)
        # the key lists exactly the regions marked by their id, with label and detail
        marked = filter(r -> r.small || r.depth < 2, cr.regions)
        @test first.(key) == ["R$(r.id)" for r in marked]
        @test all(occursin(r.label, last(k)) for (r, k) in zip(marked, key))
        @test DynamicaMCP.region_key(cr) == key
        @test isempty(DynamicaMCP.region_key(cr; text = :all)) && isempty(DynamicaMCP.region_key(cr; text = :none))
        # the fill sits below the line drawn earlier; the labels are as in the key
        hm = only(p for p in ax.scene.plots if p isa DynamicaMCP.CairoMakie.Heatmap)
        @test DynamicaMCP.CairoMakie.translation(hm)[][3] < 0
        txt = only(p for p in ax.scene.plots if p isa DynamicaMCP.CairoMakie.Text)
        @test txt[:text][] == [r.small || r.depth < 2 ? "R$(r.id)" : r.label for r in cr.regions]
        png = DynamicaMCP.png_bytes(fig)
        @test png[1:4] == UInt8[0x89, 0x50, 0x4e, 0x47] && length(png) > 1000
        # the first region's colour (light sky blue at alpha 0.35 over white) covers part of the picture
        img = DynamicaMCP.CairoMakie.Makie.colorbuffer(fig)
        c1 = DynamicaMCP.CairoMakie.Makie.to_color(:lightskyblue)
        want = 0.35 .* (c1.r, c1.g, c1.b) .+ 0.65
        rgb(p) = (DynamicaMCP.CairoMakie.Makie.red(p), DynamicaMCP.CairoMakie.Makie.green(p), DynamicaMCP.CairoMakie.Makie.blue(p))
        @test count(p -> maximum(abs.(rgb(p) .- want)) < 3 / 255, img) > 0.05 * length(img)
        # no fill and no text
        fig2 = DynamicaMCP.Figure()
        ax2 = DynamicaMCP.CairoMakie.Axis(fig2[1, 1])
        @test isempty(DynamicaMCP.chart_regions!(ax2, cr; fill = false, text = :none))
        @test isempty(ax2.scene.plots)
    end
end
