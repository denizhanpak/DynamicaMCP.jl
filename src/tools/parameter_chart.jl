# ════════════════════════════════════════════════════════════════════════════
#  Tool: parameter_chart — the two-parameter chart as a picture: fold and Hopf
#  curves with their codim-2 points, the cycle-end curves, and the regions
#  labelled by the attractors they contain
# ════════════════════════════════════════════════════════════════════════════

const _pc_CODIM2_ABBREV = Dict(:bt => "BT = Bogdanov-Takens", :cusp => "CP = cusp", :zh => "FH = fold-Hopf (zero-Hopf)",
                               :double_zero => "DZ = double zero (degenerate, not Bogdanov-Takens)",
                               :hh => "HH = Hopf-Hopf", :gh => "GH = generalized Hopf (Bautin)")

# Run one stage of the chart. A failure is logged, recorded in `stages` and `notes`, and gives
# `nothing`, so the chart is still drawn from the other stages.
function _pc_stage(f, stages, notes, key, what)
    t0 = time()
    try
        r = f()
        stages[key] = Dict{String, Any}("status" => "ok", "seconds" => json_round(time() - t0; sigdigits = 3))
        return r
    catch err
        err isa InterruptException && rethrow()
        e = _regions_unwrap(err)
        lines = split(strip(sprint(showerror, e)), '\n'; keepempty = false)
        msg = first(join(strip.(first(lines, 2)), " "), 300)   # e.g. "DomainError with -0.04: sqrt was called with …"
        @warn "parameter_chart: the $what stage failed" exception = (e, catch_backtrace())
        stages[key] = Dict{String, Any}("status" => "failed", "error" => msg,
                                        "seconds" => json_round(time() - t0; sigdigits = 3))
        push!(notes, "the $what stage failed ($msg); the chart is drawn without it")
        return nothing
    end
end

_pc_off(stages, key) = (stages[key] = Dict{String, Any}("status" => "off"); nothing)

# the caption under the legend: the key of the regions marked by id, and the codim-2 abbreviations
function _pc_caption(key, bc)
    parts = String[]
    labels = unique(last.(key))   # regions with the same label share one entry: "R4, R6: …"
    isempty(key) || push!(parts, join([join([k for (k, v) in key if v == l], ", ") * ": " * l for l in labels], ";  "))
    types = bc === nothing ? Symbol[] : unique(q.type for q in bc.points)
    isempty(types) || push!(parts, join([get(_pc_CODIM2_ABBREV, t, string(t)) for t in sort(types)], ",  "))
    return join(parts, "\n")
end

# A SNIC is a saddle-node, so its points lie on fold curves. Count the SNIC points farther than
# 2 % of the parameter ranges from every fold curve found: then fold curves are missing.
function _pc_snics_off_folds(m, (p1, p2), bc, ce)
    width(q) = ((lo, hi) = Dynamica._prange(m, q); hi - lo)
    w1, w2 = width(p1), width(p2)
    segs = NTuple{4, Float64}[]
    for c in bc.curves
        _curves_kind(c) == "fold" || continue
        P1, P2 = getproperty(c.branch, p1) ./ w1, getproperty(c.branch, p2) ./ w2
        append!(segs, [(P1[j], P2[j], P1[j+1], P2[j+1]) for j in 1:length(P1)-1])
    end
    function dist(x, y)   # to the nearest fold segment, in units of the ranges
        d = Inf
        for (a, b, c, e) in segs
            L2 = (c - a)^2 + (e - b)^2
            t = L2 == 0 ? 0.0 : clamp(((x - a) * (c - a) + (y - b) * (e - b)) / L2, 0, 1)
            d = min(d, hypot(x - a - t * (c - a), y - b - t * (e - b)))
        end
        return d
    end
    return count(q -> q.kind == :snic && dist(q.p1 / w1, q.p2 / w2) > 0.02, (q for cv in ce.curves for q in cv))
end

# The figure from the stages' results (`nothing` for a stage that was off or failed).
# Returns (figure, region key).
function _pc_figure(m, (p1, p2), bc, ce, cr)
    n1, n2 = string(p1), string(p2)
    lo1, hi1 = Dynamica._prange(m, p1)
    lo2, hi2 = Dynamica._prange(m, p2)
    others = [k for k in paramnames(m) if k ∉ (p1, p2)]
    sub = isempty(others) ? "" : join(["$k = $(_flow_fmt(m.p[k]))" for k in others], ", ")
    bc_draw = something(bc, BifurcationCurves(Any[], (p1, p2), Dynamica.Codim2Point[]))
    # an empty CycleEndCurves still makes parameter_chart! label the fold and Hopf curves for the legend
    ce_draw = something(ce, CycleEndCurves((p1, p2), Vector{CycleEndPoint}[], String[]))
    key = cr === nothing ? Pair{String, String}[] : region_key(cr)
    caption = _pc_caption(key, bc)
    fig = Figure(size = (720, 760 + 16 * count(==('\n'), caption)))
    ax = CairoMakie.Axis(fig[1, 1]; xlabel = n1, ylabel = n2, limits = (lo1, hi1, lo2, hi2),
                         xgridvisible = false, ygridvisible = false,
                         title = "Parameter chart in ($n1, $n2)", subtitle = sub)
    parameter_chart!(ax, bc_draw; cycle_ends = ce_draw)
    for p in ax.scene.plots   # the codim-2 labels: a white glow keeps them readable over the curves
        p isa CairoMakie.Text && (p.glowcolor = (:white, 0.85); p.glowwidth = 2.5)
    end
    if any(p -> haskey(p.attributes, :label) && p.label[] !== nothing, ax.scene.plots)
        CairoMakie.Legend(fig[2, 1], ax; orientation = :horizontal, framevisible = false, labelsize = 12, nbanks = 1)
        CairoMakie.rowgap!(fig.layout, 1, 4)
    end
    if !isempty(caption)
        CairoMakie.Label(fig[3, 1], caption; fontsize = 11, word_wrap = true, tellwidth = false, justification = :left)
        CairoMakie.rowgap!(fig.layout, 2, 4)
    end
    # last: the region labels lie on top of the curves (the fill goes below everything) and are
    # kept inside the axis as laid out above
    cr === nothing || chart_regions!(ax, cr; detail = true)
    return fig, key
end

function _pc_handler(args)
    t_start = time()
    m = parse_model(args["model"])
    p1, p2 = _curves_params(m, args)
    want_ce = _ce_bool(args, "cycle_ends", true)
    want_rg = _ce_bool(args, "regions", true)
    grid = _regions_int(args, "grid", 25, 5, 60)
    nlines = _regions_int(args, "sweep_lines", 21, 2, 101)
    follow = _ce_follow(args, (p1, p2))
    max_period = _ce_max_period(args)
    interior_grid = _regions_int(args, "interior_grid", 3, 0, 20)
    kw = (;)
    if get(args, "max_step", nothing) !== nothing
        s = args["max_step"]
        s isa Real && s > 0 || throw(ArgumentError("max_step must be a positive number, got $(repr(s))"))
        kw = (; max_step = Float64(s))
    end
    save_path = get(args, "save_path", nothing)
    save_path === nothing || check_save_path(save_path)   # fail before minutes of computing
    n1, n2 = string(p1), string(p2)
    notes = String[]
    stages = Dict{String, Any}()

    # ── stages ──
    bc = _pc_stage(stages, notes, "curves", "fold/Hopf curve") do
        bifurcation_curves(m, (p1, p2); interior_grid, kw...)
    end
    ce = if want_ce
        # the fold curves found above extend the SNIC runs along them (computed again if that stage failed)
        _pc_stage(() -> cycle_end_curves(m, (p1, p2); n = nlines, follow, max_period, curves = bc), stages, notes,
                  "cycle_ends", "cycle-end curve")
    else
        _pc_off(stages, "cycle_ends")
    end
    cr = if want_rg
        _pc_stage(() -> chart_regions(m, (p1, p2); n = grid), stages, notes, "regions", "region")
    else
        _pc_off(stages, "regions")
    end

    # ── figure ──
    t_draw = time()
    fig, key = _pc_figure(m, (p1, p2), bc, ce, cr)
    png = png_bytes(fig)
    stages["drawing"] = Dict{String, Any}("status" => "ok", "seconds" => json_round(time() - t_draw; sigdigits = 3))

    # ── summary ──
    others = [k for k in paramnames(m) if k ∉ (p1, p2)]
    summary = Dict{String, Any}("parameters" => [n1, n2],
        "fixed_parameters" => Dict{String, Any}(string(k) => json_parameter(m, k, m.p[k]) for k in others))
    if bc !== nothing
        summary["curves"] = _ce_count_by([_curves_kind(c) for c in bc.curves])
        summary["codim2_points"] = [Dict{String, Any}("kind" => _curves_codim2_name(q.type), n1 => json_parameter(m, p1, q.p1),
                                                      n2 => json_parameter(m, p2, q.p2)) for q in bc.points]
        isempty(bc.curves) && push!(notes, "no fold or Hopf curve was found in the box (raise interior_grid if one is expected)")
    end
    if ce !== nothing
        runs = _ce_runs(m, ce)
        summary["cycle_ends"] = merge(_ce_summary(ce, runs), Dict{String, Any}("runs" => runs))
        if !isempty(ce.notes)
            push!(notes, "cycle-end sweep: " * join(first(ce.notes, 5), "; ") *
                         (length(ce.notes) > 5 ? "; and $(length(ce.notes) - 5) more (cycle_end_curves lists them all)" : ""))
        end
        off = bc === nothing ? 0 : _pc_snics_off_folds(m, (p1, p2), bc, ce)
        off > 0 && push!(notes, "$off SNIC point(s) lie on no fold curve found, so fold curves are missing (a SNIC is a " *
            "saddle-node on the cycle). Fold/Hopf curves are traced from equilibrium branches on lines across the plane " *
            "(interior_grid = $interior_grid interior lines in each direction); raise interior_grid to find more")
    end
    if cr !== nothing
        summary["regions"] = map(region_table(cr), cr.regions) do t, r
            Dict{String, Any}("id" => t["id"], "label" => t["label"], "detail" => t["detail"], "point" => t["point"],
                              "area_fraction" => t["area_fraction"], "small" => t["small"],
                              "marked_by" => any(k -> first(k) == "R$(r.id)", key) ? "R$(r.id)" : "label")
        end
        summary["region_key"] = Dict{String, Any}(k => v for (k, v) in key)
        append!(notes, _regions_notes(cr))
    end
    w, h = png_size(png)
    summary["image"] = Dict{String, Any}("width" => w, "height" => h)
    summary["stages"] = stages
    summary["notes"] = notes
    summary["seconds"] = json_round(time() - t_start; sigdigits = 3)
    summary["settings"] = Dict{String, Any}("cycle_ends" => want_ce, "regions" => want_rg, "grid" => grid,
        "sweep_lines" => nlines, "follow" => string(follow), "max_period" => max_period, "interior_grid" => interior_grid,
        "max_step" => haskey(kw, :max_step) ? kw.max_step : nothing, "threads" => Threads.nthreads())
    return plot_result(fig, summary; save_path, png)
end

push!(TOOLS, dynamica_tool(
    name = "parameter_chart",
    description = """
        Draw the two-parameter chart of an ODE model as a picture: the fold (black) and Hopf (grey) \
        curves with their codimension-2 points labelled (BT, CP, FH, HH, GH, DZ), the curves on which limit \
        cycles end at global bifurcations (homoclinic orange dashed, heteroclinic blue dashed, SNIC as a \
        wide green band under its fold curve, unclassified pink dotted), and the regions between them \
        shaded and labelled by the attractors they contain (e.g. "2 stable eq", "1 stable eq + 1 cycle"). \
        A legend names the curve kinds; regions too thin for their label carry a short id (R4) explained \
        in the caption under the chart. Use it to show a user the whole chart at once, or to check \
        visually what the analysis tools report; the JSON summary describes the picture in words.

        How it works: three stages, each the computation of an analysis tool, drawn on one axis: \
        bifurcation_curves (seeded on interior_grid interior lines in each direction, 3 by default), \
        cycle_end_curves (sweep_lines lines per sweep, following both parameters by default; the fold \
        curves of the first stage are used to extend SNIC runs along them; turn off with cycle_ends = \
        false) and chart_regions (a grid × grid census; turn off with regions = false). Both parameter \
        orders give the same curves; only the axes swap. If a stage fails, the chart is drawn from the \
        others and "notes" and "stages" say which failed and why. For the numbers behind the picture \
        (curve points, every note, per-point labels), call those tools themselves.

        Cost (6 threads, measured with the defaults): about 1.5 minutes for the single loop of the \
        tutorial and 1 minute for the 3-neuron CTRNN, and about 3 minutes for the first call on a new \
        model (compilation). The cycle-end sweeps (not threaded; about 75 s and 45 s of those) dominate, \
        then the region census (threaded, about 13 s). To make it cheaper: follow = p1 or p2 (one sweep; \
        46 s instead of 70 s on the single loop) or fewer sweep_lines (cost linear in them), cycle_ends = false (this \
        saves the most), regions = false or a smaller grid (cost grows with grid²; 15 still shows the \
        main regions). With both off it takes about a second.

        Limits: those of the three tools. Regions thinner than the grid spacing (e.g. a band between a \
        homoclinic curve and a fold) show up as small regions with ids or not at all, and the id of a \
        thin region can sit at the edge of the chart, away from most of its cells; grid points on a \
        fold/Hopf curve are left unshaded.

        Output: a PNG, then JSON: "parameters"; "fixed_parameters" (the other parameters' values); \
        "curves" (fold/Hopf curve counts by kind); "codim2_points" [{"kind", p1, p2}]; "cycle_ends" \
        {"curve_count", "point_count", "points_by_kind", "runs_by_kind", "runs": [{"curve", "kind", \
        "points", "from", "to"}]}; "regions" [{"id", "label", "detail" (saddles and unstable \
        equilibria), "point" (representative {p1, p2}), "area_fraction", "small", "marked_by" ("label", \
        or the id shown on the chart)}]; "region_key" {id: label} for regions marked by id; "notes"; \
        "stages" {"curves", "cycle_ends", "regions", "drawing"} each {"status" ("ok", "off" or \
        "failed"), "seconds", "error" if failed}; "seconds" (total); "image" {"width", "height"}; \
        "settings"; and "saved_to" if save_path was given. A key is absent when its stage was off or \
        failed.""",
    properties = Dict{String, Any}(
        "model" => MODEL_SCHEMA,
        "parameters" => Dict{String, Any}("type" => "array", "items" => Dict("type" => "string"),
                                          "minItems" => 2, "maxItems" => 2,
                                          "description" => "The two parameter names [p1, p2]: p1 across, p2 up, each over " *
                                                           "its min/max in the model. The other parameters stay at their values."),
        "cycle_ends" => Dict{String, Any}("type" => "boolean", "default" => true,
            "description" => "Compute and draw the homoclinic/heteroclinic/SNIC curves (cycle_end_curves)."),
        "regions" => Dict{String, Any}("type" => "boolean", "default" => true,
            "description" => "Compute, shade and label the regions by their attractors (chart_regions)."),
        "grid" => Dict{String, Any}("type" => "integer", "minimum" => 5, "maximum" => 60, "default" => 25,
            "description" => "Region grid points per parameter (grid² census points; cost grows with grid²)."),
        "sweep_lines" => Dict{String, Any}("type" => "integer", "minimum" => 2, "maximum" => 101, "default" => 21,
            "description" => "Lines per sweep of the cycle-end stage: values of the other parameter at which cycles are " *
                             "followed to find where they end. The cost grows linearly with it."),
        "follow" => Dict{String, Any}("type" => "string", "default" => "both",
            "description" => "The parameter cycles are followed in for the cycle-end curves: \"both\" (one sweep along each, " *
                             "about twice the cost of one; finds curves of any direction) or p1 or p2 (one sweep; misses " *
                             "curves that run nearly parallel to its lines)."),
        "max_period" => Dict{String, Any}("type" => "number", "exclusiveMinimum" => 0, "maximum" => 100_000, "default" => 80,
            "description" => "Period at which a cycle counts as ending at a global bifurcation (cycle_end_curves)."),
        "interior_grid" => Dict{String, Any}("type" => "integer", "minimum" => 0, "maximum" => 20, "default" => 3,
            "description" => "Interior lines in each direction (besides the edges of the box) on which fold/Hopf points are " *
                             "sought and continued (bifurcation_curves). Raise it if a curve is missing."),
        "max_step" => Dict{String, Any}("type" => "number", "exclusiveMinimum" => 0,
            "description" => "Maximum continuation step for the fold/Hopf curves; lower it if they jump or look jagged."),
        "save_path" => SAVE_PATH_SCHEMA),
    read_only = false,
    required = ["model", "parameters"],
    handler = _pc_handler))
