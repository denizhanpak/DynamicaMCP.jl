# ════════════════════════════════════════════════════════════════════════════
#  Tool: cycle_end_curves — curves in a two-parameter plane on which limit
#  cycles end at a global bifurcation (homoclinic, heteroclinic, SNIC), found
#  by Dynamica's period blow-up sweep
# ════════════════════════════════════════════════════════════════════════════

_ce_bool(args, key, default) = (v = get(args, key, default);
    v isa Bool ? v : throw(ArgumentError("$key must be true or false, got $(repr(v))")))

function _ce_max_period(args)
    T = get(args, "max_period", 80)
    T isa Real && isfinite(T) && 0 < T <= 100_000 ||
        throw(ArgumentError("max_period must be a positive number of at most 100000, got $(repr(T))"))
    return Float64(T)
end

# the parameter(s) to follow cycles in: :both (the default: one sweep following each), p1 or p2
function _ce_follow(args, (p1, p2))
    f = get(args, "follow", "both")
    f isa AbstractString && f in ("both", string(p1), string(p2)) ||
        throw(ArgumentError("follow must be \"both\" or one of the two parameters, \"$p1\" or \"$p2\", got $(repr(f))"))
    return Symbol(f)
end

# {swept parameter: values of its sweep lines} for the sweeps that `follow` runs
_ce_sweep_values(m, (p1, p2), follow, n) =
    Dict{String, Any}(string(ps) => json_parameter.(Ref(m), ps, range(m.pbounds[ps]...; length = n))
                      for pf in (follow == :both ? (p1, p2) : (follow,)) for ps in (pf == p1 ? p2 : p1,))

_ce_point(m, (p1, p2), q) = Dict{String, Any}(string(p1) => json_parameter(m, p1, q.p1), string(p2) => json_parameter(m, p2, q.p2))

# maximal runs of one kind along each curve: [{"curve", "kind", "points", "from", "to"}, ...]
function _ce_runs(m, ce::CycleEndCurves)
    runs = Dict{String, Any}[]
    for (i, cv) in enumerate(ce.curves), (kind, pts) in cycle_end_segments(cv)
        push!(runs, Dict{String, Any}("curve" => i, "kind" => string(kind), "points" => length(pts),
                                      "from" => _ce_point(m, ce.params, first(pts)), "to" => _ce_point(m, ce.params, last(pts))))
    end
    return runs
end

_ce_count_by(kinds) = Dict{String, Any}(k => count(==(k), kinds) for k in unique(kinds))

# compact description of a CycleEndCurves: counts by kind and the runs
_ce_summary(ce::CycleEndCurves, runs) = Dict{String, Any}(
    "curve_count" => length(ce.curves),
    "point_count" => sum(length, ce.curves; init = 0),
    "points_by_kind" => _ce_count_by([string(q.kind) for cv in ce.curves for q in cv]),
    "runs_by_kind" => _ce_count_by([r["kind"] for r in runs]))

function _ce_handler(args)
    m = parse_model(args["model"])
    p1, p2 = _curves_params(m, args)
    n = _regions_int(args, "sweep_lines", 21, 2, 101)
    follow = _ce_follow(args, (p1, p2))
    max_period = _ce_max_period(args)
    max_points = _curves_int(args, "max_points", 60, 2)
    sim = _ce_bool(args, "simulation_seeds", true)
    extend = _ce_bool(args, "extend_snic", true)

    t = @elapsed ce = cycle_end_curves(m, (p1, p2); n, follow, max_period, sim_seeds = sim, extend_snic = extend)
    n1, n2 = string(p1), string(p2)
    curves = map(ce.curves) do cv
        segs = cycle_end_segments(cv)
        # keep both ends of every run (where the kind changes)
        bounds = cumsum([length(pts) for (_, pts) in segs])
        keep = unique(vcat(bounds, bounds[1:end-1] .+ 1))
        idx = _curves_sample(length(cv), max_points, keep)
        Dict{String, Any}("total_points" => length(cv),
            "kinds" => [Dict{String, Any}("kind" => string(k), "points" => length(pts)) for (k, pts) in segs],
            "points" => [merge(_ce_point(m, (p1, p2), cv[j]),
                               Dict{String, Any}("kind" => string(cv[j].kind), "followed" => string(cv[j].followed),
                                                 "period" => json_round(cv[j].period; sigdigits = 4),
                                                 "error_estimate" => json_round(cv[j].error_estimate; sigdigits = 2)))
                         for j in idx])
    end
    runs = _ce_runs(m, ce)
    notes = copy(ce.notes)
    isempty(ce.curves) && pushfirst!(notes, "no cycle end found: no limit cycle reached max_period on any sweep line " *
        "(the notes below give the reasons line by line)")
    return Dict{String, Any}(
        "parameters" => [n1, n2],
        "followed" => string(follow),
        "curves" => curves,
        "runs" => runs,
        "summary" => _ce_summary(ce, runs),
        "notes" => notes,
        "seconds" => json_round(t; sigdigits = 3),
        "settings" => Dict{String, Any}("sweep_lines" => n, "follow" => string(follow),
                                        "sweep_values" => _ce_sweep_values(m, (p1, p2), follow, n),
                                        "max_period" => max_period, "simulation_seeds" => sim, "extend_snic" => extend))
end

push!(TOOLS, dynamica_tool(
    name = "cycle_end_curves",
    description = """
        Find the curves in a two-parameter plane on which a limit cycle is destroyed by a global \
        bifurcation, which fold and Hopf curves (bifurcation_curves) do not show: a homoclinic orbit \
        to a saddle ("homoclinic"), a heteroclinic cycle through several saddles ("heteroclinic"), or a \
        saddle-node appearing on the cycle (SNIC, "snic"; it lies on a fold curve). Use it after \
        bifurcation_curves when a Hopf curve creates a cycle whose other end is unexplained, or when \
        chart_regions shows a region boundary that no local curve explains. For the cycle at one \
        parameter point use limit_cycle; to see everything at once, parameter_chart draws these curves \
        with the fold/Hopf curves and the regions.

        How it works (period blow-up sweep): with follow = "both" (the default) two sweeps run, one \
        following each parameter. A sweep following p1 samples p2 on sweep_lines equally spaced values \
        over its range; on each such line, limit cycles are seeded at the Hopf points of the \
        equilibrium branches and (simulation_seeds) from simulations at a few values of p1, and each \
        cycle is continued in p1 (collocation with an adaptive mesh, BifurcationKit) until its period \
        exceeds max_period. The end is classified by the equilibria on the last orbit: one saddle → \
        homoclinic, two or more → heteroclinic, none → a saddle-node searched near the orbit's slowest \
        point (SNIC). Homoclinic and heteroclinic ends are extrapolated from the periods T/2, 3T/4 and \
        T (Aitken; the parameter converges exponentially in T); SNIC ends are snapped onto the fold \
        (f = 0, det J = 0, by Newton). An end that fits none of these is "unknown". Ends on \
        consecutive lines are linked into curves, and the curves of the two sweeps are merged where \
        they coincide, so each curve is reported once whichever way it runs. A curve can change kind, \
        e.g. homoclinic → SNIC where it meets a fold (a saddle-node loop point). With extend_snic, \
        each run of SNIC points is extended along its fold curve (from bifurcation_curves) toward the \
        edge of the chart, the next sweep line or a codim-2 point; a point on the fold is added only \
        if a sweep through it finds a SNIC there.

        Cost: measured with the defaults (21 lines per sweep, both sweeps), after compilation: about \
        75 s for the single loop of the tutorial and 45 s for the 3-neuron CTRNN; the first call on a \
        new model adds up to a minute of compilation. One sweep (follow = p1 or p2) costs less (46 s \
        instead of 70 s on the single loop); \
        the cost grows linearly with sweep_lines, and with max_period and the number of cycles. Not \
        threaded.

        Limits (measured on models with known answers): near degenerate corners (e.g. where a \
        homoclinic curve ends at a Bogdanov-Takens or double-zero point, or where the cycle period \
        grows slowly) the extrapolation loses accuracy (check error_estimate) or the end is reported \
        as "unknown". Next to a saddle-node loop point a homoclinic end and the fold lie within about \
        1e-4 of each other, and an end there can carry either kind. The point where a homoclinic curve \
        meets a fold is located only to within the sweep spacing (or the SNIC extension). Lines on \
        which no end is found are listed in "notes" with the reason (no cycle found, branches reaching \
        the edge of the followed range, stalling, turning back, running out of steps). Unstable cycles \
        are found only when they are born at a Hopf point on a sweep line; cycles that end at the edge \
        of the box or of the followed range produce no point. max_period should be several times the \
        longest period of the cycles of interest (accuracy improves with it, cost grows).

        Output: {"parameters": [p1, p2], "followed" ("both", p1 or p2), "curves", "runs", "summary", \
        "notes", "seconds", "settings"}. Each curve: "points" ordered along the curve, each {p1 name: \
        value, p2 name: value, "kind", "followed" (the parameter that sweep followed: the other one was \
        fixed at this point's value), "period" (of the last cycle computed), "error_estimate" \
        (difference from a cruder estimate of the same end; it can underestimate the error near \
        degenerate points)}, downsampled to at most max_points but keeping both ends of every run of \
        one kind; "total_points"; "kinds" (the runs along the curve: [{"kind", "points"}]). "runs": every \
        run of one kind on every curve, with "curve" (index, from 1), "kind", "points", "from" and "to" \
        ({p1, p2}). "summary": "curve_count", "point_count", "points_by_kind", "runs_by_kind". \
        "notes": lines without an end and why, failed seeds, branches that stopped below max_period, \
        the SNIC extensions. "settings" includes "sweep_values" ({swept parameter: the values of its \
        lines}, one entry per sweep). Numbers are rounded to 10 significant digits (periods to 4, \
        error estimates to 2).""",
    properties = Dict{String, Any}(
        "model" => MODEL_SCHEMA,
        "parameters" => Dict{String, Any}("type" => "array", "items" => Dict("type" => "string"),
                                          "minItems" => 2, "maxItems" => 2,
                                          "description" => "The two parameter names [p1, p2] spanning the plane, " *
                                                           "each swept over its min/max in the model."),
        "sweep_lines" => Dict{String, Any}("type" => "integer", "minimum" => 2, "maximum" => 101, "default" => 21,
            "description" => "Lines per sweep: equally spaced values of the swept parameter (the one not followed) at " *
                             "which cycles are continued. The cost grows linearly with it."),
        "follow" => Dict{String, Any}("type" => "string", "default" => "both",
            "description" => "\"both\" (default): one sweep following p1 and one following p2, merged, so curves of any " *
                             "direction are found (about twice the cost of one sweep). p1 or p2: one sweep, which misses " *
                             "curves that run nearly parallel to its lines."),
        "max_period" => Dict{String, Any}("type" => "number", "exclusiveMinimum" => 0, "maximum" => 100_000, "default" => 80,
            "description" => "A cycle branch counts as ending at a global bifurcation when its period exceeds this. " *
                             "Use several times the longest period of the cycles of interest."),
        "max_points" => Dict{String, Any}("type" => "integer", "minimum" => 2, "default" => 60,
            "description" => "Maximum number of points returned per curve."),
        "simulation_seeds" => Dict{String, Any}("type" => "boolean", "default" => true,
            "description" => "Also seed cycles found by simulation (attracting cycles not born at a Hopf point on the " *
                             "line, e.g. created by a fold of cycles). Turning it off is faster but can miss curves."),
        "extend_snic" => Dict{String, Any}("type" => "boolean", "default" => true,
            "description" => "Extend each run of SNIC points along its fold curve between and beyond the sweep lines, " *
                             "adding only points where a sweep finds a SNIC (computes the fold curves if needed).")),
    required = ["model", "parameters"],
    handler = _ce_handler))
