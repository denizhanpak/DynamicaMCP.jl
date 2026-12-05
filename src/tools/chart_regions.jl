# ════════════════════════════════════════════════════════════════════════════
#  Tool: chart_regions — label the regions of a two-parameter plane by the
#  attractors present (analysis in regions.jl)
# ════════════════════════════════════════════════════════════════════════════

function _regions_int(args, key, default, lo, hi)
    v = get(args, key, default)
    v isa Real && isinteger(v) && lo <= v <= hi ||
        throw(ArgumentError("$key must be an integer between $lo and $hi, got $(repr(v))"))
    return Int(v)
end

# the error behind a failed Threads.@threads loop, so the client gets e.g. the DomainError itself
_regions_unwrap(err) = err isa TaskFailedException ? _regions_unwrap(err.task.exception) :
                       err isa CompositeException && !isempty(err.exceptions) ? _regions_unwrap(first(err.exceptions)) : err

# notes on a ChartRegions for the client (shared with parameter_chart)
function _regions_notes(cr::ChartRegions)
    notes = String[]
    n1, n2 = cr.settings.n
    oncurve = count(==(0), cr.region)
    oncurve > 0 && push!(notes, "$oncurve grid point(s) have a non-hyperbolic equilibrium (they lie on a fold/Hopf curve) and belong to no region (id 0)")
    small = [r.id for r in cr.regions if r.small]
    isempty(small) || push!(notes, "regions $small are small (fewer than $(max(3, n1 * n2 ÷ 200)) grid points): thin slivers along a " *
                                   "curve, or doubtful points; refine the grid, narrow the parameter ranges, or check with phase_portrait at their point")
    esc = [r.id for r in cr.regions if !isnan(r.escaped) && r.escaped > 0.01]
    isempty(esc) || push!(notes, "in regions $esc some sampled initial conditions left the state box or diverged (escaped_fraction); " *
                                 "attractors outside the box are not counted: enlarge the box if one may lie outside it")
    failed = count(c -> isnan(c.escaped), cr.census)
    failed > 0 && push!(notes, "the recurrence search failed at $failed grid point(s); there every start was classified by integration " *
                               "instead (their regions have escaped_fraction null)")
    Threads.nthreads() == 1 && push!(notes, "computed on 1 thread; starting the server's Julia with --threads=auto runs grid points in parallel")
    return notes
end

function _regions_handler(args)
    m = parse_model(args["model"])
    p1, p2 = _curves_params(m, args)
    n = _regions_int(args, "grid", 25, 5, 60)
    by = get(args, "by", "full")
    by in ("full", "attractors") || throw(ArgumentError("by must be \"full\" or \"attractors\", got $(repr(by))"))
    nics = _regions_int(args, "n_samples", 30, 1, 500)
    T = get(args, "integration_time", 200)
    T isa Real && 0 < T <= 10_000 || throw(ArgumentError("integration_time must be a number in (0, 10000], got $(repr(T))"))
    repair = get(args, "repair", true)
    repair isa Bool || throw(ArgumentError("repair must be true or false, got $(repr(repair))"))

    # (dynamica_tool keeps whatever the solvers print off stdout)
    cr = try
        chart_regions(m, (p1, p2); n, by = Symbol(by), nics, T = Float64(T), repair = repair ? 2 : 0)
    catch err
        throw(_regions_unwrap(err))
    end

    n1, n2 = string(p1), string(p2)
    regions = region_table(cr)
    # regions with the same label, merged
    groups = Dict{RegionKey, Vector{Int}}()
    for r in cr.regions
        push!(get!(groups, r.key, Int[]), r.id)
    end
    labels = map(sort!(collect(groups); by = g -> -sum(cr.regions[i].cells for i in g[2]))) do (k, ids)
        r = cr.regions[ids[1]]
        Dict{String, Any}("label" => r.label, "detail" => r.detail, "regions" => ids,
                          "area_fraction" => json_round(sum(cr.regions[i].area_fraction for i in ids); sigdigits = 4))
    end

    notes = _regions_notes(cr)
    oncurve = count(==(0), cr.region)

    return Dict{String, Any}(
        "parameters" => [n1, n2],
        "grid" => Dict{String, Any}(n1 => json_parameter.(Ref(m), p1, cr.values[1]), n2 => json_parameter.(Ref(m), p2, cr.values[2])),
        "regions" => regions,
        "label_grid" => [cr.region[:, j] for j in axes(cr.region, 2)],
        "summary" => Dict{String, Any}("region_count" => length(cr.regions), "labels" => labels,
                                       "points_on_curves" => oncurve, "seconds" => json_round(cr.time; sigdigits = 3)),
        "notes" => notes,
        "settings" => Dict{String, Any}("grid" => n, "by" => by, "n_samples" => nics, "integration_time" => Float64(T),
                                        "repair" => repair, "recurrence_grid" => cr.settings.res,
                                        "threads" => Threads.nthreads()))
end

push!(TOOLS, dynamica_tool(
    name = "chart_regions",
    description = """
        Label the regions of a two-parameter plane by the attractors present. On a grid × grid lattice \
        over the min/max ranges of the two parameters, count at every point the stable equilibria, \
        limit cycles and other attractors (and, with by = "full", the saddles and unstable equilibria), \
        then group neighbouring points with equal counts into regions. Use it after bifurcation_curves \
        to say what each region between the fold and Hopf curves contains (e.g. "2 stable eq" = \
        bistability, "1 stable eq + 1 cycle" = rest and oscillation coexist), and to find what those \
        local curves do not show: limit cycles created or destroyed at global bifurcations (homoclinic \
        loops, folds of cycles), and regions where trajectories leave the box. For the attractors at a \
        single parameter point use phase_portrait; for one parameter, equilibrium_branches/limit_cycle.

        How it works, per grid point: (1) all equilibria in the state box are found and classified \
        exactly (interval Newton), so stable equilibria are counted however small their basins; (2) \
        n_samples random initial conditions, plus starts just off every unstable equilibrium along its \
        unstable directions, are mapped to attractors with Attractors.jl's recurrence algorithm on a grid \
        over the state box; (3) every attractor that is not a stable equilibrium is integrated for \
        integration_time and then sampled over 200 time units (doubled up to 3 times while it still \
        drifts), and classified as a limit cycle (periodic; a slow spiral into a weakly stable focus near a \
        Hopf point is recognised with a collocation check and not counted) or an other attractor (bounded \
        but not periodic within the window); (4) copies of one cycle are merged. With repair on, a point \
        with fewer cycles or other attractors than a neighbour is re-run starting on the neighbour's \
        attractors. Regions are groups of grid points with equal counts, connected through edges or \
        corners. A grid point with a non-hyperbolic equilibrium lies on a fold/Hopf curve and gets no \
        region (id 0).

        Cost: grid² points, run in parallel on the server's threads; roughly 0.1-0.2 s per point per \
        thread for 2-3 states (a 25 × 25 grid of a 2-state model took about 22 s on 3 threads, so about \
        a minute on one), plus up to about 30 s of compilation the first time a model is used. It grows \
        with the number of states, n_samples, integration_time and slow transients. Start with the \
        default grid; turning repair off saves about 10-40 %.

        Cannot detect: attractors outside the state box (trajectories that leave it count as escaped: \
        check escaped_fraction and enlarge the box); unstable limit cycles and other repellers (only \
        attractors are found; unstable equilibria are counted); regions thinner than the grid spacing, \
        e.g. a narrow band between a homoclinic and a fold curve (refine the grid or narrow the parameter \
        ranges); whether an other attractor is chaotic or quasiperiodic (phase_portrait at its point gives \
        a Lyapunov exponent); attractors with basins too small for the random starts to hit (stable \
        equilibria are exempt, repair recovers some next to curves); cycles with periods much longer than \
        the sampling window (counted as other) and transients slower than integration_time.

        Output: {"parameters": [p1, p2], "grid": {p1: [grid values], p2: [grid values]}, "regions", \
        "label_grid", "summary", "notes", "settings"}. Each region: "id"; "label" (e.g. "1 stable eq + \
        1 cycle", "no attractor in box"); "detail" (saddles and unstable equilibria, e.g. "1 saddle, \
        1 unstable eq"; empty with by = "attractors"); "counts" {"stable_equilibria", "limit_cycles", \
        "other_attractors", and with by = "full" "saddles", "unstable_equilibria"}; "point" {p1: value, \
        p2: value} (the grid point deepest inside the region: a good place for phase_portrait); \
        "area_fraction" (share of grid points); "cells" (grid points); "depth" (grid steps from "point" \
        to the region's edge); "small" (fewer than max(3, grid²/200) points: a sliver along a curve or a \
        doubtful point); "escaped_fraction" (mean share of sampled starts that left the box or diverged; \
        null where the search failed). The same label can occur in several separate regions. \
        "label_grid" holds the region id of every grid point as grid rows of grid ids: \
        label_grid[i][j] is the region at p2 = grid[p2][i] and p1 = grid[p1][j] (same indices as in the \
        grid lists), so each row runs along p1 and the rows go up in p2 from its minimum: the first row \
        is the bottom edge of a chart with p1 across and p2 up; 0 = on a curve. "summary": "region_count", "labels" (regions merged by label: \
        "label", "detail", "regions" (ids), "area_fraction"; largest first), "points_on_curves", \
        "seconds". "notes": small regions, escaped trajectories, failed searches.""",
    properties = Dict{String, Any}(
        "model" => MODEL_SCHEMA,
        "parameters" => Dict{String, Any}("type" => "array", "items" => Dict("type" => "string"),
                                          "minItems" => 2, "maxItems" => 2,
                                          "description" => "The two parameter names [p1, p2] spanning the plane, " *
                                                           "each swept over its min/max in the model."),
        "grid" => Dict{String, Any}("type" => "integer", "minimum" => 5, "maximum" => 60, "default" => 25,
                                    "description" => "Grid points per parameter (grid² points in all; the cost grows with grid²)."),
        "by" => Dict{String, Any}("type" => "string", "enum" => ["full", "attractors"], "default" => "full",
                                  "description" => "\"full\": regions differ in any count, including saddles and unstable " *
                                                   "equilibria. \"attractors\": only stable equilibria, limit cycles and other " *
                                                   "attractors count, so regions that differ only in unstable sets merge."),
        "n_samples" => Dict{String, Any}("type" => "integer", "minimum" => 1, "maximum" => 500, "default" => 30,
                                         "description" => "Random initial conditions in the state box per grid point (besides the " *
                                                          "starts next to unstable equilibria). More finds attractors with smaller basins."),
        "integration_time" => Dict{String, Any}("type" => "number", "exclusiveMinimum" => 0, "maximum" => 10_000, "default" => 200,
                                                "description" => "Transient integrated before each candidate attractor is classified. " *
                                                                 "Raise it for slowly settling models."),
        "repair" => Dict{String, Any}("type" => "boolean", "default" => true,
                                      "description" => "Re-run points that have fewer cycles or other attractors than a neighbour, " *
                                                       "starting on the neighbour's attractors.")),
    required = ["model", "parameters"],
    handler = _regions_handler))
