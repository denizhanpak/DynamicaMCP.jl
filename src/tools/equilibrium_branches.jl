# ════════════════════════════════════════════════════════════════════════════
#  Tool: equilibrium_branches — one-parameter bifurcation diagram of equilibria
# ════════════════════════════════════════════════════════════════════════════

import Dynamica.BifurcationKit as _branches_BK
const _branches_Logging = Dynamica.Logging   # stdlib, reached through Dynamica so it need not be a dependency

# Normal form of special point `i`, or `nothing` if BifurcationKit cannot compute it.
function _branches_normal_form(br, i)
    try
        _branches_Logging.with_logger(_branches_Logging.NullLogger()) do
            _branches_BK.get_normal_form(br, i; verbose = false)
        end
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
end

# The special point as a Dict, or `nothing` for the continuation's own endpoints.
function _branches_special_point(m, br, i, pname)
    sp = br.specialpoint[i]
    sp.type === :endpoint && return nothing
    d = Dict{String, Any}(
        "parameter" => json_parameter(m, pname, sp.param),
        "state" => json_state(m, [getproperty(sp.printsol, v) for v in statenames(m)]))
    if sp.type === :bp
        # BifurcationKit reports folds as :bp; the normal form says fold, pitchfork or transcritical.
        nf = _branches_normal_form(br, i)
        d["type"] = nf === nothing ? (Dynamica._bp_label(br, i) == "F" ? "fold" : "branch_point") :
                    lowercase(string(nameof(typeof(nf))))
    elseif sp.type === :hopf
        d["type"] = "hopf"
        nf = _branches_normal_form(br, i)
        if nf !== nothing
            d["criticality"] = lowercase(string(nf.type))      # supercritical / subcritical / degenerate
            d["frequency"] = json_round(abs(nf.ω))            # ω of the eigenvalues ±iω; period ≈ 2π/ω
        end
    elseif sp.type === :nd
        d["type"] = "undetermined"
    else
        d["type"] = string(sp.type)
    end
    return d
end

# Index of the branch point closest to (pv, u); BifurcationKit's `idx` is not reliable after `bothside` merging.
function _branches_nearest(br, vars, pv, u)
    P = br.branch.param
    cols = [getproperty(br.branch, v) for v in vars]
    return argmin(j -> (P[j] - pv)^2 + sum((cols[k][j] - u[k])^2 for k in eachindex(vars)), eachindex(P))
end

function _branches_entry(m, br, pname, max_points)
    vars = statenames(m)
    n = length(br.branch)
    specials = Dict{String, Any}[]
    keep = Set(round.(Int, range(1, n; length = min(n, max_points))))
    for i in eachindex(br.specialpoint)
        sp = br.specialpoint[i]
        sp.type === :endpoint && continue
        push!(keep, _branches_nearest(br, vars, sp.param, [getproperty(sp.printsol, v) for v in vars]))
        d = _branches_special_point(m, br, i, pname)
        d === nothing || push!(specials, d)
    end
    idx = sort!(collect(keep))
    col(x, scale) = [json_round(x[j]; scale) for j in idx]
    return Dict{String, Any}(
        "points" => Dict{String, Any}(
            "parameter" => col(br.branch.param, _param_scale(m, pname)),
            "states" => Dict{String, Any}(string(v) => col(getproperty(br.branch, v), hi - lo) for (v, (lo, hi)) in zip(vars, m.bounds)),
            "stable" => Bool[br.branch.stable[j] for j in idx],
            "n_unstable" => Int[br.branch.n_unstable[j] for j in idx]),
        "n_points_computed" => n,
        "special_points" => specials)
end

# Distinct bifurcations by type: the same point reported on two crossing branches counts once.
function _branches_summary(entries, (lo, hi))
    seen = Tuple{String, Float64, Vector{Float64}}[]
    tol = 1e-3 * (hi - lo)
    for e in entries, sp in e["special_points"]
        p = sp["parameter"]; p isa Real || continue
        u = Float64[(x = sp["state"][k]; x isa Real ? x : NaN) for k in sort!(collect(keys(sp["state"])))]
        any(s -> s[1] == sp["type"] && abs(s[2] - p) < tol && all(abs.(s[3] .- u) .< tol), seen) && continue
        push!(seen, (sp["type"], p, u))
    end
    counts = Dict{String, Any}()
    for s in seen
        counts[s[1]] = get(counts, s[1], 0) + 1
    end
    nb = length(entries)
    text = "$nb equilibrium branch$(nb == 1 ? "" : "es"); " *
           (isempty(counts) ? "no bifurcations" : join(["$v $k" for (k, v) in sort!(collect(counts))], ", "))
    return Dict{String, Any}("n_branches" => nb, "bifurcations" => counts, "text" => text)
end

function _branches_handler(args)
    m = parse_model(args["model"])
    pname = Symbol(string(args["parameter"]))
    haskey(m.pbounds, pname) ||
        throw(ArgumentError("unknown parameter \"$pname\"; the model's parameters are $(string.(paramnames(m)))"))
    lo, hi = m.pbounds[pname]
    lo < hi || throw(ArgumentError("parameter \"$pname\" needs min < max to be swept, got [$lo, $hi]"))
    max_points = Int(get(args, "max_points", 60))
    max_points >= 2 || throw(ArgumentError("max_points must be at least 2, got $max_points"))
    interior_grid = Int(get(args, "interior_grid", 0))
    interior_grid >= 0 || throw(ArgumentError("interior_grid must be non-negative, got $interior_grid"))
    interior_points = Float64[Float64(x) for x in something(get(args, "interior_points", nothing), Float64[])]
    switch_branches = get(args, "switch_branches", true) !== false
    kw = haskey(args, "max_step") && args["max_step"] !== nothing ? (; max_step = Float64(args["max_step"])) : (;)

    brs = equilibrium_branches(m, pname; interior_grid, interior_points, switch_branches, kw...)
    entries = [_branches_entry(m, br, pname, max_points) for br in brs]
    return Dict{String, Any}(
        "parameter" => string(pname),
        "range" => [json_number(lo), json_number(hi)],
        "fixed_parameters" => Dict{String, Any}(string(k) => json_parameter(m, k, v) for (k, v) in pairs(m.p) if k != pname),
        "summary" => _branches_summary(entries, (lo, hi)),
        "branches" => entries)
end

push!(TOOLS, dynamica_tool(
    name = "equilibrium_branches",
    description = """
        One-parameter bifurcation diagram of equilibria. Finds every equilibrium in the state box at both \
        ends of the chosen parameter's range (and at optional interior values), follows each one with \
        pseudo-arclength continuation (BifurcationKit) across the whole range, switches onto new branches at \
        pitchfork/transcritical points, and reports the stability along each branch and the bifurcation points \
        detected on it. Use it to see how steady states appear, disappear, merge or change stability as one \
        parameter varies (hysteresis, bistability, onset of oscillations). The other parameters stay at their \
        current values. To continue a fold or Hopf point in two parameters use a two-parameter tool; to follow \
        the limit cycles born at a Hopf point use a limit-cycle tool.

        Output: {"parameter", "range", "fixed_parameters", "summary", "branches": [...]}. "summary" has \
        "n_branches", "bifurcations" ({type: count of distinct points}) and a one-line "text". Each branch has \
        "points" in columns: "parameter" (values), "states" ({state name: values}), "stable" (true when all \
        eigenvalues have negative real part) and "n_unstable" (number of unstable eigenvalues: 0 stable, \
        all = repeller, otherwise saddle); columns are evenly downsampled to about max_points, always keeping \
        the endpoints and the special points ("n_points_computed" is the original count). A branch can fold \
        back, so "parameter" need not be monotonic. "special_points" lists bifurcations on the branch, each with \
        "type", "parameter" and "state". Types: "fold" (saddle-node: two equilibria collide and vanish, the \
        branch turns back), "pitchfork", "transcritical", "branch_point" (a branch point whose kind could not \
        be determined), "hopf" (a complex pair crosses the imaginary axis: limit cycles are born; includes \
        "criticality" supercritical = stable small cycle / subcritical = unstable cycle, and "frequency" ω, \
        period ≈ 2π/ω), "undetermined", and others as named by BifurcationKit. A point where two branches \
        cross appears on both of them. Branches stop where they leave the state box.""",
    properties = Dict{String, Any}(
        "model" => MODEL_SCHEMA,
        "parameter" => Dict{String, Any}("type" => "string",
            "description" => "Name of the parameter to continue in; it is swept over its min..max range from the model."),
        "max_points" => Dict{String, Any}("type" => "integer", "default" => 60, "minimum" => 2,
            "description" => "Maximum number of evenly spaced points reported per branch, plus the special points."),
        "interior_grid" => Dict{String, Any}("type" => "integer", "default" => 0, "minimum" => 0,
            "description" => "Also seed continuation from the equilibria at this many evenly spaced interior parameter " *
                             "values. Raise it (e.g. 3-5) if an isola or a branch that exists only inside the range may be missed."),
        "interior_points" => Dict{String, Any}("type" => "array", "items" => Dict("type" => "number"),
            "description" => "Specific extra parameter values to seed continuation from."),
        "switch_branches" => Dict{String, Any}("type" => "boolean", "default" => true,
            "description" => "Follow the new branches that emanate from pitchfork/transcritical points."),
        "max_step" => Dict{String, Any}("type" => "number",
            "description" => "Largest continuation step (pseudo-arclength). Defaults to 1/35 of the smaller of the " *
                             "parameter range and the state ranges; lower it if the branch jumps or misses a bifurcation.")),
    required = ["model", "parameter"],
    handler = _branches_handler))
