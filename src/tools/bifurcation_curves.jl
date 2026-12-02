# ════════════════════════════════════════════════════════════════════════════
#  Tool: bifurcation_curves — fold and Hopf curves in a two-parameter plane
# ════════════════════════════════════════════════════════════════════════════

const _CURVES_CODIM2_NAMES = Dict(:bt => "bogdanov-takens", :cusp => "cusp", :zh => "zero-hopf",
                                  :hh => "hopf-hopf", :gh => "bautin")

# a parameter value, rounded to keep the output compact
_curves_num(x::Real) = json_number(isfinite(x) ? round(Float64(x); sigdigits = 7) : x)

_curves_kind(c) = occursin("Hopf", string(typeof(c.kind))) ? "hopf" : "fold"

function _curves_int(args, key, default, lo)
    v = get(args, key, default)
    v isa Real && isinteger(v) && v >= lo || throw(ArgumentError("$key must be an integer ≥ $lo, got $(repr(v))"))
    return Int(v)
end

function _curves_params(m, args)
    ps = get(args, "parameters", nothing)
    ps isa AbstractVector && length(ps) == 2 && all(p -> p isa AbstractString, ps) ||
        throw(ArgumentError("parameters must be an array of exactly two parameter names, got $(repr(ps))"))
    known = string.(paramnames(m))
    for p in ps
        p in known || throw(ArgumentError("unknown parameter \"$p\"; the model's parameters are $known"))
    end
    ps[1] == ps[2] && throw(ArgumentError("parameters must be two different names, got \"$(ps[1])\" twice"))
    return Symbol(ps[1]), Symbol(ps[2])
end

# Indices of at most `n` points of a branch of length `len`: the endpoints, the `keep` indices
# (codim-2 points), and evenly spaced indices in between.
function _curves_sample(len, n, keep)
    keep = unique(vcat(1, len, keep))
    budget = n - length(keep)
    even = budget > 0 ? round.(Int, range(1, len; length = min(budget + 2, len))) : Int[]
    return sort!(unique!(vcat(keep, even)))
end

function _curves_handler(args)
    m = parse_model(args["model"])
    p1, p2 = _curves_params(m, args)
    max_points = _curves_int(args, "max_points", 60, 2)
    interior_grid = _curves_int(args, "interior_grid", 0, 0)
    kw = (;)
    if get(args, "max_step", nothing) !== nothing
        s = args["max_step"]
        s isa Real && s > 0 || throw(ArgumentError("max_step must be a positive number, got $(repr(s))"))
        kw = (; max_step = Float64(s))
    end

    bc = bifurcation_curves(m, (p1, p2); interior_grid, kw...)
    n1, n2 = string(p1), string(p2)
    δ = 0.01 * sum(hi - lo for (lo, hi) in (Dynamica._prange(m, p1), Dynamica._prange(m, p2)))
    # the curve's special point that `bc.points` reports for `q` (codim-2 points outside the box are not reported)
    matches(sp, q) = sp.type == q.type && hypot(getproperty(sp.printsol, p1) - q.p1, getproperty(sp.printsol, p2) - q.p2) < δ

    curves = map(bc.curves) do c
        P1, P2 = getproperty(c.branch, p1), getproperty(c.branch, p2)
        keep = Int[]
        for sp in c.specialpoint, q in bc.points
            matches(sp, q) || continue
            a, b = getproperty(sp.printsol, p1), getproperty(sp.printsol, p2)
            push!(keep, argmin(j -> hypot(P1[j] - a, P2[j] - b), eachindex(P1)))
        end
        idx = _curves_sample(length(P1), max_points, keep)
        Dict{String, Any}("kind" => _curves_kind(c), "total_points" => length(P1),
                          "points" => [Dict{String, Any}(n1 => _curves_num(P1[j]), n2 => _curves_num(P2[j])) for j in idx])
    end

    points = map(bc.points) do q
        d = Dict{String, Any}("kind" => _CURVES_CODIM2_NAMES[q.type], n1 => _curves_num(q.p1), n2 => _curves_num(q.p2))
        sps = [sp for c in bc.curves for sp in c.specialpoint if matches(sp, q)]
        if !isempty(sps)
            sp = argmin(sp -> hypot(getproperty(sp.printsol, p1) - q.p1, getproperty(sp.printsol, p2) - q.p2), sps)
            d["state"] = Dict{String, Any}(string(v) => _curves_num(getproperty(sp.printsol, v)) for v in statenames(m))
        end
        d
    end

    count_by(kinds) = Dict{String, Any}(k => count(==(k), kinds) for k in unique(kinds))
    return Dict{String, Any}(
        "parameters" => [n1, n2],
        "curves" => curves,
        "codim2_points" => points,
        "summary" => Dict{String, Any}("curves" => count_by([c["kind"] for c in curves]),
                                       "codim2_points" => count_by([p["kind"] for p in points])))
end

push!(TOOLS, dynamica_tool(
    name = "bifurcation_curves",
    description = """
        Compute the two-parameter bifurcation diagram (parameter chart) of an ODE model: the curves \
        in the (p1, p2) plane where equilibria undergo a fold (saddle-node) or a Hopf bifurcation, and \
        the codimension-2 points on them: Bogdanov-Takens, cusp, zero-Hopf (fold-Hopf), Hopf-Hopf and \
        Bautin (generalized Hopf). Both parameters are swept over their min/max range in the model. \
        Use it to map which regions of a parameter plane have different numbers or stability of \
        equilibria, or to locate organizing centres (e.g. a cusp where bistability is born, a BT point \
        where a Hopf curve meets a fold curve). For one parameter at a time, use a one-parameter \
        continuation tool instead.

        How it works: equilibrium branches in p1 are computed at the min and max of p2 (and at \
        `interior_grid` extra p2 values); every fold and Hopf point found on them is continued in \
        (p1, p2) until it leaves the parameter/state box. A curve that never crosses those p2 lines \
        (e.g. a closed curve, or one ending at a cusp inside the box) can be missed: raise \
        `interior_grid` (e.g. 3-5) if the chart looks incomplete. Typically takes seconds.

        Output: {"parameters": [p1, p2], "curves": [...], "codim2_points": [...], "summary": {...}}. \
        Each curve has "kind" ("fold" or "hopf"), "points" (ordered along the curve, each {p1 name: value, \
        p2 name: value}, downsampled to at most max_points but always keeping both ends and the codim-2 \
        points) and "total_points" (before downsampling). Crossing a fold curve creates or destroys a pair \
        of equilibria; crossing a Hopf curve changes an equilibrium's stability and creates or destroys a \
        limit cycle. One fold curve may pass through a cusp, so the two fold branches meeting there can \
        appear as a single curve. Each codim-2 point has "kind" ("bogdanov-takens", "cusp", "zero-hopf", \
        "hopf-hopf" or "bautin"), its two parameter values and "state" ({state name: value} of the \
        equilibrium there). "summary" counts curves and codim-2 points by kind. Empty lists mean no fold \
        or Hopf bifurcation was found in the box.""",
    properties = Dict{String, Any}(
        "model" => MODEL_SCHEMA,
        "parameters" => Dict{String, Any}("type" => "array", "items" => Dict("type" => "string"),
                                          "minItems" => 2, "maxItems" => 2,
                                          "description" => "The two parameter names [p1, p2] spanning the chart, " *
                                                           "each swept over its min/max in the model."),
        "max_points" => Dict{String, Any}("type" => "integer", "minimum" => 2, "default" => 60,
                                          "description" => "Maximum number of points returned per curve."),
        "interior_grid" => Dict{String, Any}("type" => "integer", "minimum" => 0, "default" => 0,
                                             "description" => "Number of extra, evenly spaced p2 values (besides its min and max) " *
                                                              "at which to look for fold/Hopf points to continue. Raise it if curves are missing."),
        "max_step" => Dict{String, Any}("type" => "number", "exclusiveMinimum" => 0,
                                        "description" => "Maximum continuation step. Defaults to about 1/35 of the smallest " *
                                                         "parameter/state range; lower it if curves jump or look jagged.")),
    required = ["model", "parameters"],
    handler = _curves_handler))
