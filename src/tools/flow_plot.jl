# ════════════════════════════════════════════════════════════════════════════
#  Tool: flow_plot — trajectories through a lattice of initial conditions,
#  projected onto 2 or 3 state variables
# ════════════════════════════════════════════════════════════════════════════

const _flow_MAX_POINTS = 2000
# Samples per trajectory (per direction): fine for few trajectories, bounded in total.
_flow_npoints(ntraj) = clamp(round(Int, 150_000 / ntraj), 150, 1000)

# Default lattice points per dimension for a lattice spanning `d` states.
_flow_default_n(d) = d == 1 ? 20 : d == 2 ? 10 : d == 3 ? 5 : 3

_flow_fmt(x) = string(round(x; sigdigits = 4))

# The states the lattice spans: the client's list, or the plotted states.
function _flow_lattice_states(m, args, plotted)
    given = get(args, "lattice_states", nothing)
    given === nothing && return plotted
    names = statenames(m)
    given isa AbstractVector && !isempty(given) ||
        throw(ArgumentError("lattice_states must be a non-empty array of state names"))
    vs = Symbol.(string.(given))
    bad = setdiff(vs, names)
    isempty(bad) || throw(ArgumentError("lattice_states has unknown states $(string.(bad)); the states are $(string.(names))"))
    allunique(vs) || throw(ArgumentError("lattice_states must not repeat a name"))
    return vs
end

# Values of the states the lattice does not span: initial_state, else the box centre.
# Values given for lattice states are ignored (the lattice sets them).
function _flow_fixed(m, init, lattice)
    names = statenames(m)
    c = [(lo + hi) / 2 for (lo, hi) in m.bounds]
    init === nothing && (init = Dict{String, Any}())
    init isa AbstractDict || throw(ArgumentError("initial_state must be an object {state name: value}"))
    bad = setdiff(string.(collect(keys(init))), string.(names))
    isempty(bad) || throw(ArgumentError("initial_state has unknown states $bad; the states are $(string.(names))"))
    fixed = Dict{Symbol, Float64}()
    for (i, n) in enumerate(names)
        n in lattice && continue
        v = Float64(get(init, string(n), c[i]))
        lo, hi = m.bounds[i]
        lo <= v <= hi || throw(ArgumentError("initial_state $n = $v is outside its range [$lo, $hi]"))
        fixed[n] = v
    end
    return fixed
end

# Lattice coordinates along state i: the centres of n equal cells of [min, max], so every
# point is strictly inside the box and the lattice is symmetric about the box centre.
function _flow_coords(m, i, n)
    lo, hi = m.bounds[i]
    h = (hi - lo) / n
    return [lo + (k - 0.5) * h for k in 1:n]
end

_flow_inbox(m, x) = all(i -> m.bounds[i][1] <= x[i] <= m.bounds[i][2], eachindex(m.bounds))

# Integrate through every lattice point and collect the projections onto `idx` as one polyline
# for a single `lines!` call: the in-box stretches of each trajectory, separated by NaN points
# (so a trajectory that leaves the box and comes back is not joined by a chord), with the time
# fraction of each point (0 at the start, 1 at the end of the integrated time) for the colour.
# Also counts trajectories that `trajectory` stopped early because they left the box enlarged by 10 %.
function _flow_integrate(m, u0s, T, backward, idx)
    P = typeof(Dynamica._pt(zeros(length(idx))))
    pts, ts = P[], Float64[]
    nan = Dynamica._pt(fill(NaN32, length(idx)))
    fwd_left = bwd_left = 0
    npoints = _flow_npoints(length(u0s))
    for u0 in u0s
        Xf, tf = trajectory(m, T, u0; npoints)
        fwd_left += tf[end] < T
        X, t = collect(Xf), tf
        if backward
            Xb, tb = trajectory(m, -T, u0; npoints)
            bwd_left += -tb[end] < T
            X = vcat(reverse(collect(Xb)), X[2:end])
            t = vcat(reverse(tb), tf[2:end])   # tb runs 0 → -T
        end
        t = (t .- first(t)) ./ max(last(t) - first(t), eps())
        prev = false
        for (x, s) in zip(X, t)
            inb = _flow_inbox(m, x)
            if inb
                push!(pts, Dynamica._pt(x[idx])); push!(ts, s)
            elseif prev
                push!(pts, nan); push!(ts, NaN)
            end
            prev = inb
        end
        prev && (push!(pts, nan); push!(ts, NaN))
    end
    return pts, ts, fwd_left, bwd_left
end

# plasma without its palest yellows, which vanish on a white background
_flow_colormap() = CairoMakie.Makie.to_colormap(:plasma)[1:215]

function _flow_handler(args)
    m = parse_model(args["model"])
    names = statenames(m)
    vars = plot_states(m, args)
    idx = [findfirst(==(v), names) for v in vars]
    lattice = _flow_lattice_states(m, args, vars)
    lidx = [findfirst(==(v), names) for v in lattice]
    d = length(lattice)

    n = Int(get(args, "lattice_points", _flow_default_n(d)))
    n >= 2 || throw(ArgumentError("lattice_points must be at least 2"))
    total = big(n)^d
    total <= _flow_MAX_POINTS || throw(ArgumentError(
        "the lattice would have $n^$d = $total initial conditions, more than the limit of $_flow_MAX_POINTS; " *
        "use fewer lattice_points (at most $(floor(Int, _flow_MAX_POINTS^(1 / d) + 1e-9)) for $d lattice states) " *
        "or fewer lattice_states"))
    T = Float64(get(args, "integration_time", 20))
    T > 0 && isfinite(T) || throw(ArgumentError("integration_time must be a positive number"))
    backward = Bool(get(args, "backward", true))
    show_ics = Bool(get(args, "show_initial_conditions", true))
    fixed = _flow_fixed(m, get(args, "initial_state", nothing), lattice)

    base = [get(fixed, v, 0.0) for v in names]
    coords = [_flow_coords(m, i, n) for i in lidx]
    u0s = map(vec(collect(Iterators.product(coords...)))) do c
        u = copy(base)
        u[lidx] .= c
        u
    end

    # figure
    is3d = length(vars) == 3
    proj = "(" * join(string.(vars), ", ") * ")"
    title = "Flow of the $(length(names))-state model projected onto $proj"
    sub = String[]
    push!(sub, "$(join(fill(string(n), d), "×")) lattice in (" * join(string.(lattice), ", ") * ")")
    isempty(fixed) || push!(sub, join(["$k = $(_flow_fmt(fixed[k]))" for k in names if haskey(fixed, k)], ", "))
    push!(sub, backward ? "t ∈ [-$(_flow_fmt(T)), $(_flow_fmt(T))]" : "t ∈ [0, $(_flow_fmt(T))]")
    isempty(m.p) || push!(sub, join(["$k = $(_flow_fmt(v))" for (k, v) in pairs(m.p)], ", "))
    fig = Figure(size = is3d ? (760, 720) : (680, 700))
    # Axis3 has no subtitle, so both lines are Labels above the axis
    ax = plot_axis(fig[3, 1], m, vars)
    CairoMakie.Label(fig[1, 1:2], title; fontsize = 16, font = :bold, tellwidth = false)
    CairoMakie.Label(fig[2, 1:2], join(sub, ";  "); fontsize = 12, color = :gray30, tellwidth = false,
                     word_wrap = true)
    CairoMakie.rowgap!(fig.layout, 1, 4)
    pts, ts, fwd_left, bwd_left = _flow_integrate(m, u0s, T, backward, idx)
    lw = length(u0s) > 300 ? 0.7 : is3d ? 0.9 : 1.2
    if !isempty(pts)
        CairoMakie.lines!(ax, pts; color = ts, colormap = _flow_colormap(), colorrange = (0, 1), linewidth = lw)
    end
    if show_ics
        P0 = [Dynamica._pt(u[idx]) for u in u0s]
        if is3d
            CairoMakie.scatter!(ax, P0; color = :black, markersize = 4)
        else
            # arrowheads along the flow; the axis is square, so scale by the axis ranges
            L = [m.bounds[i][2] - m.bounds[i][1] for i in idx]
            V = [m.f(u, m.p)[idx] ./ L for u in u0s]
            rot = [atan(v[2], v[1]) for v in V]
            mk = [all(isfinite, v) && hypot(v...) > 0 ? :rtriangle : :circle for v in V]
            CairoMakie.scatter!(ax, P0; color = :black, marker = mk, rotation = rot,
                                markersize = [k === :circle ? 5 : 9 for k in mk])
        end
    end
    CairoMakie.Colorbar(fig[3, 2]; colormap = _flow_colormap(), limits = (0, 1), ticks = ([0, 1], ["start", "end"]),
                        label = "time along each trajectory", height = CairoMakie.Relative(0.5))

    width(i) = m.bounds[i][2] - m.bounds[i][1]
    lat = Dict{String, Any}(string(v) => Dict{String, Any}("min" => json_round(first(c); scale = width(i)),
                                                           "max" => json_round(last(c); scale = width(i)), "points" => n)
                            for (v, c, i) in zip(lattice, coords, lidx))
    summary = Dict{String, Any}(
        "plotted_states" => string.(vars),
        "dims" => length(vars),
        "n_trajectories" => length(u0s),
        "lattice_states" => string.(lattice),
        "lattice_points_per_state" => n,
        "lattice" => lat,
        "fixed_states" => Dict{String, Any}(string(k) => json_round(v; scale = width(findfirst(==(k), names))) for (k, v) in fixed),
        "integration_time" => json_number(T),
        "backward" => backward,
        "left_box_forward" => fwd_left,
        "left_box_backward" => bwd_left,
        "parameters" => json_parameters(m))
    return plot_result(fig, summary; save_path = get(args, "save_path", nothing))
end

push!(TOOLS, dynamica_tool(
    name = "flow_plot",
    description = """
        Plot the flow of an ODE model: trajectories through a lattice of initial conditions, drawn as \
        a 3D (default: the first three states) or 2D projection onto chosen state variables. Use it to \
        see the global picture of the dynamics: attractors, basins, invariant planes, transients. Works \
        for any number of states (N ≥ 2): the lattice spans "lattice_states" (default: the plotted \
        states) and every other state is held at its "initial_state" value (default: the centre of its \
        range). The lattice uses the centres of lattice_points equal cells along each spanned state's \
        [min, max] range, so all points lie strictly inside the state box (lattice_points = 2 gives the \
        points at 1/4 and 3/4 of each range); at most $_flow_MAX_POINTS initial conditions in total. \
        Each trajectory is integrated for integration_time, by default both forward and backward \
        through its lattice point, and stops early if it leaves the state box enlarged by 10 %; only \
        the parts inside the state box are drawn. \
        Each trajectory is coloured by time from its start (dark purple) to its end (yellow), so \
        attractors show up yellow; in 2D the lattice points are drawn as arrowheads along the flow. Plot limits are the state ranges. 3D plots of a few hundred trajectories take a few seconds.

        Output: a PNG image, then JSON with "plotted_states", "dims" (2 or 3), "n_trajectories", \
        "lattice_states", "lattice_points_per_state", "lattice": {state: {"min", "max", "points"}} \
        (the outermost lattice coordinates), "fixed_states": {state: value} for states not spanned by \
        the lattice, "integration_time", "backward", "left_box_forward" / "left_box_backward" (how \
        many trajectories left the box before integration_time forward / backward in time, e.g. \
        because they diverge), "parameters" (the values used), and "saved_to" if save_path was given.""",
    properties = Dict{String, Any}(
        "model" => MODEL_SCHEMA,
        "states" => PLOT_STATES_SCHEMA,
        "dims" => PLOT_DIMS_SCHEMA,
        "lattice_states" => Dict{String, Any}("type" => "array", "items" => Dict("type" => "string"), "minItems" => 1,
            "description" => "State variables the lattice of initial conditions spans (any subset, including all " *
                             "states). Default: the plotted states."),
        "lattice_points" => Dict{String, Any}("type" => "integer", "minimum" => 2,
            "description" => "Lattice points along each lattice state. Default: 20 for 1 lattice state, 10 for 2, " *
                             "5 for 3, 3 for more. The total (lattice_points ^ number of lattice states) may be at " *
                             "most $_flow_MAX_POINTS."),
        "initial_state" => Dict{String, Any}("type" => "object", "additionalProperties" => Dict("type" => "number"),
            "description" => "Values {state name: value} of the states NOT spanned by the lattice; missing ones " *
                             "default to the centre of their range. Values for lattice states are ignored."),
        "integration_time" => Dict{String, Any}("type" => "number", "default" => 20,
            "description" => "Integration time of each trajectory (in each direction if backward is true)."),
        "backward" => Dict{String, Any}("type" => "boolean", "default" => true,
            "description" => "Also integrate backward in time, so each trajectory passes through its lattice point."),
        "show_initial_conditions" => Dict{String, Any}("type" => "boolean", "default" => true,
            "description" => "Mark the lattice points (projected): arrowheads along the flow in 2D, small black dots in 3D."),
        "save_path" => SAVE_PATH_SCHEMA),
    read_only = false,
    required = ["model"],
    handler = _flow_handler))
