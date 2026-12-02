# ════════════════════════════════════════════════════════════════════════════
#  Tool: limit_cycle — find a periodic orbit (collocation + Floquet) and
#  optionally follow it in a parameter
# ════════════════════════════════════════════════════════════════════════════

# A "no cycle" outcome, reported as a normal result rather than an error.
struct _cycle_NotFound <: Exception
    msg::String
end

_cycle_isbug(err) = err isa Union{InterruptException, MethodError, UndefVarError, UndefKeywordError, TypeError, BoundsError}
_cycle_errsummary(err) = first(split(sprint(showerror, err), '\n'))

_cycle_mult(z) = abs(imag(z)) < 1e-9 ? json_number(real(z)) : json_number(z)
_cycle_samples(n, k) = unique(round.(Int, range(1, n; length = min(n, max(k, 2)))))

# Start points: the client's (missing states default to the box centre), or a few generic
# points around the centre, which is often an equilibrium of symmetric models.
function _cycle_starts(m, init)
    lo, hi = first.(m.bounds), last.(m.bounds)
    c, h = (lo .+ hi) ./ 2, (hi .- lo) ./ 2
    if init !== nothing
        init isa AbstractDict || throw(ArgumentError("initial_state must be an object {state name: value}"))
        names = string.(statenames(m))
        bad = setdiff(collect(keys(init)), names)
        isempty(bad) || throw(ArgumentError("initial_state has unknown states $bad; the states are $names"))
        return [[Float64(get(init, n, c[i])) for (i, n) in enumerate(names)]]
    end
    alt = [isodd(i) ? 1.0 : -1.0 for i in eachindex(c)]
    return [c .+ 0.1 .* h, c .+ 0.5 .* h, c .- 0.5 .* h, c .+ 0.5 .* alt .* h]
end

# Integrate past the transient, then estimate the period of the oscillation from upward
# crossings of the mid-level of the most oscillating state, taking the return (1, 2, ...
# crossings back) that comes closest to the current point, so period-k orbits work too.
# Returns (point on the cycle, period guess) or throws _cycle_NotFound.
function _cycle_guess(m, u0, tint, period_guess)
    scale = last.(m.bounds) .- first.(m.bounds)
    fmt(u) = join(["$n = $(abs(x) < 1e-6s ? 0.0 : round(x; sigdigits = 4))" for (n, x, s) in zip(statenames(m), u, scale)], ", ")
    X, t = trajectory(m, tint, u0; npoints = 2)
    t[end] < tint && throw(_cycle_NotFound("the trajectory left the state box (it diverges, or the start is outside the box)"))
    u1 = collect(X[end])
    window = period_guess === nothing ? tint / 2 : max(tint / 2, 3period_guess)
    X, t = trajectory(m, window, u1; npoints = 20_000)
    t[end] < window && throw(_cycle_NotFound("the trajectory left the state box (it diverges)"))
    U = reduce(hcat, collect.(X))
    rng = [maximum(r) - minimum(r) for r in eachrow(U)] ./ scale
    maximum(rng) < 1e-5 && throw(_cycle_NotFound(
        "the trajectory converged to an equilibrium at ($(fmt(U[:, end])))"))
    period_guess === nothing || return U[:, end], Float64(period_guess)
    k = argmax(rng)
    x = U[k, :]; mid = (maximum(x) + minimum(x)) / 2
    ix = [i for i in 1:length(x)-1 if x[i] < mid <= x[i+1]]
    length(ix) < 3 && throw(_cycle_NotFound(
        "the trajectory does not oscillate within the sampling window (fewer than 3 periods in t = $window); " *
        "it may still be approaching an equilibrium, or the period may be long: increase integration_time or give period_guess"))
    θ = [(mid - x[i]) / (x[i+1] - x[i]) for i in ix]
    tc = [t[i] + s * (t[i+1] - t[i]) for (i, s) in zip(ix, θ)]
    uc = [U[:, i] .+ s .* (U[:, i+1] .- U[:, i]) for (i, s) in zip(ix, θ)]
    n = length(tc)
    d = [sqrt(sum(abs2, (uc[n] .- uc[n-j]) ./ scale)) for j in 1:min(8, n - 1)]
    j = something(findfirst(<(0.02 * maximum(rng)), d), argmin(d))
    return uc[n], tc[n] - tc[n-j]
end

function _cycle_find(m, starts, tint, period_guess, pname, Ntst)
    reasons = String[]
    for u0 in starts
        try
            u, T = _cycle_guess(m, u0, tint, period_guess)
            lc = find_limit_cycle(m, u, T; Ntst, pname)
            amp = maximum((maximum(r) - minimum(r)) / (hi - lo) for (r, (lo, hi)) in zip(eachrow(lc.orbit), m.bounds))
            amp < 1e-5 && throw(_cycle_NotFound("collocation collapsed onto an equilibrium"))
            return lc
        catch err
            _cycle_isbug(err) && rethrow()
            push!(reasons, err isa _cycle_NotFound ? err.msg : "collocation failed: $(_cycle_errsummary(err))")
        end
    end
    fmt(u) = "(" * join(["$n = $(round(x; sigdigits = 4))" for (n, x) in zip(statenames(m), u)], ", ") * ")"
    throw(_cycle_NotFound(length(starts) == 1 ? "from $(fmt(only(starts))), " * only(reasons) :
                          "from the $(length(starts)) default start points around the box centre, " * join(unique(reasons), "; or ")))
end

# Floquet multipliers of `lc`. Dynamica's `lc.multipliers` are exp(T·log μ) = μ^T instead of μ
# (BifurcationKit's `FloquetColl` already returns log μ, not log μ / T), so redo that one step.
function _cycle_multipliers(lc)
    BK = Dynamica.BifurcationKit
    try
        par = BK.getparams(lc.coll)
        return ComplexF64.(exp.(BK.FloquetColl()(lc.coll, BK.po_analytical_jacobian(lc.coll, lc.x, par), dimension(lc.model))[1]))
    catch err
        _cycle_isbug(err) && rethrow()
        return lc.multipliers
    end
end

_cycle_amplitude(m, mins, maxs) =
    Dict{String, Any}(string(n) => Dict("min" => json_number(a), "max" => json_number(b)) for (n, a, b) in zip(statenames(m), mins, maxs))

const _cycle_SP_NAMES = Dict(:fold => "fold of cycles (saddle-node of limit cycles)",
                             :bp => "branch point (a Floquet multiplier crosses +1, but the branch does not turn back: e.g. a pitchfork of cycles)",
                             :pd => "period doubling (a Floquet multiplier crosses -1)",
                             :ns => "Neimark-Sacker / torus bifurcation (a complex pair of multipliers crosses the unit circle)")

# Follow the cycle in `pname` and summarise the branch.
function _cycle_branch(m, lc, pname, max_period, max_steps, npts)
    # Workaround: with mesh adaptation on, BifurcationKit's secant predictor can jump along the
    # branch and turn back spuriously (it re-meshes the current point but not the previous one),
    # and continuation mutates `lc.coll` in place. Follow a copy on a fixed mesh instead.
    coll = Dynamica.setproperties(deepcopy(lc.coll); meshadapt = false)
    lc = LimitCycle(lc.model, coll, lc.x, lc.period, lc.orbit, lc.multipliers, lc.stability)
    br = follow_limit_cycle_branch(lc, pname; max_period, max_steps, detect_bifurcation = 3)
    b = br.branch
    P, per = collect(b.param), collect(b.period)
    vars = statenames(m)
    mins = [collect(getproperty(b, Symbol(v, :_min))) for v in vars]
    maxs = [collect(getproperty(b, Symbol(v, :_max))) for v in vars]
    scale = last.(m.bounds) .- first.(m.bounds)
    amp = [maximum((maxs[i][j] - mins[i][j]) / scale[i] for i in eachindex(vars)) for j in eachindex(P)]
    N = length(P)
    notes = String[]
    pfmt(x) = string(round(x; sigdigits = 4))
    # BifurcationKit continues through a Hopf point (amplitude -> 0) and retraces the same cycles
    # with a phase shift. Keep the stretch around the start point between such collapses.
    p0 = lc.model.p[pname]
    s = something(findfirst(j -> abs(P[j] - p0) < 1e-12 && abs(per[j] - lc.period) < 1e-8, 1:N), argmin(abs.(P .- p0)))
    # the parameter has a local extremum at an interior point of P[j-k:j+k]
    turns(j, k = 2) = (w = P[max(1, j - k):min(N, j + k)]; argmax(w) ∉ (1, length(w)) || argmin(w) ∉ (1, length(w)))
    # a Hopf point: the amplitude has a small local minimum where the parameter turns back
    collapse(j) = 1 < j < N && amp[j] < 0.1 && amp[j] <= amp[j-1] && amp[j] <= amp[j+1] && turns(j)
    a = something(findlast(collapse, 1:s-1), 1)
    z = something(findfirst(collapse, s+1:N), N - s) + s
    for j in unique((a, z))
        collapse(j) && push!(notes, "Hopf bifurcation: the cycle shrinks to an equilibrium at $pname ≈ $(pfmt(P[j]))")
    end
    keep = [j for j in a:z if j == a || !(abs(P[j] - P[j-1]) < 1e-12 && abs(per[j] - per[j-1]) < 1e-10)]
    for j in unique((first(keep), last(keep)))
        per[j] >= 0.9max_period && push!(notes, "the period grows past $(pfmt(max_period)) near $pname ≈ $(pfmt(P[j])): " *
                                               "probably approaching a homoclinic orbit or a saddle-node on the cycle (SNIC)")
    end
    for sp in br.specialpoint
        sp.type === :endpoint && continue
        a <= sp.idx <= z || continue
        # a multiplier crossing +1 where the parameter turns back is a fold of cycles
        type = sp.type === :bp && turns(sp.idx, 3) ? :fold : sp.type
        push!(notes, "$(get(_cycle_SP_NAMES, type, string(type))) at $pname ≈ $(pfmt(sp.param)) (period $(pfmt(sp.printsol.period)))")
    end
    stable = br.stable
    points = map(keep[_cycle_samples(length(keep), npts)]) do j
        Dict{String, Any}("parameter_value" => json_number(P[j]), "period" => json_number(per[j]),
                          "stable" => stable === nothing ? nothing : Bool(stable[j]),
                          "amplitude" => _cycle_amplitude(m, getindex.(mins, j), getindex.(maxs, j)))
    end
    return points, unique(notes)
end

function _cycle_handler(args)
    m = parse_model(args["model"])
    pstr = get(args, "parameter", nothing)
    pname = nothing
    if pstr !== nothing
        pname = Symbol(string(pstr))
        pname in paramnames(m) || throw(ArgumentError("unknown parameter \"$pstr\"; the parameters are $(string.(paramnames(m)))"))
    end
    npts = Int(get(args, "max_points", 60))
    npts >= 2 || throw(ArgumentError("max_points must be at least 2"))
    tint = Float64(get(args, "integration_time", 200))
    tint > 0 || throw(ArgumentError("integration_time must be positive"))
    pg = get(args, "period_guess", nothing)
    pg === nothing || pg > 0 || throw(ArgumentError("period_guess must be positive"))
    Ntst = Int(get(args, "mesh_intervals", 40))
    Ntst >= 4 || throw(ArgumentError("mesh_intervals must be at least 4"))

    out = Dict{String, Any}("parameters" => Dict{String, Any}(string(k) => json_number(v) for (k, v) in pairs(m.p)))
    lc = try
        _cycle_find(m, _cycle_starts(m, get(args, "initial_state", nothing)), tint, pg, pname, Ntst)
    catch err
        err isa _cycle_NotFound || rethrow()
        out["found"] = false
        out["message"] = "No limit cycle found: " * err.msg *
                         ". Try another initial_state (an unstable cycle cannot be reached by forward integration), " *
                         "a longer integration_time, a period_guess, or other parameter values."
        return out
    end

    po = Dynamica.BifurcationKit.get_periodic_orbit(lc.coll, lc.x, Dynamica.BifurcationKit.getparams(lc.coll))
    idx = _cycle_samples(size(lc.orbit, 2), npts)
    orbit = Dict{String, Any}(string(n) => json_number.(lc.orbit[i, idx]) for (i, n) in enumerate(statenames(m)))
    orbit["t"] = json_number.(po.t[idx])
    merge!(out, Dict{String, Any}(
        "found" => true,
        "period" => json_number(lc.period),
        "stable" => lc.stability === :stable,
        "stability" => string(lc.stability),
        "floquet_multipliers" => _cycle_mult.(sort(_cycle_multipliers(lc); by = abs, rev = true)),
        "amplitude" => _cycle_amplitude(m, minimum(lc.orbit; dims = 2), maximum(lc.orbit; dims = 2)),
        "orbit" => orbit))

    if pname !== nothing
        maxp = Float64(get(args, "max_period", 10 * lc.period))
        try
            pts, notes = _cycle_branch(m, lc, pname, maxp, Int(get(args, "max_steps", 200)), npts)
            out["branch_parameter"] = string(pname)
            out["branch"] = pts
            out["branch_special_points"] = notes
        catch err
            _cycle_isbug(err) && rethrow()
            out["branch_error"] = "following the cycle in $pname failed: $(_cycle_errsummary(err))"
        end
    end
    return out
end

push!(TOOLS, dynamica_tool(
    name = "limit_cycle",
    description = """
        Find a limit cycle (periodic orbit) of an ODE model at the parameters' current values, and \
        optionally follow it as one parameter varies. The model is integrated from a start point past \
        its transient; if the trajectory oscillates, its period is estimated and the orbit is refined \
        with orthogonal collocation (BifurcationKit), and its Floquet multipliers give the stability. \
        Use it when the equilibria tool shows unstable spirals or a Hopf bifurcation, or a simulation \
        oscillates. Forward integration only reaches ATTRACTING cycles: an unstable cycle is found only \
        if you give period_guess and an initial_state on it, or by following a stable cycle's branch \
        with "parameter". For chaotic dynamics it may return an unstable periodic orbit embedded in the \
        attractor (stable = false). Collocation takes seconds; following a branch can take tens of seconds.

        Output: "found" (bool). If false, "message" says why (e.g. the trajectory converged to an \
        equilibrium, diverged, or did not oscillate) and what to try. If true: "period"; "stable" \
        (bool) and "stability" ("stable", "unstable", "saddle", "nonhyperbolic" = a multiplier other \
        than the trivial one on the unit circle, often a bifurcation, or "unknown"); \
        "floquet_multipliers" sorted by modulus (one is always ≈ 1, the trivial one; the cycle is \
        stable if all others have modulus < 1; complex ones are {"re", "im"}); "amplitude": {state: \
        {"min", "max"}} over the cycle; "orbit": {state: [values], "t": [times in 0..period]} with at \
        most max_points samples (first = last point); "parameters": the values used. With "parameter": \
        "branch_parameter", "branch": [{"parameter_value", "period", "stable", "amplitude": {state: \
        {"min", "max"}}}] in order along the branch (at most max_points, within the parameter's \
        range), and "branch_special_points": strings naming folds of cycles, period doublings, \
        Neimark-Sacker points, Hopf points where the cycle shrinks to an equilibrium, and a period \
        blow-up (homoclinic/SNIC). "branch_error" replaces these if continuation failed.""",
    properties = Dict{String, Any}(
        "model" => MODEL_SCHEMA,
        "initial_state" => Dict{String, Any}("type" => "object", "additionalProperties" => Dict("type" => "number"),
            "description" => "Start point of the integration, {state name: value}; missing states default to the box centre. " *
                             "Default: try a few points around the centre of the state box."),
        "parameter" => Dict{String, Any}("type" => "string",
            "description" => "If given, also follow the cycle in this parameter over its whole range, in both directions."),
        "max_points" => Dict{String, Any}("type" => "integer", "minimum" => 2, "default" => 60,
            "description" => "Maximum number of orbit samples and of branch points reported."),
        "integration_time" => Dict{String, Any}("type" => "number", "default" => 200,
            "description" => "Transient integration time before the period is measured over a further half of it. " *
                             "Increase it for slow dynamics or long periods (at least ~10 periods)."),
        "period_guess" => Dict{String, Any}("type" => "number",
            "description" => "Approximate period, if known; skips the period estimate from the trajectory."),
        "mesh_intervals" => Dict{String, Any}("type" => "integer", "minimum" => 4, "default" => 40,
            "description" => "Collocation mesh intervals (degree 4 each). Fewer is faster; more for sharp relaxation oscillations."),
        "max_period" => Dict{String, Any}("type" => "number",
            "description" => "Stop following the branch once the period exceeds this (default 10 × the cycle's period)."),
        "max_steps" => Dict{String, Any}("type" => "integer", "default" => 200,
            "description" => "Maximum continuation steps in each direction when following the branch.")),
    required = ["model"],
    handler = _cycle_handler))
