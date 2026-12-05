# ════════════════════════════════════════════════════════════════════════════
#  Tool: limit_cycle — find a periodic orbit (collocation + Floquet) and
#  optionally follow it in a parameter
# ════════════════════════════════════════════════════════════════════════════

# A "no cycle" outcome, reported as a normal result rather than an error.
struct _cycle_NotFound <: Exception
    msg::String
end

# run f() without log messages (BifurcationKit warns about eigenvalue counts during continuation)
_cycle_quiet(f) = Dynamica.Logging.with_logger(f, Dynamica.Logging.NullLogger())
_cycle_isbug(err) = err isa Union{InterruptException, MethodError, UndefVarError, UndefKeywordError, TypeError, BoundsError}
_cycle_errsummary(err) = first(split(sprint(showerror, err), '\n'))

_cycle_mult(z) = abs(imag(z)) < 1e-9 ? json_round(real(z)) : json_round(z; scale = 1)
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
    Dict{String, Any}(string(n) => Dict("min" => json_round(a; scale = hi - lo), "max" => json_round(b; scale = hi - lo))
                      for (n, a, b, (lo, hi)) in zip(statenames(m), mins, maxs, m.bounds))

const _cycle_SP_NAMES = Dict(:fold => "fold of cycles (saddle-node of limit cycles)",
                             :bp => "branch point (a Floquet multiplier crosses +1, but the branch does not turn back: e.g. a pitchfork of cycles)",
                             :pd => "period doubling (a Floquet multiplier crosses -1)",
                             :ns => "Neimark-Sacker / torus bifurcation (a complex pair of multipliers crosses the unit circle)")

# ── following the cycle in a parameter ──────────────────────────────────────
#
# BifurcationKit follows the cycle with mesh adaptation on (as `find_limit_cycle` sets it), and the
# period blow-ups at the ends of the branch are located and classified by Dynamica's cycle-end
# sweep (`cycle_end_curves`). Mesh adaptation was once switched off here, because with it the
# branch sometimes turned back spuriously a few steps after the start. On a fixed mesh, however, the
# fast part of a long-period orbit falls between a few mesh points: the collocation error grows with
# the period, the period blows up at the wrong parameter value, and spurious period doublings and
# branch points appear (single loop at w = 0.5: the branch ran past the homoclinic end s = 0.134 to
# 0.137, or wandered back to 0.104). The spurious turn has a different cause: `find_limit_cycle`
# solves on a uniform mesh, continuation adapts the mesh from its third step on, and while the mesh
# moves that much BifurcationKit's secant predictor turns back (always after 5 steps, whatever the
# step size). Dynamica now defaults to a bordered tangent, which does not turn back but can run
# through a Hopf point onto the constant solutions. So the start cycle's mesh is adapted before
# continuing (`_cycle_adapted`; then both predictors follow the branch cleanly), each direction is
# followed from a fresh copy (continuation adapts the mesh of the collocation problem in place), with
# steps of at most 1/100 of the parameter range, as cycle_end_curves does (cut by 4 if the
# continuation fails or a large cycle jumps onto an equilibrium), a Hopf end is recognised whether
# the branch turns back there or runs onto constant solutions, and an end where the period blows up
# is the point of largest period among the last 20 steps, as cycle_end_curves picks it.

# `lc` on a mesh adapted to it: BifurcationKit's mesh adaptation (`compute_error!`) and Newton, three
# times. Gives `lc` itself if that fails.
function _cycle_adapted(lc)
    BK = Dynamica.BifurcationKit
    coll, x = deepcopy(lc.coll), copy(lc.x)
    try
        for _ in 1:3
            BK.compute_error!(coll, x).success || return lc
            res = BK.newton(coll, x, BK.NewtonPar(tol = 1e-10, max_iterations = 50))
            res.converged || return lc
            x = res.u
        end
    catch err
        _cycle_isbug(err) && rethrow()
        return lc
    end
    return LimitCycle(lc.model, coll, x, lc.period, lc.orbit, lc.multipliers, lc.stability)
end

# Follow `lc` (on an adapted mesh) in `pname` in both directions and split the branch into the
# stretch around the start point between its ends (`keep`): Hopf points (`hopf`), period blow-ups
# (`blowup`), or where the continuation stopped. The two one-sided branches are joined, decreasing
# side reversed; `specials` are (type, index, parameter, period). `collapsed` flags a branch on which
# a large cycle jumped onto an equilibrium.
function _cycle_trace(m, lc, pname, max_period, max_steps, max_step)
    side(sgn) = _cycle_quiet(() -> follow_limit_cycle_branch(deepcopy(lc), pname; max_period, max_step,
                                 ds = sgn * max_step / 10, max_steps, detect_bifurcation = 3, bothside = false))
    bm, bp = side(-1), side(1)
    s = length(bm.branch)                     # the start point, first point of both sides
    glue(f) = vcat(reverse(f(bm)), f(bp)[2:end])
    col(name) = glue(br -> collect(getproperty(br.branch, name)))
    P, per = col(:param), col(:period)
    vars = statenames(m)
    mins = [col(Symbol(v, :_min)) for v in vars]
    maxs = [col(Symbol(v, :_max)) for v in vars]
    stable = (bm.stable === nothing || bp.stable === nothing) ? nothing : glue(br -> collect(br.stable))
    specials = vcat([(sp.type, s + 1 - sp.idx, sp.param, sp.printsol.period) for sp in bm.specialpoint],
                    [(sp.type, s - 1 + sp.idx, sp.param, sp.printsol.period) for sp in bp.specialpoint])
    scale = last.(m.bounds) .- first.(m.bounds)
    amp = [maximum((maxs[i][j] - mins[i][j]) / scale[i] for i in eachindex(vars)) for j in eachindex(P)]
    N = length(P)
    # At a Hopf point (amplitude -> 0) BifurcationKit either retraces the same cycles with a phase
    # shift, so the parameter turns back, or carries on along the constant solutions (amplitude 0).
    # Keep the stretch around the start point between such ends.
    # the parameter has a local extremum at an interior point of P[j-k:j+k]
    turns(j, k = 2) = (w = P[max(1, j - k):min(N, j + k)]; argmax(w) ∉ (1, length(w)) || argmin(w) ∉ (1, length(w)))
    # a Hopf point: the amplitude has a small local minimum where the parameter turns back
    collapse(j) = 1 < j < N && amp[j] < 0.1 && amp[j] <= amp[j-1] && amp[j] <= amp[j+1] && turns(j)
    jumped = false
    # going outward from the start: (last cycle, whether the cycle shrinks to a point there)
    function outward(js)
        for j in js
            collapse(j) && return j, true
            if amp[j] < 1e-4                  # a constant solution: the previous point was the last cycle
                i = j - step(js)
                amp[i] < 0.1 && return i, true # small cycles before it: a Hopf point in between
                jumped = true                  # a large cycle jumped onto an equilibrium
                return i, false
            end
        end
        return last(js), false
    end
    a, ha = s > 1 ? outward(s-1:-1:1) : (1, false)
    z, hz = s < N ? outward(s+1:1:N) : (N, false)
    hopf = [j for (j, h) in ((a, ha), (z, hz)) if h]
    # a period blow-up at either end: the point of largest period among the last 20 (points after
    # it, from a spurious turn just before the continuation stopped, are dropped)
    h = clamp((z - a + 1) ÷ 2, 1, 20)   # the two windows do not overlap
    ja = a - 1 + argmax(per[a:a+h-1])
    jz = z - h + argmax(per[z-h+1:z])
    blowup = Int[]
    !ha && per[ja] >= 0.9max_period && (push!(blowup, ja); a = ja)
    !hz && per[jz] >= 0.9max_period && jz != ja && (push!(blowup, jz); z = jz)
    keep = [j for j in a:z if j == a || !(abs(P[j] - P[j-1]) < 1e-12 && abs(per[j] - per[j-1]) < 1e-10)]
    return (; P, per, amp, mins, maxs, stable, specials, keep, hopf, blowup, turns,
            collapsed = jumped || any(j -> amp[j] < 1e-4, keep))
end

# Location and kind of the period blow-ups at `ends` (indices into the branch of `tr`), from
# Dynamica's cycle-end sweep on the line through the current parameter values. `cycle_end_curves`
# works in a parameter plane, so the model gets a second parameter its right-hand side ignores; its
# two sweep lines are then the same line. Each blow-up is matched to the sweep's end with the
# nearest last computed point. The sweep seeds cycles at the Hopf points of the line; if the branch
# has a Hopf end its cycles are among those, otherwise (or if an end is not matched) the sweep is
# run with seeds from simulations too. Returns one named tuple (kind, p, err, p_last, T_last, eqs)
# per end; kind = :unmatched where the sweep found no end within 1 % of the range (and on failure),
# with the reason in `why`.
function _cycle_end_kinds(m, pname, tr, ends, max_period, Ntst, max_steps)
    lo, hi = m.pbounds[pname]
    raw(j, why) = (; kind = :unmatched, p = tr.P[j], err = NaN, p_last = tr.P[j], T_last = tr.per[j], eqs = Vector{Float64}[], why)
    taken = Set(vcat(statenames(m), paramnames(m)))
    line = first(Iterators.filter(k -> k ∉ taken, (Symbol("line", "_"^i) for i in 1:100)))
    m2 = DynamicalModel(m.f, [v => b for (v, b) in zip(m.vars, m.bounds)],
                        vcat([k => m.pbounds[k] for k in paramnames(m)], [line => (0.0, 1.0)]); pairs(m.p)..., line => 0.0)
    function match(j, pts)
        isempty(pts) && return raw(j, "the cycle-end sweep at these parameter values did not reach it")
        q = argmin(q -> abs(q.p_last - tr.P[j]), pts)
        abs(q.p_last - tr.P[j]) <= 0.01 * (hi - lo) + abs(q.p1 - q.p_last) ||
            return raw(j, "the cycle-end sweep at these parameter values did not reach it")
        return (; kind = q.kind, p = q.p1, err = q.error_estimate, q.p_last, T_last = q.period, eqs = q.equilibria, why = "")
    end
    res = nothing
    for sim_seeds in (isempty(tr.hopf) ? (true,) : (false, true))
        ce = try
            _cycle_quiet(() -> cycle_end_curves(m2, (pname, line); n = 2, follow = pname, max_period, Ntst, max_steps, sim_seeds,
                                                extend_snic = false))   # no fold curves in the plane of a dummy parameter
        catch err
            _cycle_isbug(err) && rethrow()
            res = [raw(j, "the cycle-end sweep failed: $(_cycle_errsummary(err))") for j in ends]
            continue
        end
        pts = [q for cv in ce.curves for q in cv if q.p2 == 0.0]
        res = [match(j, pts) for j in ends]
        all(e -> e.kind !== :unmatched, res) && break
    end
    return res
end

const _cycle_END_NAMES = Dict(:homoclinic => "homoclinic bifurcation: the cycle ends at a homoclinic loop to a saddle",
                              :heteroclinic => "heteroclinic bifurcation: the cycle ends at a heteroclinic cycle through several saddles",
                              :snic => "SNIC (saddle-node on invariant circle): the cycle ends where a saddle-node appears on it",
                              :unknown => "the cycle ends at a global bifurcation of unknown kind (no saddle or saddle-node on its last orbit)")

function _cycle_end_note(m, pname, e, max_period)
    pfmt(x) = string(round(x; sigdigits = 4))
    pt(u) = "(" * join(["$n = $(round(x; sigdigits = 4))" for (n, x) in zip(statenames(m), u)], ", ") * ")"
    e.kind === :unmatched &&
        return "the period grows past $(pfmt(max_period)) near $pname ≈ $(json_parameter(m, pname, e.p_last)): the cycle probably ends at a " *
               "homoclinic orbit or a SNIC there, but its kind and exact location are unknown ($(e.why))"
    at = isempty(e.eqs) ? "" : e.kind === :snic ? ", saddle-node at " * join(pt.(e.eqs), ", ") :
         ", saddle$(length(e.eqs) > 1 ? "s" : "") at " * join(pt.(e.eqs), ", ")
    name = get(_cycle_END_NAMES, e.kind, "the cycle ends at a global bifurcation ($(e.kind))")
    return "$name at $pname ≈ $(json_parameter(m, pname, e.p)) (error estimate " *
           "$(round(e.err; sigdigits = 2))$at; the period passes $(pfmt(e.T_last)) at $pname = $(json_parameter(m, pname, e.p_last)))"
end

# Follow the cycle in `pname` and summarise the branch: (points, notes, ends).
function _cycle_branch(m, lc, pname, max_period, max_steps, npts, Ntst)
    lo, hi = m.pbounds[pname]
    max_step = (hi - lo) / 100
    lc = _cycle_adapted(lc)
    tr = nothing
    for attempt in 1:3
        tr = try
            _cycle_trace(m, lc, pname, max_period, max_steps, max_step)
        catch err
            (_cycle_isbug(err) || attempt == 3) && rethrow()
            nothing
        end
        tr !== nothing && !tr.collapsed && break
        max_step /= 4
    end
    (; P, per, mins, maxs, stable, specials, keep, hopf, blowup, turns) = tr
    notes = String[]
    pfmt(x) = string(round(x; sigdigits = 4))
    tr.collapsed && push!(notes, "the continuation jumped from a cycle onto an equilibrium (also with smaller steps); " *
                                 "the branch is reported up to there, and points with zero amplitude are not cycles")
    for j in hopf
        push!(notes, "Hopf bifurcation: the cycle shrinks to an equilibrium at $pname ≈ $(pfmt(P[j]))")
    end
    ends = _cycle_end_kinds(m, pname, tr, blowup, max_period, Ntst, max_steps)
    append!(notes, [_cycle_end_note(m, pname, e, max_period) for e in ends])
    # special points where the parameter has converged onto a blow-up end are numerical: the parameter
    # jitters at rounding level there (and a homoclinic end to a saddle-focus has infinitely many)
    tail(i) = any(j -> abs(P[i] - P[j]) < 1e-6 * (hi - lo) && per[i] >= 0.2per[j], blowup)
    dropped = 0
    for (type, idx, p, T) in sort(specials; by = x -> x[2])
        type === :endpoint && continue
        first(keep) <= idx <= last(keep) || continue
        tail(idx) && (dropped += 1; continue)
        # a multiplier crossing +1 where the parameter turns back is a fold of cycles
        type = type === :bp && turns(idx, 3) ? :fold : type
        push!(notes, "$(get(_cycle_SP_NAMES, type, string(type))) at $pname ≈ $(pfmt(p)) (period $(pfmt(T)))")
    end
    dropped > 0 && push!(notes, "$dropped fold/period-doubling/branch point(s) detected where $pname is within 1e-6 of the " *
                                "range from a blow-up end were left out: the parameter only jitters at rounding level there")
    points = map(keep[_cycle_samples(length(keep), npts)]) do j
        Dict{String, Any}("parameter_value" => json_parameter(m, pname, P[j]), "period" => json_round(per[j]),
                          "stable" => stable === nothing ? nothing : Bool(stable[j]),
                          "amplitude" => _cycle_amplitude(m, getindex.(mins, j), getindex.(maxs, j)))
    end
    endsj = map(ends) do e
        Dict{String, Any}("kind" => e.kind === :unmatched ? "undetermined" : string(e.kind),
                          "parameter_value" => json_parameter(m, pname, e.p),
                          "error_estimate" => isnan(e.err) ? nothing : json_round(e.err; sigdigits = 2),
                          "last_parameter_value" => json_parameter(m, pname, e.p_last),
                          "last_period" => json_round(e.T_last),
                          "equilibria" => [json_state(m, u) for u in e.eqs])
    end
    return points, unique(notes), endsj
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

    out = Dict{String, Any}("parameters" => json_parameters(m))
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
    orbit = Dict{String, Any}(string(n) => json_round.(lc.orbit[i, idx]; scale = hi - lo)
                              for (i, (n, (lo, hi))) in enumerate(zip(statenames(m), m.bounds)))
    orbit["t"] = json_round.(po.t[idx]; scale = lc.period)
    merge!(out, Dict{String, Any}(
        "found" => true,
        "period" => json_round(lc.period),
        "stable" => lc.stability === :stable,
        "stability" => string(lc.stability),
        "floquet_multipliers" => _cycle_mult.(sort(_cycle_multipliers(lc); by = abs, rev = true)),
        "amplitude" => _cycle_amplitude(m, minimum(lc.orbit; dims = 2), maximum(lc.orbit; dims = 2)),
        "orbit" => orbit))

    if pname !== nothing
        maxp = Float64(get(args, "max_period", 10 * lc.period))
        try
            pts, notes, ends = _cycle_branch(m, lc, pname, maxp, Int(get(args, "max_steps", 1000)), npts, Ntst)
            out["branch_parameter"] = string(pname)
            out["branch"] = pts
            out["branch_special_points"] = notes
            out["cycle_ends"] = ends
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
        attractor (stable = false). Collocation takes seconds. Following a branch takes seconds to tens of \
        seconds; where the period blows up, Dynamica's cycle-end sweep (as in cycle_end_curves) is run on \
        the same parameter values to locate and classify the end, which adds a few seconds (measured: \
        2.5-5 s per call on a 2-state model after compilation; the first call compiles for about a minute).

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
        range; the cycle's collocation mesh adapts as the branch is followed, so long-period cycles near a \
        global bifurcation stay accurate); "branch_special_points": strings naming folds of cycles, period \
        doublings, Neimark-Sacker points, Hopf points where the cycle shrinks to an equilibrium, and where \
        the cycle ends at a period blow-up, by kind; and "cycle_ends": one entry per end of the branch \
        where the period passes 0.9 max_period: {"kind" ("homoclinic": a loop to one saddle; \
        "heteroclinic": a cycle through several saddles; "snic": a saddle-node appears on the cycle; \
        "unknown": none of these on the last orbit; "undetermined": the sweep did not reach this end, \
        "parameter_value" is then the last point), "parameter_value" (where the cycle ends: homoclinic and \
        heteroclinic ends extrapolated from the growth of the period, SNIC ends solved onto the fold), \
        "error_estimate" (how far that moved from a cruder estimate; on models with a closed-form answer \
        the actual error was below it, apart from the collocation error of about 1e-10: about 1e-10 for \
        homoclinic and 1e-16 for SNIC ends with the default max_period; raise max_period where it is \
        large, e.g. 5e-5 next to a saddle-node loop point), "last_parameter_value" and "last_period" (the \
        last cycle computed), "equilibria" ([{state: value}]: the saddles on the last orbit, or the \
        saddle-node)}; empty if the period stays below max_period. "branch_error" replaces these if \
        continuation failed. Numbers are rounded to 10 significant digits.""",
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
            "description" => "Stop following the branch once the period exceeds this (default 10 × the cycle's period). " *
                             "A larger value locates homoclinic ends more accurately (the error shrinks exponentially with it)."),
        "max_steps" => Dict{String, Any}("type" => "integer", "default" => 1000,
            "description" => "Maximum continuation steps in each direction when following the branch.")),
    required = ["model"],
    handler = _cycle_handler))
