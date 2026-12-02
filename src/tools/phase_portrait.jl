# ════════════════════════════════════════════════════════════════════════════
#  Tool: phase_portrait — find the attractors (Attractors.jl, recurrences on a
#  grid over the state box) and draw them with the equilibria, and optionally
#  nullclines and saddle manifolds, in phase space
# ════════════════════════════════════════════════════════════════════════════

const _pp_ATTRACTOR_COLORS = [:darkorange, :darkorchid, :goldenrod2, :deeppink2, :darkcyan, :saddlebrown,
                              :olivedrab, :slateblue2, :hotpink3, :tan3]
_pp_color(i) = _pp_ATTRACTOR_COLORS[mod1(i, length(_pp_ATTRACTOR_COLORS))]

const _pp_TYPE_LABEL = Dict("fixed_point" => "fixed point", "periodic" => "limit cycle",
                            "complex" => "complex (quasiperiodic or chaotic)")

_pp_round(x) = round(x; sigdigits = 4)
_pp_point(names, u) = Dict{String, Any}(string(n) => json_number(x) for (n, x) in zip(names, u))

function _pp_positive(args, key, default, T)
    x = get(args, key, default)
    x isa Real || throw(ArgumentError("$key must be a number"))
    x > 0 || throw(ArgumentError("$key must be positive"))
    return T(x)
end

function _pp_bool(args, key)
    x = get(args, key, false)
    x isa Bool || throw(ArgumentError("$key must be true or false"))
    return x
end

# Attractors.jl's recurrence algorithm complains when a new attractor runs into the cells of
# a known one, which with a too-small recurrence threshold happens for chaotic attractors.
_pp_isrecurrence_error(err) = err isa ErrorException && occursin("previously-found attractor", err.msg)

# Map random initial conditions in the box to attractors. Returns (fractions, attractors, Δt).
function _pp_find_attractors(m, res, nsamples, ttr, seed)
    lo, hi = first.(m.bounds), last.(m.bounds)
    d = length(lo)
    grid = Tuple(range(l, h; length = res) for (l, h) in zip(lo, hi))
    rng = Attractors.Random.Xoshiro(seed)
    ics = [Dynamica.SVector{d, Float64}(lo .+ rand(rng, d) .* (hi .- lo)) for _ in 1:nsamples]
    ds = Attractors.CoupledODEs(m)
    for (k, rec) in enumerate((1000, 10_000))
        bmap = Attractors.BasinMapRecurrences(ds, grid; sparse = true, Ttr = ttr, consecutive_recurrences = rec,
                                              attractor_locate_steps = rec)
        try
            fs = Attractors.basins_fractions(bmap, Attractors.PrescribedICs(ics); show_progress = false)
            return fs, Attractors.extract_attractors(bmap), bmap.bsn_nfo.Δt
        catch err
            (_pp_isrecurrence_error(err) && k == 1) || rethrow()
        end
    end
end

# Largest Lyapunov exponent from u (ChaosTools), or nothing if it cannot be computed.
function _pp_lyapunov(m, u, T)
    try
        λ = ChaosTools.lyapunov(Dynamica.CoupledODEs(m, u), T)
        return isfinite(λ) ? λ : nothing
    catch err
        _cycle_isbug(err) && rethrow()   # programming errors propagate (helper from limit_cycle.jl)
        return nothing
    end
end

# Integrate from a point of an attractor past a transient, then sample a window of the same
# length. Classify the sampled orbit: fixed point (no motion), periodic (it repeats itself with
# some lag over the second half of the window, and its largest Lyapunov exponent is ≈ 0) or
# complex (anything else). The recurrence test alone can mistake a chaotic orbit that nearly
# returns for a cycle (e.g. Lorenz), so a positive exponent overrides it.
function _pp_classify(m, u0, tint)
    scale = last.(m.bounds) .- first.(m.bounds)
    X, t = trajectory(m, tint, u0; npoints = 2)
    left = t[end] < tint
    u1 = collect(X[end])
    npts = 20_000
    X, t = left ? (X, t) : trajectory(m, tint, u1; npoints = npts)
    left |= t[end] < tint
    U = reduce(hcat, collect.(X))
    n = size(U, 2)
    rng = vec(maximum(U; dims = 2) .- minimum(U; dims = 2))
    out = (; U, t, left, type = "complex", period = nothing, lyapunov = nothing)
    maximum(rng ./ scale) < 1e-4 && return merge(out, (; type = "fixed_point"))
    λ = left ? nothing : _pp_lyapunov(m, U[:, end], tint)
    out = merge(out, (; lyapunov = λ))
    n < 100 && return out
    ext = sqrt(sum(abs2, rng ./ scale))
    dist(i, j) = sqrt(sum(abs2, (U[:, i] .- U[:, j]) ./ scale))
    stepmax = maximum(dist(i, i + 1) for i in 1:n-1)
    tol = 0.01ext + stepmax
    h = n ÷ 2
    # candidate lags: local minima of the distance to the last point that come close to it
    dlast = [dist(i, n) for i in 1:n]
    for i in n-1:-1:h+1
        (dlast[i] <= tol && dlast[i] <= dlast[i-1] && dlast[i] <= dlast[i+1]) || continue
        k = n - i
        k < 3 && continue
        if all(j -> dist(j, j - k) <= tol, h+k:n)
            T = t[n] - t[i]
            # exponential divergence over one period means it is not a cycle
            (λ !== nothing && λ * T > 0.05) && return out
            return merge(out, (; type = "periodic", period = T))
        end
    end
    return out
end

# The recurrence algorithm can label one attractor twice (e.g. a limit cycle when the integrator
# step is commensurate with the period). Merge an attractor into an earlier one whose sampled
# orbit passes through its representative point.
function _pp_merge(found, scale)
    out = similar(found, 0)
    for a in found
        j = findfirst(b -> b.type == a.type &&
                           minimum(sqrt(sum(abs2, (b.U[:, i] .- a.rep) ./ scale)) for i in axes(b.U, 2)) < 0.01, out)
        if j === nothing
            push!(out, a)
        else
            b = out[j]
            out[j] = merge(b, (; fraction = b.fraction + a.fraction))
        end
    end
    return out
end

function _pp_handler(args)
    m = parse_model(args["model"])
    vars = plot_states(m, args)
    names = statenames(m)
    N = dimension(m)
    idx = [findfirst(==(v), names) for v in vars]
    res = Int(_pp_positive(args, "grid_points", N == 2 ? 101 : N == 3 ? 41 : max(11, round(Int, 41 - 5(N - 3))), Float64))
    5 <= res <= 1001 || throw(ArgumentError("grid_points must be between 5 and 1001"))
    nsamples = Int(_pp_positive(args, "n_samples", 500, Float64))
    nsamples <= 100_000 || throw(ArgumentError("n_samples must be at most 100000"))
    tint = _pp_positive(args, "integration_time", 200, Float64)
    ttr = Float64(get(args, "transient_time", 0))
    ttr >= 0 || throw(ArgumentError("transient_time must be non-negative"))
    mdur = _pp_positive(args, "manifold_duration", 75, Float64)
    want_null, want_s, want_u = _pp_bool(args, "nullclines"), _pp_bool(args, "stable_manifolds"), _pp_bool(args, "unstable_manifolds")
    seed = Int(get(args, "seed", 1234))
    notes = String[]

    # ── attractors ──
    fs, atts, Δt = _pp_find_attractors(m, res, nsamples, ttr, seed)
    eqs = equilibria(m)
    scale = last.(m.bounds) .- first.(m.bounds)
    found = map(sort(collect(keys(atts)))) do k
        A = atts[k]
        c = _pp_classify(m, collect(A[1]), tint)
        c.left && push!(notes, "attractor $k: its trajectory left the state box during classification; the classification may be wrong")
        U = c.U
        rep = U[:, end]
        matched = nothing
        if c.type == "fixed_point" && !isempty(eqs)
            d = [sqrt(sum(abs2, (e.u .- rep) ./ scale)) for e in eqs]
            j = argmin(d)
            if d[j] < 0.01
                matched = eqs[j]
                rep = matched.u
            end
        end
        mins = c.type == "fixed_point" ? rep : vec(minimum(U; dims = 2))
        maxs = c.type == "fixed_point" ? rep : vec(maximum(U; dims = 2))
        (; label = k, c.type, c.period, c.lyapunov, U, c.t, rep, mins, maxs, matched, fraction = get(fs, k, 0.0))
    end
    found = _pp_merge(found, scale)
    sort!(found; by = a -> -a.fraction)

    # ── figure ──
    fig = Figure(; size = length(vars) == 3 ? (980, 640) : (760, 560))
    ax = plot_axis(fig[1, 1], m, vars)
    elems, labels = Any[], String[]
    LE, ME = CairoMakie.LineElement, CairoMakie.MarkerElement
    if want_null
        if !(N in (2, 3))
            push!(notes, "nullclines skipped: they can only be drawn for 2- or 3-state models (this one has $N)")
        elseif vars != names
            push!(notes, "nullclines skipped: they are drawn only when 'states' lists all $N states in model order ($(join(string.(names), ", ")))")
        else
            cols = N == 2 ? [:gray60, :gray25] : [CairoMakie.RGBf(1, 0.6, 1), CairoMakie.RGBf(0.6, 1, 0.6), CairoMakie.RGBf(0.6, 1, 1)]
            nullclines!(ax, m; colors = cols, opacity = N == 3 ? 0.25 : 1.0)
            for i in 1:N
                push!(elems, N == 2 ? LE(color = cols[i], linewidth = 1.5) : CairoMakie.PolyElement(color = (cols[i], 0.6)))
                push!(labels, "nullcline of $(names[i])")
            end
        end
    end
    which = Symbol[]
    want_s && push!(which, :stable)
    want_u && push!(which, :unstable)
    manifolds = Dict{String, Any}[]
    if !isempty(which)
        saddles = filter(e -> e.stability == :saddle, eqs)
        if isempty(saddles)
            push!(notes, "no saddle equilibria in the box, so there are no saddle manifolds to draw")
        else
            saddle_manifolds!(ax, m, saddles; vars, duration = mdur, which = Tuple(which))
            for e in saddles
                nneg = count(<(0), real.(e.eigenvalues))
                drawn = String[]
                :stable in which && nneg == 1 && push!(drawn, "stable")
                :unstable in which && N - nneg == 1 && push!(drawn, "unstable")
                push!(manifolds, Dict{String, Any}("saddle" => _pp_point(names, e.u), "drawn" => drawn,
                                                   "stable_dimension" => nneg, "unstable_dimension" => N - nneg))
            end
            any(d -> length(d["drawn"]) < length(which), manifolds) &&
                push!(notes, "only one-dimensional saddle manifolds are drawn; higher-dimensional ones are skipped (see 'saddle_manifolds')")
            :stable in which && (push!(elems, LE(color = Dynamica.STABILITY_COLORS[:stable], linewidth = 1.6)); push!(labels, "stable manifold"))
            :unstable in which && (push!(elems, LE(color = Dynamica.STABILITY_COLORS[:unstable], linewidth = 1.6)); push!(labels, "unstable manifold"))
        end
    end
    pt(u) = length(idx) == 2 ? CairoMakie.Point2f(u[idx[1]], u[idx[2]]) : CairoMakie.Point3f(u[idx[1]], u[idx[2]], u[idx[3]])
    for (i, a) in enumerate(found)
        col = _pp_color(i)
        pct = "$(round(100a.fraction; digits = 1)) %"
        if a.type == "fixed_point"
            CairoMakie.scatter!(ax, [pt(a.rep)]; color = (col, 0.0), markersize = 26, strokewidth = 3, strokecolor = col)
            push!(elems, ME(marker = :circle, color = (col, 0.0), markersize = 16, strokewidth = 2.5, strokecolor = col))
        elseif a.type == "periodic"
            # one period and a bit: the samples covering the last 1.02 periods of the window
            j0 = something(findfirst(>=(a.t[end] - 1.02a.period), a.t), 1)
            P = [pt(a.U[:, j]) for j in j0:size(a.U, 2)]
            CairoMakie.lines!(ax, P; color = col, linewidth = 2.8)
            Dynamica._arrowheads!(ax, P, 2; color = col, size = 13)
            push!(elems, LE(color = col, linewidth = 2.8))
        else
            P = [pt(a.U[:, j]) for j in axes(a.U, 2)]
            CairoMakie.lines!(ax, P; color = (col, 0.8), linewidth = 0.7)
            push!(elems, LE(color = col, linewidth = 2))
        end
        push!(labels, "A$i: $(_pp_TYPE_LABEL[a.type]), basin $pct")
    end
    if !isempty(eqs)
        CairoMakie.scatter!(ax, [pt(e.u) for e in eqs]; color = [Dynamica._stabcolor(e.stability) for e in eqs],
                            markersize = 12, strokewidth = 0.6, strokecolor = :white)
        for s in (:stable, :saddle, :unstable, :nonhyperbolic)
            any(e -> e.stability == s, eqs) || continue
            push!(elems, ME(marker = :circle, color = Dynamica._stabcolor(s), markersize = 11))
            push!(labels, "$s equilibrium")
        end
    end
    isempty(elems) || CairoMakie.Legend(fig[1, 2], elems, labels; framevisible = false, labelsize = 12)

    # ── summary ──
    diverging = get(fs, -1, 0.0)
    diverging > 0 && push!(notes, "$(round(100diverging; digits = 1)) % of the initial conditions did not reach an attractor " *
                                  "inside the box (they left it, diverged, or did not settle); enlarge the box if an attractor lies outside it")
    isempty(found) && push!(notes, "no attractor was found inside the state box")
    eqd(e) = Dict{String, Any}("state" => _pp_point(names, e.u), "stability" => string(e.stability), "type" => string(e.kind))
    attractors = map(enumerate(found)) do (i, a)
        d = Dict{String, Any}("id" => i, "type" => a.type, "basin_fraction" => json_number(a.fraction),
                              "point" => _pp_point(names, a.rep), "color" => string(_pp_color(i)),
                              "extent" => Dict{String, Any}(string(n) => Dict("min" => json_number(a.mins[j]), "max" => json_number(a.maxs[j]))
                                                            for (j, n) in enumerate(names)))
        a.period === nothing || (d["period"] = json_number(a.period))
        a.lyapunov === nothing || (d["lyapunov_exponent"] = json_number(a.lyapunov))
        a.type == "fixed_point" && (d["matched_equilibrium"] = a.matched === nothing ? nothing : eqd(a.matched))
        d
    end
    summary = Dict{String, Any}(
        "attractors" => attractors,
        "attractor_count" => length(found),
        "diverging_fraction" => json_number(diverging),
        "equilibria" => [eqd(e) for e in eqs],
        "plotted_states" => string.(vars),
        "parameters" => Dict{String, Any}(string(k) => json_number(v) for (k, v) in pairs(m.p)),
        "settings" => Dict{String, Any}("grid_points" => res, "n_samples" => nsamples, "integration_time" => tint,
                                        "transient_time" => ttr, "seed" => seed, "recurrence_time_step" => json_number(Δt)),
        "notes" => notes)
    isempty(which) || (summary["saddle_manifolds"] = manifolds)
    return plot_result(fig, summary; save_path = get(args, "save_path", nothing))
end

push!(TOOLS, dynamica_tool(
    name = "phase_portrait",
    description = """
        Find all attractors of an ODE model inside its state box and draw them in phase space, \
        together with every equilibrium coloured by stability (blue stable, green saddle, red \
        unstable, black non-hyperbolic), and optionally the nullclines and the stable/unstable \
        manifolds of saddles. Attractors are found with Attractors.jl's recurrence algorithm: \
        n_samples random initial conditions in the box are integrated on a grid of grid_points \
        cells per state until they keep revisiting the same cells, which identifies an attractor \
        and its basin fraction. Each attractor is then integrated for integration_time (transient) \
        plus integration_time (sampled) and classified: "fixed_point" (no motion; matched to an \
        equilibrium), "periodic" (the orbit repeats itself; a limit cycle, with its period), or \
        "complex" (bounded but not periodic within the window: quasiperiodic or chaotic; the tool \
        does not tell these apart, a Lyapunov exponent would). The plot is a projection onto 2 or 3 \
        states. Attractors outside the box are not found; unstable sets (repellers, saddles, \
        unstable cycles) are never attractors, although equilibria of all kinds are drawn. Takes \
        seconds for 2-3 states.

        Output: a PNG and a JSON summary: "attractors": [{"id" (as in the legend A1, A2, ...), \
        "type", "basin_fraction" (share of the sampled initial conditions), "point" {state: value} \
        (a point on it), "extent" {state: {"min", "max"}}, "period" (periodic only), "lyapunov_exponent" (largest Lyapunov exponent, \
        not for fixed points: > 0 chaotic, ≈ 0 limit cycle or quasiperiodic), \
        "matched_equilibrium" (fixed points: {"state", "stability", "type"} or null), "color"}] \
        sorted by basin fraction; "attractor_count"; "diverging_fraction" (initial conditions that \
        left the box, diverged or did not settle); "equilibria": [{"state", "stability", "type"}]; \
        "saddle_manifolds" (when requested): per saddle, which 1D manifolds were drawn and the \
        stable/unstable dimensions; "notes" (e.g. why nullclines were skipped); "plotted_states"; \
        "parameters"; "settings".""",
    properties = Dict{String, Any}(
        "model" => MODEL_SCHEMA,
        "states" => PLOT_STATES_SCHEMA,
        "dims" => PLOT_DIMS_SCHEMA,
        "nullclines" => Dict{String, Any}("type" => "boolean", "default" => false,
            "description" => "Draw the nullclines (curves in 2D, translucent surfaces in 3D where dx_i/dt = 0). Only for 2- or " *
                             "3-state models when all states are plotted in model order; otherwise a note says they were skipped."),
        "stable_manifolds" => Dict{String, Any}("type" => "boolean", "default" => false,
            "description" => "Draw the one-dimensional stable manifolds of saddle equilibria (blue): separatrices between basins."),
        "unstable_manifolds" => Dict{String, Any}("type" => "boolean", "default" => false,
            "description" => "Draw the one-dimensional unstable manifolds of saddle equilibria (red)."),
        "manifold_duration" => Dict{String, Any}("type" => "number", "default" => 75,
            "description" => "Integration time used to trace each saddle manifold."),
        "n_samples" => Dict{String, Any}("type" => "integer", "minimum" => 1, "maximum" => 100_000, "default" => 500,
            "description" => "Number of random initial conditions in the state box; more gives more accurate basin fractions " *
                             "and finds attractors with small basins."),
        "grid_points" => Dict{String, Any}("type" => "integer", "minimum" => 5, "maximum" => 1001,
            "description" => "Grid cells per state for the recurrence search (default 101 for 2 states, 41 for 3, fewer above). " *
                             "Finer grids separate nearby attractors; coarser ones are faster and more robust for chaotic attractors."),
        "integration_time" => Dict{String, Any}("type" => "number", "default" => 200,
            "description" => "Transient and sampling time used to classify and draw each attractor (should cover ≥ ~10 periods)."),
        "transient_time" => Dict{String, Any}("type" => "number", "default" => 0,
            "description" => "Time to integrate each initial condition before the recurrence search starts."),
        "seed" => Dict{String, Any}("type" => "integer", "default" => 1234,
            "description" => "Random seed for the initial conditions."),
        "save_path" => SAVE_PATH_SCHEMA),
    read_only = false,
    required = ["model"],
    handler = _pp_handler))
