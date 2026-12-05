# ════════════════════════════════════════════════════════════════════════════
#  Regions of a two-parameter plane, labelled by the attractors present
#
#      cr  = chart_regions(m, (p1, p2); n = 25)
#      key = chart_regions!(ax, cr)        # Makie overlay; draw the fold/Hopf curves afterwards
#      region_table(cr)                    # JSON-ready list of regions
#
#  Per grid point (all points in parallel with Threads.@threads):
#    1. equilibria(m)     → exact counts of stable / saddle / unstable / nonhyperbolic equilibria
#    2. Attractors.jl     → BasinMapRecurrences + basins_fractions from random initial conditions
#                           in the state box plus seeds just off every unstable equilibrium along
#                           its unstable directions; attractors on a stable equilibrium are dropped
#                           (already counted)
#    3. each remaining attractor is classified by integration: limit cycle, other attractor, or a
#       slow spiral into a weak focus (settled with find_limit_cycle)
#    4. duplicate cycles are merged (one orbit passes within 2 % of the box through the other)
#  A repair pass re-runs every point that has fewer cycles/other attractors than a neighbour,
#  seeded from that neighbour's attractors (catches tiny basins next to curves), and the grid is
#  split into 8-connected components of equal label.
# ════════════════════════════════════════════════════════════════════════════

const _rg_LA = Dynamica.LinearAlgebra   # stdlibs reached through Dynamica so they need not be dependencies
const _rg_Logging = Dynamica.Logging

# ── helpers shared with phase_portrait ───────────────────────────────────────

# Attractors.jl's recurrence algorithm throws this when a new attractor runs into the cells of a
# known one (two attractors in one cell, a chaotic attractor with too few recurrences, or a slow
# transient taken for an attractor); retrying with more recurrences usually fixes it.
_isrecurrence_error(err) = err isa ErrorException && occursin("previously-found attractor", err.msg)

_rg_scale(m) = last.(m.bounds) .- first.(m.bounds)

# Attractors.automatic_Δt_recurrences' formula (10 × cell diagonal / mean speed over the box) with
# a local RNG — the StateSpaceSets sampler it uses is not safe inside Threads.@threads — capped at
# 1/20 of the fastest oscillation period suggested by the equilibria's eigenvalues (an uncapped Δt
# can make the recurrence search run to maximum_iterations).
function _rg_recurrence_dt(m, res, eqs; N = 2000, factor = 10)
    r = Dynamica._rule(m)
    d = dimension(m)
    lo, sc = first.(m.bounds), _rg_scale(m)
    rng = Attractors.Random.Xoshiro(0)
    total, k = 0.0, 0
    for _ in 1:N
        v = _rg_LA.norm(r(Dynamica.SVector{d}(lo .+ rand(rng, d) .* sc), m.p))
        isfinite(v) && (total += v; k += 1)   # skip points where the right-hand side is undefined
    end
    ω = maximum((abs(imag(λ)) for e in eqs for λ in e.eigenvalues); init = 0.0)
    cap = ω > 0 ? 2π / (20ω) : Inf
    Δt = k > 0 && total > 0 ? min(factor * _rg_LA.norm(sc ./ (res - 1)) / (total / k), cap) : cap
    isfinite(Δt) || throw(ArgumentError("the vector field is zero or undefined throughout the state box"))
    return Δt
end

"""
    _recurrence_attractors(m, ics, eqs; res, rec, Ttr = 0) -> (fractions, attractors, Δt)

Map the initial conditions `ics` of `m` to attractors with Attractors.jl's recurrence algorithm
(`BasinMapRecurrences` + `basins_fractions`) on a `res`-per-state grid over the state box, after a
transient `Ttr`. Attractors' automatic time step is replaced by an explicit `Δt` (see
`_rg_recurrence_dt`; the automatic one can throw a BoundsError under threads and can be so large
that the search runs for minutes), trajectories farther than 10 × the box from the origin count as
diverged (Attractors' default horizon of 1e6 lets blow-ups crawl), and each start gets at most
100 000 steps. An attractor counts once it has revisited its cells `rec` times; a search that runs
into a known attractor is retried once with 10 × `rec`. If both tries fail, `fractions` and
`attractors` are `nothing`. `eqs` are `m`'s equilibria (their eigenvalues cap `Δt`). Used by
[`attractor_census`](@ref) and the phase_portrait tool.
"""
function _recurrence_attractors(m, ics, eqs; res, rec, Ttr = 0.0)
    grid = Tuple(range(lo, hi; length = res) for (lo, hi) in m.bounds)
    Δt = _rg_recurrence_dt(m, res, eqs)
    horizon = 10 * maximum(maximum(abs, b) for b in m.bounds)
    for k in (rec, 10rec)
        bmap = Attractors.BasinMapRecurrences(Attractors.CoupledODEs(m), grid; sparse = true, Δt, Ttr,
                   consecutive_recurrences = k, attractor_locate_steps = k, horizon_limit = horizon,
                   maximum_iterations = 100_000)
        try
            fs = Attractors.basins_fractions(bmap, Attractors.PrescribedICs(ics); show_progress = false)
            return fs, Attractors.extract_attractors(bmap), Δt
        catch err
            _isrecurrence_error(err) || rethrow()
        end
    end
    return nothing, nothing, Δt
end

# distance between two states, and the extent of a sampled orbit (columns of U), in units of the box size
_scaled_dist(a, b, scale) = sqrt(sum(abs2, (a .- b) ./ scale))
_scaled_extent(U, scale) = sqrt(sum(abs2, (vec(maximum(U; dims = 2)) .- vec(minimum(U; dims = 2))) ./ scale))

# The lag (as a time) at which the second half of the sampled orbit U (columns at times t) repeats
# itself, or `nothing`. Candidate lags are local minima of the distance to the last point that come
# within 1 % of the orbit's extent plus one sampling step; the lag must hold over the second half.
function _orbit_period(U, t, scale)
    n = size(U, 2)
    n < 3 && return nothing
    dist(i, j) = _scaled_dist(view(U, :, i), view(U, :, j), scale)
    tol = 0.01 * _scaled_extent(U, scale) + maximum(dist(i, i + 1) for i in 1:n-1)
    h = n ÷ 2
    dlast = [dist(i, n) for i in 1:n]
    for i in n-1:-1:h+1
        (dlast[i] <= tol && dlast[i] <= dlast[i-1] && dlast[i] <= dlast[i+1]) || continue
        k = n - i
        k < 3 && continue
        all(j -> dist(j, j - k) <= tol, h+k:n) && return t[n] - t[i]
    end
    return nothing
end

# ── result types ─────────────────────────────────────────────────────────────

const _rg_Cycle = NamedTuple{(:period, :point, :orbit), Tuple{Float64, Vector{Float64}, Matrix{Float64}}}

"""
    AttractorCensus

What [`attractor_census`](@ref) finds at one parameter point: the numbers of `stable`,
`saddle`, `unstable` and `nonhyperbolic` equilibria (exact, from `equilibria`), the limit
`cycles` (each `(period, point, orbit)`, `orbit` a state × sample matrix covering the last third
of the sampling window), a point on each `other` bounded attractor (quasiperiodic, chaotic, or a
period much longer than the window), and the fraction of sampled initial conditions that
`escaped` (left the box or diverged; `NaN` if the recurrence search failed twice).
"""
struct AttractorCensus
    stable::Int
    saddle::Int
    unstable::Int
    nonhyperbolic::Int
    cycles::Vector{_rg_Cycle}
    other::Vector{Vector{Float64}}
    escaped::Float64
end
_rg_ncycles(c::AttractorCensus) = length(c.cycles)
_rg_nother(c::AttractorCensus) = length(c.other)

"""
    RegionKey

The label of a grid point: `(stable, saddle, unstable, cycles, other)` with `by = :full`, or
`(stable, 0, 0, cycles, other)` with `by = :attractors`. A point with a nonhyperbolic
equilibrium (it lies on a local bifurcation curve) gets no region.
"""
const RegionKey = NamedTuple{(:stable, :saddle, :unstable, :cycles, :other), NTuple{5, Int}}

"""
    ChartRegion

One connected region of equal [`RegionKey`](@ref): its `id`, `key`, `label` (e.g.
`"1 stable eq + 1 cycle"`), `detail` (e.g. `"1 saddle, 1 unstable eq"`), number of grid `cells`,
`area_fraction` (of all grid points), representative `point` `(p1, p2)` (the cell deepest inside
the region), `depth` (grid steps from that cell to the nearest cell outside the region, the grid
edge counting as outside), `small` (fewer than `min_cells` cells) and `escaped` (mean escaped
fraction over its cells; `NaN` if the recurrence search failed at one of them).
"""
struct ChartRegion
    id::Int
    key::RegionKey
    label::String
    detail::String
    cells::Int
    area_fraction::Float64
    point::NTuple{2, Float64}
    depth::Float64
    small::Bool
    escaped::Float64
end

"""
    ChartRegions

Result of [`chart_regions`](@ref): `params` `(p1, p2)`, grid `values` of each, `region` (region
id per grid point, `region[i, j]` at `(values[1][i], values[2][j])`; 0 = on a local bifurcation
curve), the per-point `census`, the `regions`, the `settings` used and the wall `time` in seconds.
"""
struct ChartRegions
    params::NTuple{2, Symbol}
    values::NTuple{2, Vector{Float64}}
    region::Matrix{Int}
    census::Matrix{AttractorCensus}
    regions::Vector{ChartRegion}
    settings::NamedTuple
    time::Float64
end
Base.show(io::IO, cr::ChartRegions) = print(io, "ChartRegions(", length(cr.regions), " regions on a ",
    join(size(cr.region), "×"), " grid in ", cr.params, ", ", round(cr.time; digits = 1), " s)")

# ── per-point census ─────────────────────────────────────────────────────────

_rg_defres(d) = d == 1 ? 201 : d == 2 ? 101 : d == 3 ? 41 : 21

# initial conditions next to unstable equilibria, displaced by 2 % of the box along their unstable directions
function _rg_equilibrium_seeds(m, eqs; frac = 0.02)
    sc = _rg_scale(m)
    d = dimension(m)
    seeds = Dynamica.SVector{d, Float64}[]
    for e in eqs
        e.stability == :stable && continue
        for (λ, v) in zip(e.eigenvalues, eachcol(e.eigenvectors))
            real(λ) >= -1e-9 || continue
            for dir in (real.(v), imag.(v))
                _rg_LA.norm(dir) > 1e-8 || continue
                dir = dir ./ _rg_LA.norm(dir ./ sc)
                for sgn in (-1, 1)
                    u = e.u .+ sgn * frac .* dir
                    Dynamica._inbox(m, u) && push!(seeds, Dynamica.SVector{d}(u))
                end
            end
        end
    end
    return seeds
end

# Classify one candidate attractor by integration: a transient of length T, then windows of Tw,
# 2Tw, ... (up to maxwin) until the orbit settles. Returns (kind, period, point, orbit) with kind ∈
# (:fixed, :slowfixed, :cycle, :other, :escaped).
function _rg_classify(m, u0, stable; T = 200.0, Tw = 200.0, maxwin = 4, npts = 2000)
    sc = _rg_scale(m)
    X, t = trajectory(m, T, u0; npoints = 2, abstol = 1e-9, reltol = 1e-7)
    t[end] < T * (1 - 1e-9) && return (kind = :escaped, period = NaN, point = collect(X[end]), orbit = zeros(0, 0))
    u1 = collect(X[end])
    win = Tw
    for k in 1:maxwin
        X, t = trajectory(m, win, u1; npoints = npts * 2^(k - 1), abstol = 1e-9, reltol = 1e-7)
        t[end] < win * (1 - 1e-9) && return (kind = :escaped, period = NaN, point = collect(X[end]), orbit = zeros(0, 0))
        U = reduce(hcat, collect.(X))
        n = size(U, 2)
        e = _scaled_extent(U, sc)
        e < 1e-4 && return (kind = :fixed, period = NaN, point = U[:, end], orbit = U[:, end:end])
        if any(s -> _scaled_dist(U[:, end], s.u, sc) < 1e-3, stable) && _scaled_extent(U[:, n÷2:end], sc) < 0.5e
            return (kind = :fixed, period = NaN, point = U[:, end], orbit = U[:, end:end])
        end
        P = _orbit_period(U, t, sc)
        if P !== nothing && P <= (t[end] - t[1]) / 3
            A = [_scaled_extent(U[:, r], sc) for r in (1:n÷3, n÷3+1:2n÷3, 2n÷3+1:n)]
            stepmax = maximum(_scaled_dist(view(U, :, i), view(U, :, i + 1), sc) for i in 1:n-1)
            tolA = 0.005A[3] + stepmax                 # the extent jitters by about one sampling step
            d1, d2 = A[2] - A[1], A[3] - A[2]
            (abs(d1) < tolA && abs(d2) < tolA) && return (kind = :cycle, period = P, point = U[:, end], orbit = U[:, 2n÷3:end])
            # still drifting (near a Hopf point): does a periodic orbit of finite amplitude exist?
            lc = try
                find_limit_cycle(m, U[:, end], P)
            catch err
                err isa InterruptException && rethrow()
                nothing
            end
            if lc !== nothing
                _scaled_extent(lc.orbit, sc) < 1e-4 && return (kind = :slowfixed, period = P, point = U[:, end], orbit = zeros(0, 0))
                lc.stability in (:stable, :nonhyperbolic) &&
                    return (kind = :cycle, period = lc.period, point = U[:, end], orbit = U[:, 2n÷3:end])
            end
            if k == maxwin   # Aitken limit of the amplitude ≈ 0 ⇒ a slow spiral into a point
                Ainf = abs(d2 - d1) < 1e-12 ? A[3] : A[3] - d2^2 / (d2 - d1)
                (d1 < 0 && d2 < 0 && Ainf < 0.2A[3]) &&
                    return (kind = :slowfixed, period = P, point = U[:, end], orbit = zeros(0, 0))
                return (kind = :cycle, period = P, point = U[:, end], orbit = U[:, 2n÷3:end])
            end
        end
        u1 = U[:, end]
        win *= 2
    end
    return (kind = :other, period = NaN, point = u1, orbit = zeros(0, 0))
end

# u lies on the sampled orbit U: within `tol` (box-scaled), or within the largest gap between
# consecutive samples (fast segments of relaxation oscillations are sparsely sampled)
function _rg_on_orbit(u, U, sc; tol = 0.02)
    size(U, 2) == 0 && return false
    gap = maximum((_scaled_dist(view(U, :, j), view(U, :, j + 1), sc) for j in 1:size(U, 2)-1); init = 0.0)
    return minimum(_scaled_dist(u, view(U, :, j), sc) for j in axes(U, 2)) < max(tol, 0.6gap)
end

"""
    attractor_census(m; nics = 30, T = 200, res = nothing, rec = 1000, seed = 1, extra_seeds = []) -> AttractorCensus

The equilibria (exact counts by stability, from `equilibria`) and the attractors that are not
stable equilibria (limit cycles and other bounded attractors) of `m` at its current parameters.

Attractors are found with Attractors.jl's recurrence algorithm on a `res`-per-state grid over the
state box (default 201, 101, 41, 21 cells per state for 1, 2, 3, ≥ 4 states) from `nics` random
initial conditions, seeds just off every unstable equilibrium along its unstable directions, and
`extra_seeds`; an attractor counts once it has revisited its cells `rec` times. Each candidate is
then integrated for a transient `T` and classified (see the file header).
"""
function attractor_census(m::DynamicalModel; nics::Int = 30, T = 200.0, res = nothing, rec::Int = 1000,
                          seed::Int = 1, extra_seeds = [])
    d = dimension(m)
    sc = _rg_scale(m)
    res = something(res, _rg_defres(d))
    eqs = equilibria(m)
    count_(s) = count(e -> e.stability == s, eqs)
    stable = filter(e -> e.stability == :stable, eqs)
    rng = Attractors.Random.Xoshiro(seed)
    lo = first.(m.bounds)
    ics = vcat([Dynamica.SVector{d, Float64}(lo .+ rand(rng, d) .* sc) for _ in 1:nics], _rg_equilibrium_seeds(m, eqs),
               [Dynamica.SVector{d, Float64}(u) for u in extra_seeds])
    fs, atts, _ = _recurrence_attractors(m, ics, eqs; res, rec)
    cands = atts === nothing ? ics : [A[end] for A in values(atts)]   # the search failed twice: classify every start
    cell = sc ./ (res - 1)
    on_stable(u) = any(e -> maximum(abs.(u .- e.u) ./ cell) <= 1.5, stable)
    cycles = _rg_Cycle[]
    other = Vector{Float64}[]
    for u in cands
        on_stable(u) && continue                                    # a stable equilibrium: already counted
        any(c -> _rg_on_orbit(u, c.orbit, sc), cycles) && continue  # a cycle found already
        c = _rg_classify(m, u, stable; T)
        if c.kind == :cycle
            orb = c.orbit[:, 1:max(1, size(c.orbit, 2) ÷ 400):end]
            same(o) = all(j -> _rg_on_orbit(view(orb, :, j), o.orbit, sc), 1:max(1, size(orb, 2) ÷ 50):size(orb, 2))
            same_rev(o) = all(j -> _rg_on_orbit(view(o.orbit, :, j), orb, sc), 1:max(1, size(o.orbit, 2) ÷ 50):size(o.orbit, 2))
            any(o -> same(o) || same_rev(o), cycles) || push!(cycles, (period = c.period, point = c.point, orbit = orb))
        elseif c.kind == :other
            push!(other, c.point)
        end
    end
    escaped = fs === nothing ? NaN : get(fs, -1, 0.0)
    return AttractorCensus(length(stable), count_(:saddle), count_(:unstable), count_(:nonhyperbolic), cycles,
                           other, escaped)
end

# ── the chart ────────────────────────────────────────────────────────────────

function _rg_key(c::AttractorCensus, by)
    c.nonhyperbolic > 0 && return nothing
    by == :attractors ? (stable = c.stable, saddle = 0, unstable = 0, cycles = _rg_ncycles(c), other = _rg_nother(c)) :
                        (stable = c.stable, saddle = c.saddle, unstable = c.unstable, cycles = _rg_ncycles(c), other = _rg_nother(c))
end

_rg_plural(k, w) = k == 1 ? "1 $w" : "$k $(w)s"
function _rg_label(k::RegionKey)
    parts = String[]
    k.stable > 0 && push!(parts, "$(k.stable) stable eq")
    k.cycles > 0 && push!(parts, _rg_plural(k.cycles, "cycle"))
    k.other > 0 && push!(parts, _rg_plural(k.other, "other attractor"))
    main = isempty(parts) ? "no attractor in box" : join(parts, " + ")
    det = String[]
    k.saddle > 0 && push!(det, _rg_plural(k.saddle, "saddle"))
    k.unstable > 0 && push!(det, "$(k.unstable) unstable eq")
    return main, join(det, ", ")
end

"""
    chart_regions(m, (p1, p2); n = 25, by = :full, nics = 30, T = 200, res = nothing, rec = 1000,
                  repair = 2, min_cells = max(3, n²/200), seed = 1) -> ChartRegions

Label the `n × n` grid (or `n = (n1, n2)`) over the ranges of `p1` and `p2` by the attractors
found at each point with [`attractor_census`](@ref), and split it into 8-connected regions of
equal label ([`RegionKey`](@ref)): with `by = :full` the counts of stable, saddle and unstable
equilibria, limit cycles and other attractors; with `by = :attractors` only the attractors.
`repair` passes re-run points that have fewer cycles/other attractors than a neighbour, seeded
from the neighbour's attractors (0 turns this off). Regions with fewer than `min_cells` cells are
flagged `small`. Threaded over grid points; log messages from the solvers are suppressed.
"""
function chart_regions(m::DynamicalModel, (p1, p2)::Tuple{Symbol, Symbol}; n = 25, by::Symbol = :full,
                       nics::Int = 30, T = 200.0, res = nothing, rec::Int = 1000, repair::Int = 2,
                       min_cells = nothing, seed::Int = 1)
    by in (:full, :attractors) || throw(ArgumentError("by must be :full or :attractors"))
    p1 == p2 && throw(ArgumentError("the two parameters must differ, got $p1 twice"))
    n1, n2 = n isa Integer ? (n, n) : n
    min(n1, n2) >= 2 || throw(ArgumentError("the grid needs at least 2 points per parameter"))
    v1 = collect(range(Dynamica._prange(m, p1)...; length = n1))
    v2 = collect(range(Dynamica._prange(m, p2)...; length = n2))
    t0 = time()
    census = Matrix{AttractorCensus}(undef, n1, n2)
    at(I) = m(; (p1 => v1[I[1]], p2 => v2[I[2]])...)
    # the ODE solvers warn on every trajectory that blows up; Threads.@threads' tasks inherit this logger
    _rg_Logging.with_logger(_rg_Logging.NullLogger()) do
        Threads.@threads :greedy for I in vec(collect(CartesianIndices(census)))
            census[I] = attractor_census(at(I); nics, T, res, rec, seed = seed + I[1] + n1 * I[2])
        end
        # repair: a point with fewer cycles/other attractors than a neighbour is re-run, seeded from
        # points on the neighbour's attractors (catches attractors with tiny basins next to curves)
        for _ in 1:repair
            todo = Tuple{CartesianIndex{2}, Vector{Vector{Float64}}}[]
            for I in CartesianIndices(census)
                seeds = Vector{Float64}[]
                for J in CartesianIndices((max(1, I[1]-1):min(n1, I[1]+1), max(1, I[2]-1):min(n2, I[2]+1)))
                    J == I && continue
                    (_rg_ncycles(census[J]) > _rg_ncycles(census[I]) || _rg_nother(census[J]) > _rg_nother(census[I])) || continue
                    for c in census[J].cycles
                        append!(seeds, [c.orbit[:, j] for j in round.(Int, range(1, size(c.orbit, 2); length = 8))])
                    end
                    append!(seeds, census[J].other)
                end
                isempty(seeds) || push!(todo, (I, seeds))
            end
            isempty(todo) && break
            changed = Threads.Atomic{Int}(0)
            Threads.@threads :greedy for (I, seeds) in todo
                c = attractor_census(at(I); nics, T, res, rec, seed = seed + I[1] + n1 * I[2], extra_seeds = seeds)
                if (_rg_ncycles(c), _rg_nother(c)) != (_rg_ncycles(census[I]), _rg_nother(census[I]))
                    census[I] = c
                    Threads.atomic_add!(changed, 1)
                end
            end
            changed[] == 0 && break
        end
    end
    keys_ = [_rg_key(c, by) for c in census]
    region, regions = _rg_components(keys_, v1, v2, [c.escaped for c in census];
                                     min_cells = something(min_cells, max(3, n1 * n2 ÷ 200)))
    return ChartRegions((p1, p2), (v1, v2), region, census, regions,
                        (; n = (n1, n2), by, nics, T, res = something(res, _rg_defres(dimension(m))), rec, repair),
                        time() - t0)
end

# 8-connected components of equal key (thin curved regions are only diagonally connected on a
# grid); representative = the cell farthest (in grid steps) from any cell outside the component,
# the grid edge counting as outside
const _rg_NEIGHBOURS = Tuple(CartesianIndex(i, j) for i in -1:1 for j in -1:1 if (i, j) != (0, 0))
function _rg_components(keys_, v1, v2, escaped; min_cells)
    n1, n2 = size(keys_)
    region = zeros(Int, n1, n2)
    regions = ChartRegion[]
    for I0 in CartesianIndices(keys_)
        (region[I0] != 0 || keys_[I0] === nothing) && continue
        id = length(regions) + 1
        k = keys_[I0]
        stack = [I0]
        region[I0] = id
        members = CartesianIndex{2}[]
        while !isempty(stack)
            I = pop!(stack)
            push!(members, I)
            for δ in _rg_NEIGHBOURS
                J = I + δ
                checkbounds(Bool, keys_, J) || continue
                (region[J] == 0 && keys_[J] == k) || continue
                region[J] = id
                push!(stack, J)
            end
        end
        # cells just outside the component (including positions beyond the grid edge)
        outside = unique!([I + δ for I in members
                           for δ in (CartesianIndex(1, 0), CartesianIndex(-1, 0), CartesianIndex(0, 1), CartesianIndex(0, -1))
                           if !checkbounds(Bool, region, I + δ) || region[I + δ] != id])
        depth(I) = minimum(hypot(I[1] - J[1], I[2] - J[2]) for J in outside)
        depths = map(depth, members)
        best = members[argmax(depths)]
        main, det = _rg_label(k)
        esc = 0.0
        for I in members
            esc += escaped[I]
        end
        push!(regions, ChartRegion(id, k, main, det, length(members), length(members) / (n1 * n2),
                                   (v1[best[1]], v2[best[2]]), maximum(depths), length(members) < min_cells,
                                   esc / length(members)))
    end
    return region, regions
end

# ── output ───────────────────────────────────────────────────────────────────

_rg_width(v) = last(v) - first(v)   # the range of a parameter's grid, the scale of its values in json_round

"""
    region_table(cr::ChartRegions) -> Vector{Dict{String, Any}}

JSON-ready list of the regions: `"id"`, `"label"`, `"detail"` (saddles and unstable equilibria;
`""` if none, always `""` with `by = :attractors`), `"counts"` (`"stable_equilibria"`,
`"limit_cycles"`, `"other_attractors"`, and with `by = :full` also `"saddles"` and
`"unstable_equilibria"`), `"point"` (`{p1: value, p2: value}`, the representative point),
`"area_fraction"`, `"cells"`, `"depth"`, `"small"` and `"escaped_fraction"` (`nothing` where the
recurrence search failed). Numbers are rounded to keep the output compact.
"""
function region_table(cr::ChartRegions)
    p1, p2 = cr.params
    full = cr.settings.by == :full
    map(cr.regions) do r
        counts = Dict{String, Any}("stable_equilibria" => r.key.stable, "limit_cycles" => r.key.cycles,
                                   "other_attractors" => r.key.other)
        full && merge!(counts, Dict{String, Any}("saddles" => r.key.saddle, "unstable_equilibria" => r.key.unstable))
        Dict{String, Any}("id" => r.id, "label" => r.label, "detail" => r.detail, "counts" => counts,
            "point" => Dict{String, Any}(string(p1) => json_round(r.point[1]; scale = _rg_width(cr.values[1])),
                                         string(p2) => json_round(r.point[2]; scale = _rg_width(cr.values[2]))),
            "area_fraction" => json_round(r.area_fraction; sigdigits = 4), "cells" => r.cells,
            "depth" => json_round(r.depth; sigdigits = 3), "small" => r.small,
            "escaped_fraction" => isnan(r.escaped) ? nothing : json_round(r.escaped; sigdigits = 3))
    end
end

const _rg_REGION_COLORS = [:lightskyblue, :palegreen, :navajowhite, :plum, :lightpink, :khaki, :paleturquoise,
                           :lightsalmon, :thistle, :lightgreen, :wheat, :powderblue]

# label and detail as one string, e.g. "1 stable eq + 1 cycle (1 saddle, 1 unstable eq)"
_rg_fulllabel(r) = isempty(r.detail) ? r.label : r.label * " (" * r.detail * ")"
_rg_roomy(r, text, min_depth) = text == :all || (!r.small && r.depth >= min_depth)

"""
    region_key(cr::ChartRegions; text = :auto, min_depth = 2) -> Vector{Pair{String, String}}

The caption key for the regions that [`chart_regions!`](@ref) (with the same `text` and
`min_depth`) marks by their short id only: `["R4" => "1 stable eq + 1 cycle (1 saddle, 1 unstable eq)", ...]`.
Empty when every region carries its label (or with `text = :none`).
"""
function region_key(cr::ChartRegions; text = :auto, min_depth = 2)
    text in (:auto, :all, :none) || throw(ArgumentError("text must be :auto, :all or :none"))
    text == :none && return Pair{String, String}[]
    return ["R$(r.id)" => _rg_fulllabel(r) for r in cr.regions if !_rg_roomy(r, text, min_depth)]
end

# Move the anchors of centred labels so that each label lies inside the axis limits (a label on
# a region at the edge of the grid would otherwise be cut off). Widths come from the font metrics
# and the axis's current size in pixels, so the figure layout should be complete.
function _rg_fit_labels(ax, pts, strs, fontsize; margin = 4)
    Mk = CairoMakie.Makie
    W, H = Mk.widths(ax.scene.viewport[])
    lims = ax.finallimits[]
    (x0, y0), (dx, dy) = Mk.origin(lims), Mk.widths(lims)
    (W > 0 && H > 0 && dx > 0 && dy > 0) || return pts
    font = Mk.to_font("TeX Gyre Heros Makie")   # Makie's default font
    inside(c, half, lo, len) = 2half >= len ? lo + len / 2 : clamp(c, lo + half, lo + len - half)
    return map(pts, strs) do p, s
        lines = split(s, '\n')
        hw = maximum(l -> Mk.widths(Mk.text_bb(l, font, fontsize))[1], lines) / 2 + margin
        hh = 1.2fontsize * length(lines) / 2 + margin
        CairoMakie.Point2f(inside(p[1], hw * dx / W, x0, dx), inside(p[2], hh * dy / H, y0, dy))
    end
end

"""
    chart_regions!(ax, cr::ChartRegions; fill = true, text = :auto, detail = false, alpha = 0.35,
                   fontsize = 11, min_depth = 2) -> Vector{Pair{String, String}}

Shade the regions on a 2D Makie axis whose x and y are `cr.params` (one colour per distinct label,
grid points on a curve left blank) and mark each region at its representative point. The fill is
placed below every other plot in the axis, so it can be drawn before or after the fold/Hopf curves
(`parameter_chart!`). `text = :auto` prints the label in regions whose representative point lies
at least `min_depth` grid steps from the region's edge and only the short id (`R4`) in thinner or
`small` ones; `text = :all` prints every label, `text = :none` none. `detail = true` adds the
saddles and unstable equilibria to the printed labels, on a second line. Draw the regions after
the curves so that the labels lie on top of them (a white glow keeps them readable), and after
the rest of the figure layout: a label that would stick out of the axis is moved inwards.

Returns the caption key for the regions marked by id, as [`region_key`](@ref):
`["R4" => "1 stable eq + 1 cycle (1 saddle, 1 unstable eq)", ...]`.
"""
function chart_regions!(ax, cr::ChartRegions; fill = true, text = :auto, detail = false, alpha = 0.35, fontsize = 11,
                        min_depth = 2)
    key = region_key(cr; text, min_depth)
    v1, v2 = cr.values
    kinds = unique(r.key for r in cr.regions)
    if fill && !isempty(kinds)
        kindof = Dict(k => i for (i, k) in enumerate(kinds))
        K = Float64[cr.region[I] == 0 ? NaN : kindof[cr.regions[cr.region[I]].key] for I in CartesianIndices(cr.region)]
        cols = [(_rg_REGION_COLORS[mod1(i, length(_rg_REGION_COLORS))], alpha) for i in eachindex(kinds)]
        hm = CairoMakie.heatmap!(ax, v1, v2, K; colormap = length(cols) == 1 ? [cols[1], cols[1]] : cols,
                                 colorrange = (1, max(2, length(kinds))), nan_color = :transparent)
        CairoMakie.translate!(hm, 0, 0, -100)   # under the curves and markers, whatever the drawing order
    end
    (text == :none || isempty(cr.regions)) && return key
    lab(r) = detail && !isempty(r.detail) ? r.label * "\n(" * r.detail * ")" : r.label
    strs = [_rg_roomy(r, text, min_depth) ? lab(r) : "R$(r.id)" for r in cr.regions]
    pts = _rg_fit_labels(ax, [CairoMakie.Point2f(r.point...) for r in cr.regions], strs, fontsize)
    # a white glow keeps the text readable where it overlaps a curve
    CairoMakie.text!(ax, pts; text = strs, align = (:center, :center), fontsize, color = :black,
                     glowcolor = (:white, 0.85), glowwidth = 2.5)
    return key
end
