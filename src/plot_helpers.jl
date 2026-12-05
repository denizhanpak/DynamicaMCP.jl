# ════════════════════════════════════════════════════════════════════════════
#  Shared helpers for tools that return a picture (CairoMakie → PNG)
# ════════════════════════════════════════════════════════════════════════════

"""
    PLOT_STATES_SCHEMA

JSON Schema of the `states` argument of plotting tools: which state variables become the axes.
"""
const PLOT_STATES_SCHEMA = Dict{String, Any}(
    "type" => "array", "items" => Dict("type" => "string"), "minItems" => 2, "maxItems" => 3,
    "description" => "State variables to put on the axes (2 → planar plot, 3 → 3D plot). The plot is a " *
                     "projection onto these. Default: the first three states (the first two if the model has 2 states or 'dims' = 2).")

"""
    PLOT_DIMS_SCHEMA

JSON Schema of the `dims` argument of plotting tools: 2 or 3 axes when `states` is not given.
"""
const PLOT_DIMS_SCHEMA = Dict{String, Any}(
    "type" => "integer", "enum" => [2, 3],
    "description" => "Number of plot axes when 'states' is not given: 3 (default when the model has ≥ 3 states) or 2.")

"""
    SAVE_PATH_SCHEMA

JSON Schema of the optional `save_path` argument of plotting tools.
"""
const SAVE_PATH_SCHEMA = Dict{String, Any}("type" => "string",
    "description" => "Optional .png file path to also write the image to.")

"""
    plot_states(m, args) -> Vector{Symbol}

The state variables to plot, from a tool's `states`/`dims` arguments (see [`PLOT_STATES_SCHEMA`](@ref)).
"""
function plot_states(m, args)
    names = statenames(m)
    given = get(args, "states", nothing)
    if given !== nothing
        given isa AbstractVector || throw(ArgumentError("states must be an array of state names"))
        vs = Symbol.(string.(given))
        bad = setdiff(vs, names)
        isempty(bad) || throw(ArgumentError("unknown states $(string.(bad)); the states are $(string.(names))"))
        allunique(vs) || throw(ArgumentError("states must not repeat a name"))
        2 <= length(vs) <= 3 || throw(ArgumentError("states must name 2 or 3 state variables, got $(length(vs))"))
        return vs
    end
    length(names) >= 2 || throw(ArgumentError("plots need at least 2 state variables; this model has 1"))
    d = Int(get(args, "dims", min(3, length(names))))
    d in (2, 3) || throw(ArgumentError("dims must be 2 or 3"))
    d <= length(names) || throw(ArgumentError("dims = $d but the model has only $(length(names)) states"))
    return names[1:d]
end

"""
    plot_axis(pos, m, vars) -> Axis or Axis3

Dynamica's `statespace_axis` on `pos` for the plotted `vars`, without background grid lines.
"""
plot_axis(pos, m, vars) = length(vars) == 3 ?
    statespace_axis(pos, m; vars, xgridvisible = false, ygridvisible = false, zgridvisible = false) :
    statespace_axis(pos, m; vars, xgridvisible = false, ygridvisible = false)

"""
    png_bytes(fig) -> Vector{UInt8}

Render a Makie figure to PNG with CairoMakie.
"""
function png_bytes(fig)
    io = IOBuffer()
    show(io, MIME"image/png"(), fig; backend = CairoMakie)
    return take!(io)
end

"""
    check_save_path(save_path) -> String

The absolute path for a `save_path` argument (see [`SAVE_PATH_SCHEMA`](@ref)); throws an
`ArgumentError` unless it ends in `.png` and its directory exists. Slow tools call it before
computing, so a bad path fails at once.
"""
function check_save_path(save_path)
    save_path isa AbstractString || throw(ArgumentError("save_path must be a string, got $(repr(save_path))"))
    path = abspath(expanduser(string(save_path)))
    endswith(lowercase(path), ".png") || throw(ArgumentError("save_path must end in .png"))
    isdir(dirname(path)) || throw(ArgumentError("save_path's directory $(dirname(path)) does not exist"))
    return path
end

"""
    png_size(png::AbstractVector{UInt8}) -> (width, height)

Pixel size of a PNG image, read from its header.
"""
png_size(png::AbstractVector{UInt8}) = (Int(ntoh(reinterpret(UInt32, png[17:20])[1])),
                                         Int(ntoh(reinterpret(UInt32, png[21:24])[1])))

"""
    plot_result(fig, summary::AbstractDict; save_path = nothing, png = png_bytes(fig)) -> Vector{Content}

A tool result with the figure as a PNG image followed by `summary` as JSON text. If `save_path`
is given, the PNG is also written there and the path is added to the summary as `"saved_to"`.
"""
function plot_result(fig, summary::AbstractDict; save_path = nothing, png = png_bytes(fig))
    if save_path !== nothing
        path = check_save_path(save_path)
        write(path, png)
        summary = merge(summary, Dict{String, Any}("saved_to" => path))
    end
    return Content[ImageContent(data = png, mime_type = "image/png"),
                   TextContent(text = ModelContextProtocol.JSON3.write(summary))]
end
