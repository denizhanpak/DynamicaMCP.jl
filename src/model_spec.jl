# ════════════════════════════════════════════════════════════════════════════
#  Model specifications sent by MCP clients, and the shared tool helper
# ════════════════════════════════════════════════════════════════════════════

# Functions a right-hand side may call. Anything else is rejected before compiling.
const ALLOWED_FUNCTIONS = Set([:+, :-, :*, :/, :^, :exp, :log, :log10, :sqrt, :abs,
                               :sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh])
const ALLOWED_CONSTANTS = Set([:pi])
# Names a state or parameter may not take: the generated function's arguments and the allowed calls/constants.
const RESERVED_SPEC_NAMES = union(Set([:u, :p]), ALLOWED_FUNCTIONS, ALLOWED_CONSTANTS)

"""
    MODEL_SCHEMA

JSON Schema of the `model` argument every Dynamica tool takes.
"""
const MODEL_SCHEMA = Dict{String, Any}(
    "type" => "object",
    "description" => "An autonomous ODE system du/dt = f(u, p). Example (cubic): " *
                     "{\"states\": [{\"name\": \"x\", \"min\": -5, \"max\": 5}], " *
                     "\"parameters\": [{\"name\": \"c\", \"min\": -5, \"max\": 5, \"value\": 0}, " *
                     "{\"name\": \"d\", \"min\": -5, \"max\": 5, \"value\": 5}], " *
                     "\"rhs\": [\"-x^3 + d*x + c\"]}",
    "properties" => Dict{String, Any}(
        "states" => Dict{String, Any}(
            "type" => "array", "minItems" => 1,
            "description" => "State variables with the range of interest for each (used to search for equilibria, set plot limits, ...).",
            "items" => Dict{String, Any}(
                "type" => "object",
                "properties" => Dict{String, Any}("name" => Dict("type" => "string"),
                                                  "min" => Dict("type" => "number"), "max" => Dict("type" => "number")),
                "required" => ["name", "min", "max"])),
        "parameters" => Dict{String, Any}(
            "type" => "array",
            "description" => "Parameters with a range and an optional current value (defaults to 0 clamped into the range).",
            "items" => Dict{String, Any}(
                "type" => "object",
                "properties" => Dict{String, Any}("name" => Dict("type" => "string"),
                                                  "min" => Dict("type" => "number"), "max" => Dict("type" => "number"),
                                                  "value" => Dict("type" => "number")),
                "required" => ["name", "min", "max"])),
        "rhs" => Dict{String, Any}(
            "type" => "array", "items" => Dict("type" => "string"),
            "description" => "One expression per state variable, in the same order, written in the state and parameter names. " *
                             "Allowed: numbers, + - * / ^, pi, and " *
                             join(sort(string.(collect(setdiff(ALLOWED_FUNCTIONS, Set([:+, :-, :*, :/, :^]))))), ", ") * ".")),
    "required" => ["states", "rhs"])

function _spec_name(x, what)
    s = Symbol(string(x))
    Base.isidentifier(s) || throw(ArgumentError("$what name \"$x\" is not a valid identifier"))
    s in RESERVED_SPEC_NAMES && throw(ArgumentError("$what name \"$x\" is reserved; rename it"))
    return s
end

# Reject everything except numbers, known names and allowed calls.
function _check_expr(ex, names, src)
    ex isa Number && return nothing
    if ex isa Symbol
        (ex in names || ex in ALLOWED_CONSTANTS) && return nothing
        throw(ArgumentError("unknown name `$ex` in \"$src\"; the states and parameters are $(collect(names))"))
    end
    if ex isa Expr && ex.head === :call && ex.args[1] isa Symbol
        ex.args[1] in ALLOWED_FUNCTIONS ||
            throw(ArgumentError("function `$(ex.args[1])` is not allowed in \"$src\""))
        foreach(a -> _check_expr(a, names, src), ex.args[2:end])
        return nothing
    end
    throw(ArgumentError("unsupported expression `$ex` in \"$src\"; use arithmetic and the allowed functions only"))
end

"""
    parse_model(spec::AbstractDict) -> DynamicalModel

Build a `Dynamica.DynamicalModel` from a client's model specification (see [`MODEL_SCHEMA`](@ref)).
The right-hand side is compiled once into a generic Julia function, so it works with the
dual numbers, intervals and symbolic variables Dynamica's solvers pass in.
"""
function parse_model(spec::AbstractDict)
    states = get(spec, "states", nothing)
    states isa AbstractVector && !isempty(states) || throw(ArgumentError("model.states must be a non-empty array"))
    params = get(spec, "parameters", Any[])
    params === nothing && (params = Any[])
    rhs = get(spec, "rhs", nothing)
    rhs isa AbstractVector || throw(ArgumentError("model.rhs must be an array of strings"))
    length(rhs) == length(states) ||
        throw(DimensionMismatch("model.rhs has $(length(rhs)) expressions but model.states has $(length(states)) entries"))

    vars = [_spec_name(s["name"], "state") => (Float64(s["min"]), Float64(s["max"])) for s in states]
    pars = [_spec_name(q["name"], "parameter") => (Float64(q["min"]), Float64(q["max"])) for q in params]
    names = Set(vcat(first.(vars), first.(pars)))

    exprs = map(rhs) do s
        s isa AbstractString || throw(ArgumentError("model.rhs entries must be strings, got $(repr(s))"))
        ex = Meta.parse(s; raise = true)
        _check_expr(ex, names, s)
        ex
    end
    bindings = vcat([:($(first(v)) = u[$i]) for (i, v) in enumerate(vars)],
                    [:($(first(q)) = p.$(first(q))) for q in pars])
    f = @RuntimeGeneratedFunction(:((u, p) -> begin
        $(bindings...)
        [$(exprs...)]
    end))

    values = (Symbol(string(q["name"])) => Float64(q["value"]) for q in params if get(q, "value", nothing) !== nothing)
    return DynamicalModel(f, vars, pars; values...)
end

"""
    json_number(x)

`x` as a JSON-safe value: finite numbers pass through, `NaN`/`±Inf` become strings.
"""
json_number(x::Real) = isfinite(x) ? Float64(x) : string(x)
json_number(x::Complex) = Dict("re" => json_number(real(x)), "im" => json_number(imag(x)))

"""
    dynamica_tool(; name, description, properties, required = ["model"], handler)

An `MCPTool` whose input schema is an object with the given `properties` (a JSON Schema
`Dict` per argument; use [`MODEL_SCHEMA`](@ref) for `"model"`). `handler(args::AbstractDict)`
returns a `Dict` (sent as JSON) or a `Content`. Errors thrown by the handler are returned to
the client as an MCP error result with the message, instead of crashing the call.
Set `read_only = false` for tools that can write files (e.g. via `save_path`).
"""
function dynamica_tool(; name, description, properties, required = ["model"], handler, read_only = true)
    schema = Dict{String, Any}("type" => "object", "properties" => properties, "required" => required)
    wrapped = function (args)
        try
            return handler(args)
        catch err
            msg = sprint(showerror, err)
            if err isa ArgumentError || err isa DimensionMismatch   # bad input: the message says it all
                @warn "tool $name: $msg"
            else
                @warn "tool $name failed" exception = (err, catch_backtrace())
            end
            return CallToolResult(content = Content[TextContent(text = "Error: " * msg)], is_error = true)
        end
    end
    return MCPTool(name = name, description = description, input_schema = schema, handler = wrapped,
                   annotations = Dict{String, Any}("readOnlyHint" => read_only, "openWorldHint" => false))
end
