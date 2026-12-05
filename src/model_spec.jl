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
    json_round(x; sigdigits = 10, scale = 0)

`x` as a JSON number for a tool's output, without floating-point noise: rounded to `sigdigits`
significant digits (0.30000000000000004 → 0.3), and, given the `scale` the value lives on (the
width of a state's or parameter's range, see [`json_state`](@ref)), set to 0 when it is smaller
than `10^-sigdigits × scale` in magnitude (1e-17 → 0). `NaN`/`±Inf` become strings, as in
[`json_number`](@ref). A complex number becomes `{"re", "im"}`, by default on the scale `abs(x)`,
so a numerically zero imaginary part becomes 0.

The default of 10 digits is for values a client may pass back to another tool (parameter values,
states, periods); counts in summaries and timings use fewer.
"""
function json_round(x::Real; sigdigits::Integer = 10, scale::Real = 0)
    isfinite(x) || return string(x)
    y = Float64(x)
    abs(y) < exp10(-sigdigits) * scale && return 0.0
    return round(y; sigdigits) + 0.0   # + 0.0 turns -0.0 into 0.0
end
json_round(x::Complex; sigdigits::Integer = 10, scale::Real = abs(x)) =
    Dict("re" => json_round(real(x); sigdigits, scale), "im" => json_round(imag(x); sigdigits, scale))

# width of a parameter's range, the scale of its values in json_round
_param_scale(m, k) = ((lo, hi) = m.pbounds[k]; hi - lo)

"""
    json_state(m, u; sigdigits = 10) -> Dict

`{state name: value}` for the point `u` of model `m`, each value rounded with
[`json_round`](@ref) on the scale of its state's range.
"""
json_state(m, u; sigdigits::Integer = 10) =
    Dict{String, Any}(string(n) => json_round(x; sigdigits, scale = hi - lo) for (n, x, (lo, hi)) in zip(statenames(m), u, m.bounds))

"""
    json_parameter(m, k, x; sigdigits = 10)
    json_parameters(m) -> Dict

A value `x` of parameter `k` of model `m`, rounded with [`json_round`](@ref) on the scale of the
parameter's range; and `{parameter name: value}` for all of `m`'s current values.
"""
json_parameter(m, k, x; sigdigits::Integer = 10) = json_round(x; sigdigits, scale = _param_scale(m, k))
json_parameters(m) = Dict{String, Any}(string(k) => json_parameter(m, k, v) for (k, v) in pairs(m.p))

"""
    capture_stdout(f) -> (result of f(), printed::String)

Run `f()` with the process's stdout redirected to a temporary file and return its result together
with whatever it printed (from Julia or from C libraries). The MCP client reads JSON-RPC messages
from stdout, so a stray print would corrupt the stream. The server's transport is unaffected: it
writes to the `stdout` object it captured at start-up, which Julia backs with its own duplicate of
file descriptor 1.
"""
function capture_stdout(f)
    mktemp() do path, io
        result = redirect_stdout(f, io)
        close(io)
        return result, read(path, String)
    end
end

# ── keeping stdout clean while a tool runs ───────────────────────────────────
#
# The client reads JSON-RPC messages from stdout, so a tool must not write there. Solvers do:
# BifurcationKit `printstyled`s Newton failures and `display`s residuals. Two routes lead to the
# real stdout:
#   1. writes to `Base.stdout` (print, printstyled) and to file descriptor 1 (C libraries);
#   2. `display`, which in a non-interactive process writes to the stream saved at start-up
#      (a `TextDisplay` at the bottom of the display stack), not to `Base.stdout`.
# `redirect_stdout` catches route 1 only, so a `TextDisplay` on the capture file is pushed for
# route 2. The server's transport is unaffected: it writes to the `stdout` object it saved at
# start-up, which Julia backs with its own duplicate of descriptor 1 (`redirect_stdout` replaces
# descriptor 1 itself), so replies and notifications sent while a handler runs still reach the
# client. Redirection is process-wide, so it is reference-counted: overlapping handlers (tool
# calls run as background tasks) share one capture, which the last one to finish restores.

const _GUARD_LOCK = ReentrantLock()
const _GUARD_DEPTH = Ref(0)
const _GUARD_STATE = Ref{Any}(nothing)   # (path, io, saved stdout, display, redirected) while active

# streams `redirect_stdout` can switch back to (an IOBuffer or IOContext cannot be)
_redirectable(io) = io isa Union{IOStream, Base.LibuvStream, Base.AbstractPipe, Base.DevNull}

function _guard_enter()
    lock(_GUARD_LOCK) do
        if _GUARD_DEPTH[] == 0
            path, io = mktemp()
            saved = stdout
            redirected = _redirectable(saved)
            redirected && redirect_stdout(io)
            disp = TextDisplay(io)
            pushdisplay(disp)
            _GUARD_STATE[] = (; path, io, saved, disp, redirected)
        end
        _GUARD_DEPTH[] += 1
    end
    return nothing
end

# Leave the guard; returns what was captured if this was the last handler running, else "".
function _guard_exit()
    lock(_GUARD_LOCK) do
        _GUARD_DEPTH[] -= 1
        _GUARD_DEPTH[] == 0 || return ""
        (; path, io, saved, disp, redirected) = _GUARD_STATE[]
        _GUARD_STATE[] = nothing
        popdisplay(disp)
        Libc.flush_cstdio()                  # C stdio buffers still destined for descriptor 1
        redirected && redirect_stdout(saved)
        close(io)
        printed = read(path, String)
        rm(path; force = true)
        return printed
    end
end

"""
    guard_stdout(f, name) -> f()

Run `f()` so that nothing it prints reaches the process's stdout, the MCP message stream:
writes to `stdout` (from Julia or from C libraries) and `display` output are captured in a
temporary file and reported afterwards with `@warn` (stderr, or a log notification to the
client), naming the tool `name`. [`dynamica_tool`](@ref) runs every handler this way.
Overlapping calls (from several tasks) share one capture, reported by the last to finish.
"""
function guard_stdout(f, name)
    _guard_enter()
    printed = ""
    try
        return f()
    finally
        printed = _guard_exit()
        isempty(printed) || @warn "tool $name: suppressed $(sizeof(printed)) bytes written to stdout or display " *
                                  "while it ran (stdout carries the MCP messages)" printed = first(printed, 2000)
    end
end

"""
    dynamica_tool(; name, description, properties, required = ["model"], handler)

An `MCPTool` whose input schema is an object with the given `properties` (a JSON Schema
`Dict` per argument; use [`MODEL_SCHEMA`](@ref) for `"model"`). `handler(args::AbstractDict)`
returns a `Dict` (sent as JSON) or a `Content`. The handler runs under [`guard_stdout`](@ref),
so whatever it or the solvers print cannot corrupt the message stream. Errors thrown by the
handler are returned to the client as an MCP error result with the message, instead of
crashing the call. Set `read_only = false` for tools that can write files (e.g. via `save_path`).
"""
function dynamica_tool(; name, description, properties, required = ["model"], handler, read_only = true)
    schema = Dict{String, Any}("type" => "object", "properties" => properties, "required" => required)
    wrapped = function (args)
        try
            return guard_stdout(() -> handler(args), name)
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
