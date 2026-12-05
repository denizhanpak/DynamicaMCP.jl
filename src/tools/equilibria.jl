# ════════════════════════════════════════════════════════════════════════════
#  Tool: equilibria — every equilibrium inside the state box, classified
# ════════════════════════════════════════════════════════════════════════════

function _equilibria_entry(m, e::Equilibrium, eigenvectors::Bool)
    ρ = maximum(abs, e.eigenvalues; init = 0.0)   # eigenvalues are rounded on the scale of the largest
    d = Dict{String, Any}(
        "state" => json_state(m, e.u),
        "stability" => string(e.stability),
        "type" => string(e.kind),
        "eigenvalues" => [json_round(λ; scale = ρ) for λ in e.eigenvalues])
    eigenvectors && (d["eigenvectors"] = [[json_round(z; scale = 1) for z in v] for v in eachcol(e.eigenvectors)])
    return d
end

function _equilibria_handler(args)
    m = parse_model(args["model"])
    tol = Float64(get(args, "tol", 1e-12))
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))
    vecs = get(args, "eigenvectors", false) === true
    eqs = equilibria(m; tol)
    return Dict{String, Any}(
        "parameters" => json_parameters(m),
        "count" => length(eqs),
        "equilibria" => [_equilibria_entry(m, e, vecs) for e in eqs])
end

push!(TOOLS, dynamica_tool(
    name = "equilibria",
    description = """
        Find ALL equilibria (steady states, f(u, p) = 0) of an ODE model inside the box given by \
        the states' min/max, at the parameters' current values, and classify each from the \
        eigenvalues of its Jacobian. Uses interval Newton, so no equilibrium in the box is missed \
        (if the model cannot be evaluated on intervals, a multi-start Newton fallback is used, which can miss some). \
        Use it as the first step of any analysis: to find steady states, check their stability, or \
        locate saddles before drawing a phase portrait. To see how equilibria move or appear as a \
        parameter changes, use a continuation tool instead.

        Output: {"parameters": {name: value} used, "count": n, "equilibria": [...]}, sorted by state. Each entry has \
        "state" ({state name: value}); "stability": "stable" (all Re λ < 0), "unstable" (all Re λ > 0), \
        "saddle" (mixed signs) or "nonhyperbolic" (some |Re λ| ≤ 1e-5, linearisation inconclusive, \
        often a bifurcation point); "type": "node" (real eigenvalues), "spiral" (all complex, i.e. a focus) \
        or "mixed"; "eigenvalues" as {"re", "im"} sorted by real part; and, if requested, "eigenvectors" \
        (one complex vector per eigenvalue, same order). An empty list means no equilibrium lies in the box.""",
    properties = Dict{String, Any}(
        "model" => MODEL_SCHEMA,
        "tol" => Dict{String, Any}("type" => "number", "default" => 1e-12,
                                   "description" => "Tolerance of the interval Newton root search. The default is fine almost always."),
        "eigenvectors" => Dict{String, Any}("type" => "boolean", "default" => false,
                                            "description" => "Also return the Jacobian's eigenvectors (e.g. a saddle's stable/unstable directions).")),
    required = ["model"],
    handler = _equilibria_handler))
