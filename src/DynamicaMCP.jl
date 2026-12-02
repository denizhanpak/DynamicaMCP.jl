"""
    DynamicaMCP

An MCP (Model Context Protocol) server that exposes Dynamica.jl's analyses as tools,
built on ModelContextProtocol.jl.

Tools are `MCPTool`s pushed onto [`TOOLS`](@ref); [`serve`](@ref) runs the server over stdio.
"""
module DynamicaMCP

using Dynamica
using ModelContextProtocol
using RuntimeGeneratedFunctions
using CairoMakie: CairoMakie, Figure
using Attractors: Attractors
using ChaosTools: ChaosTools

RuntimeGeneratedFunctions.init(@__MODULE__)

export serve

"""
    TOOLS

The tools the server exposes. Each one is an `MCPTool`; every file in `src/tools/` pushes its own.
"""
const TOOLS = MCPTool[]

include("model_spec.jl")
include("tools/equilibria.jl")
include("tools/equilibrium_branches.jl")
include("tools/limit_cycle.jl")
include("tools/bifurcation_curves.jl")
include("plot_helpers.jl")
include("tools/flow_plot.jl")
include("tools/phase_portrait.jl")

"""
    server()

Build the MCP server with every tool in [`TOOLS`](@ref).
"""
server() = mcp_server(name = "dynamica", version = string(pkgversion(@__MODULE__)), tools = TOOLS)

"""
    serve()

Run the server over stdio (blocks). The client talks to the server over stdout, so nothing
else in this process may print there. Use `@info`/`@warn`, which write to stderr.
"""
serve() = start!(server())

end # module DynamicaMCP
