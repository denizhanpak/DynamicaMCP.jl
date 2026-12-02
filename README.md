# DynamicaMCP.jl

An MCP server that exposes [Dynamica.jl](../Dynamica.jl) analyses as tools for AI assistants.
It is built on [ModelContextProtocol.jl](https://github.com/JuliaSMLM/ModelContextProtocol.jl).

Dynamica.jl is expected to be checked out next to this folder (`../Dynamica.jl`). The
`[sources]` entry in `Project.toml` points there.

## Setup

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Register with Claude Code

```sh
claude mcp add -s user dynamica -- julia --project=$PWD $PWD/bin/server.jl
```

## Tutorial

[docs/tutorial.md](docs/tutorial.md) walks through a session with an assistant on three models
(a 1D cubic, a 2D competitive Lotka–Volterra system, and a 3-neuron CTRNN), using the four analysis tools (`equilibria`, `equilibrium_branches`, `limit_cycle`,
`bifurcation_curves`). Two plotting tools, `flow_plot` and `phase_portrait`, return PNG images
(and can optionally save them to a `.png` path).

## Adding tools

Push an `MCPTool` onto `DynamicaMCP.TOOLS` (see `src/DynamicaMCP.jl`). The server talks to the
client over stdout, so tools must not `print`/`println`. Log with `@info`/`@warn`, which go to stderr.
