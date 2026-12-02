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

## Adding tools

Push an `MCPTool` onto `DynamicaMCP.TOOLS` (see `src/DynamicaMCP.jl`). The server talks to the
client over stdout, so tools must not `print`/`println`. Log with `@info`/`@warn`, which go to stderr.
