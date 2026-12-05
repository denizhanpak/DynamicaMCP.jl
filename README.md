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
claude mcp add -s user dynamica -- julia --threads=auto --project=$PWD $PWD/bin/server.jl
```

`--threads=auto` lets the region census (`chart_regions`, and the regions drawn by
`parameter_chart`) run its grid points in parallel; on one thread it is about 3× slower.

## Tools

Six analysis tools return JSON:

- `equilibria`: all equilibria in the state box, with stability and eigenvalues;
- `equilibrium_branches`: one-parameter continuation of equilibria, with fold, Hopf and branch points;
- `limit_cycle`: a limit cycle (period, Floquet multipliers), optionally followed in a parameter, with
  the kind and location of the branch's ends (Hopf, homoclinic, heteroclinic, SNIC);
- `bifurcation_curves`: fold and Hopf curves in a two-parameter plane, with codim-2 points (both
  parameter orders give the same curves);
- `chart_regions`: the regions of a two-parameter plane labelled by the attractors they contain;
- `cycle_end_curves`: the homoclinic, heteroclinic and SNIC curves on which limit cycles end
  (by default from one sweep following each parameter).

Three plotting tools return a PNG image plus a JSON summary (and can also save the image to a
`.png` path):

- `flow_plot`: trajectories through a lattice of initial conditions;
- `phase_portrait`: the attractors, equilibria, nullclines and saddle manifolds in phase space;
- `parameter_chart`: the whole two-parameter chart: fold/Hopf curves, cycle-end curves and regions.

Numbers in the JSON outputs are rounded to 10 significant digits (fewer for timings, fractions and
error estimates), and values below 1e-10 of their state's or parameter's range are reported as 0, so
floating-point noise such as `0.30000000000000004` or `4e-17` does not show; 10 digits keep values
that a client passes back to another tool exact enough.

## Tutorial

[docs/tutorial.md](docs/tutorial.md) walks through a session with an assistant on a 1D cubic, a
2D competitive Lotka–Volterra system and a 3-neuron CTRNN, and then draws whole parameter charts
with `parameter_chart`, first on a planar model whose chart is known in closed form.

## Adding tools

Push an `MCPTool` onto `DynamicaMCP.TOOLS` (see `src/DynamicaMCP.jl`), preferably built with
`dynamica_tool` (`src/model_spec.jl`). The server talks to the client over stdout, so nothing
else may be written there: `dynamica_tool` runs every handler with stdout and `display` output
captured (solvers such as BifurcationKit print), and reports anything captured with `@warn`.
Log with `@info`/`@warn`, which go to stderr or to the client as log notifications.
