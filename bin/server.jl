# Entry point for MCP clients:
#   julia --threads=auto --project=<path to DynamicaMCP.jl> <path to DynamicaMCP.jl>/bin/server.jl
# (--threads=auto: the region census of chart_regions/parameter_chart runs on all threads.)
using DynamicaMCP
serve()
