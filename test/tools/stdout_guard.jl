# Every handler runs under guard_stdout (dynamica_tool), because stdout carries the MCP messages.
# Here a stand-in for the server's stdout is a file: descriptor 1 and `stdout` point at it, the
# "transport" holds its own stream on it (as the real transport holds Julia's duplicate of
# descriptor 1), and a TextDisplay on it sits at the bottom of the display stack (as in a
# non-interactive process). Only what the transport writes may reach the file.

# a tool that writes to stdout in every way solvers do, and talks over the transport meanwhile
function _guard_noisy_tool(transport; fail = false, pause = 0.0)
    DynamicaMCP.dynamica_tool(name = "noisy", description = "test", properties = Dict{String, Any}(), required = String[],
        handler = function (args)
            println("println from a handler")
            printstyled("printstyled, as BifurcationKit reports a failed Newton\n"; color = :red)
            display([1.5, 2.5])                                       # BifurcationKit shows residuals this way
            ccall(:write, Cssize_t, (Cint, Ptr{UInt8}, Csize_t), 1, "descriptor 1\n", 13)   # a C library
            ccall(:puts, Cint, (Cstring,), "buffered C stdio")
            sleep(pause)                                              # lets another call overlap
            write(transport, "reply while the handler runs\n")       # e.g. a log notification
            flush(transport)
            fail && error("handler failed after printing")
            return Dict{String, Any}("ok" => true)
        end)
end

# Run `f(transport)` with the stand-in stdout; returns (result, what reached the stand-in, log records).
function _guard_session(f)
    mktemp() do path, io
        disp = TextDisplay(io)
        logs, result = Test.collect_test_logs() do
            redirect_stdout(io) do
                pushdisplay(disp)
                try
                    f(io)
                finally
                    popdisplay(disp)
                end
            end
        end
        close(io)
        return result, read(path, String), logs
    end
end

@testset "stdout guard" begin
    ndisp = length(Base.Multimedia.displays)

    r, out, logs = _guard_session() do transport
        res = _guard_noisy_tool(transport).handler(Dict{String, Any}())
        write(transport, "reply after the handler\n")
        res
    end
    @test r == Dict("ok" => true)
    @test out == "reply while the handler runs\nreply after the handler\n"
    w = only(filter(l -> l.level == Base.CoreLogging.Warn, logs))
    @test occursin("tool noisy: suppressed", w.message)
    for s in ("println from a handler", "printstyled", "2-element", "1.5", "descriptor 1", "buffered C stdio")
        @test occursin(s, w.kwargs[:printed])
    end
    @test length(Base.Multimedia.displays) == ndisp

    # a handler that prints and then throws: an error result, and stdout is restored all the same
    r, out, logs = _guard_session() do transport
        _guard_noisy_tool(transport; fail = true).handler(Dict{String, Any}())
    end
    @test r isa DynamicaMCP.CallToolResult && r.is_error
    @test out == "reply while the handler runs\n"
    @test any(l -> occursin("suppressed", l.message), logs)

    # overlapping calls (tool calls can run as background tasks) share one capture
    r, out, logs = _guard_session() do transport
        t = _guard_noisy_tool(transport; pause = 0.3)
        a = Threads.@spawn t.handler(Dict{String, Any}())
        sleep(0.1)
        b = t.handler(Dict{String, Any}())
        (fetch(a), b, stdout === transport)
    end
    @test r == (Dict("ok" => true), Dict("ok" => true), true)    # the stand-in is back in place
    @test out == "reply while the handler runs\n"^2
    @test count(l -> occursin("suppressed", l.message), logs) == 1
    @test DynamicaMCP._GUARD_DEPTH[] == 0 && DynamicaMCP._GUARD_STATE[] === nothing
    @test length(Base.Multimedia.displays) == ndisp

    # why the guard also replaces the display: redirecting stdout alone does not catch `display`
    _, out, _ = _guard_session(_ -> DynamicaMCP.capture_stdout(() -> display([1.5])))
    @test occursin("1.5", out)

    # the real tools are wrapped too
    r, printed = DynamicaMCP.capture_stdout(() -> call("equilibria", Dict{String, Any}("model" => CUBIC)))
    @test r["count"] == 3 && isempty(printed)
end
