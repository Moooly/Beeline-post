# Precompile workload for the PIDC system image.
#
# PackageCompiler traces the calls made here and bakes the resulting compiled
# machine code into the system image, so that `julia --sysimage` no longer
# JIT-compiles NetworkInference / LightGraphs on every container start. This
# mirrors the exact call path in runPIDC.jl (get_nodes -> InferredNetwork with
# PIDCNetworkInference -> write_network_file) on a tiny synthetic dataset.
#
# It only affects startup latency; algorithm results are unaffected.

using NetworkInference
using LightGraphs

function _precompile_pidc()
    tmp_in = tempname() * ".txt"
    open(tmp_in, "w") do io
        ncells = 30
        println(io, "gene\t" * join(["c$(j)" for j in 1:ncells], "\t"))
        for g in 1:5
            vals = [string(round(sin(0.3 * g * j) + 0.05 * j, digits = 4)) for j in 1:ncells]
            println(io, "g$(g)\t" * join(vals, "\t"))
        end
    end

    genes = get_nodes(tmp_in)
    network = InferredNetwork(PIDCNetworkInference(), genes)
    tmp_out = tempname() * ".txt"
    write_network_file(tmp_out, network)

    rm(tmp_in; force = true)
    rm(tmp_out; force = true)
    return nothing
end

try
    _precompile_pidc()
catch err
    # A failure here must not abort the image build; PackageCompiler still bakes
    # in whatever methods were compiled before the error.
    @warn "PIDC precompile workload did not complete; sysimage will still build" err
end
