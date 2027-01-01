# States of the study: paths of decreasing pump power on the higher branch, increasing on the lower one, each with a fixed probe wavevector k and flux u (µW, u = S·F). One file per
# path in NC_CACHE/study; finished paths are skipped. Arguments: `fit` (states at the six powers and detected fluxes of the measurement, u = v·P_k with v = S/η), `maps`, or both.
include("nc_study.jl")
const KSET = [0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.05]; const VS = [0.7, 1.2, 2.0, 3.0, 4.5]
"""Summaries along the powers `rs` (units of the power of the turning point `Pj` of the fluid without probe), then by steps of `fine` as long as the branch exists. `fresh`: each power
of `rs` starts from the fluid without probe (lower branch, where the light follows the pump and a step in power would look like the turning point)."""
function path(rs, k, u, Pj, start; fine=nothing, fresh=false, stop=0.6, fs=(1.5e-3, 1.0), φs=(90,), kw...)
    out = Any[]; prev = nothing; rs = collect(Float64, rs); i = 1
    while true
        r = i <= length(rs) ? rs[i] : fine === nothing ? break : out[end].r * fine; (r < stop || r > 2.2) && break
        s = prev === nothing || fresh && i <= length(rs) ? tuned(r * Pj, k, u; a0=start(r * Pj), kw...) : tuned(r * Pj, k, u; prev, kw...)
        s === nothing && (prev === nothing ? (i += 1; i > length(rs) && break; continue) : break); push!(out, (; r, summary(s; fs, φs)...)); prev = s; i += 1
    end
    out
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); dir = mkpath(joinpath(ENV["NC_CACHE"], "study")); jobs = Any[]
    for what in ARGS
        β = occursin("049", what) ? 0.49 : occursin("32", what) ? 3.2 : 1.84; Ps, st = branch(; β); Pj = Ps[end]; up(P) = st[argmin(abs.(Ps .- P))]
        if startswith(what, "fit")
            for v in VS, i in 1:6; x = DATA.P[i] / DATA.P[1]; rs = i == 1 ? [1.15, 1.11, 1.08, 1.06, 1.045, 1.03, 1.02, 1.01, 1.0] : [1.15, 1.08, 1.03, 0.99, 0.95]; push!(jobs, ("fit_$(β)_$(v)_$i", () -> path(rs .* x, KP, v * detected_power()[1][i] * 1e3, Pj, up; β, fs=(1.5e-3,), fine=i == 1 ? 0.99 : nothing, stop=0.93))); end
        else
            R = [2.0, 1.75, 1.5, 1.35, 1.2, 1.1, 1.07, 1.045, 1.03, 1.02, 1.01, 1.0]; U = β == 1.84 ? [0.16, 1.6, 4.8, 16.0, 48.0, 160.0] : [1.6, 16.0, 48.0]
            for u in U; push!(jobs, ("up_$(β)_0.2_$u", () -> path(R, KP, u, Pj, up; β, fine=0.995))); end
            β == 1.84 || continue; s0 = spot(0.2; β); φ0, _, _ = DDN._radnewton(s0, fill(1e-3 + 0im, s0.grid.N), 1.0; tol=1e-11, maxiter=60, verbose=false)
            PL = 0.2 .* 1.01 .^ (0:300); lo = follow(PL, φ0; β); down(P) = lo[argmin(abs.(PL[1:length(lo)] .- P))]; rup = PL[length(lo)] / Pj; println("lower branch up to ", rup); serialize(joinpath(dir, "lower.jls"), rup)
            for k in KSET, u in (1.6, 16.0, 48.0); k == KP || push!(jobs, ("up_$(β)_$(k)_$u", () -> path([1.5, 1.2, 1.1, 1.045, 1.02, 1.01, 1.0], k, u, Pj, up; β, fine=0.995))); end
            for k in KSET, u in (0.16, 1.6, 8.0); push!(jobs, ("low_$(β)_$(k)_$u", () -> path([0.25, 0.5, 0.7, 0.85, 0.93, 0.97, 0.99] .* rup, k, u, Pj, down; β, fine=1.004, stop=0.2, fresh=true))); end
        end
    end
    println(length(jobs), " paths"); flush(stdout)
    Threads.@threads :greedy for (name, f) in jobs
        file = joinpath(dir, name * ".jls"); isfile(file) && continue; t = @elapsed r = try f() catch e; println(name, ": ", sprint(showerror, e)[1:min(end, 200)]); continue end
        serialize(file, r); GC.gc(false); println(name, ": ", length(r), " states in ", round(Int, t), " s, r from ", isempty(r) ? "-" : "$(round(r[1].r, digits=3)) to $(round(r[end].r, digits=3))"); flush(stdout)
    end
end
