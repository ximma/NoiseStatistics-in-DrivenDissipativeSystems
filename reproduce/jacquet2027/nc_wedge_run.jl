# Effect of the wedge of the cavity (linear potential E′·x or E′·y, 0.04 µeV/µm in the thesis) on the beams at ±k of the spot: position of the turning point, noise of the intensities,
# entanglement. The probe goes along x; the potential rises along the probe (`along`), against it (`against`), or across it (`across`, full plane). One file per path in NC_CACHE/wedge.
include("nc_field_run.jl")
const GE = 2π / 4.1357e-3 * 1e-3 * 1e-3                                # µeV/µm → ps⁻¹/µm (E/ħ)
grid(N, L) = ((1:N) .- 0.5 .- N / 2) .* (L / N)
function wedge(w, dir; N=66, L=132.0)
    x = grid(N, L); dir === :across ? [w * GE * y for _ in x, y in x][:] : [(dir === :along ? 1 : -1) * w * GE * a for a in x, _ in x[N÷2+1:end]][:]
end
"""Path of decreasing power with the wedge switched on from the state without it; with the probe flux u (intensities) or a vanishing probe (fields)."""
function wpath(rs, fine, k, u, w, dir, Pj, up; N=66, kw...)
    V = wedge(w, dir; N); out = Any[]; prev = nothing; i = 1
    while true
        r = i <= length(rs) ? rs[i] : out[end].r * fine; r < 0.8 && break; H = u < 0.1 ? 1 : 2
        s = prev === nothing ? tuned(r * Pj, k, u; a0=up(r * Pj), H, N, V, even=dir !== :across, kw...) : tuned(r * Pj, k, u; prev, H, N, V, even=dir !== :across, kw...); s === nothing && break
        F = reshape(abs2.(s.a[s.p.H+1]), s.p.N, s.p.M); c = [sum(F .* [x for x in s.p.x, _ in s.p.y]) / sum(F), sum(F .* [y for _ in s.p.x, y in s.p.y]) / sum(F)]
        push!(out, (; r, w, dir, center=c, light=lightin(s.p, s.a), (u < 0.1 ? fields(s; probe=false, variants=()) : (; summary(s; φs=())..., fields(s; variants=())...))...)); prev = s; i += 1
    end; out
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); dir = mkpath(cachedir("wedge")); Ps, st = branch(; β=1.84); Pj = Ps[end]; up(P) = st[argmin(abs.(Ps .- P))]; jobs = Any[]; R = [2.0, 1.5, 1.2, 1.1, 1.045, 1.02, 1.01]
    for k in (0.2, 0.5), u in (0.01, 16.0), w in (0.0, 0.04, 0.1, 0.2, 0.4), d in (:along, :against); w == 0 && d === :against && continue; push!(jobs, ("$(d)_$(k)_$(u)_$w", () -> wpath(R, 0.995, k, u, w, d, Pj, up))); end
    for k in (0.2, 0.5), w in (0.0, 0.04, 0.2, 0.4); push!(jobs, ("across_$(k)_0.01_$w", () -> wpath(R, 0.995, k, 0.01, w, :across, Pj, up; N=54))); end
    for w in (0.0, 0.04, 0.2); push!(jobs, ("across_0.2_16.0_$w", () -> wpath(R, 0.995, 0.2, 16.0, w, :across, Pj, up; N=54))); end
    OPEN && filter!(j -> occursin(r"_0\.2_0\.01_(0\.0|0\.04|0\.2)$", j[1]), jobs)                                # fields at k = 0.2 only: the intensities do not depend on the local oscillators
    Threads.@threads :greedy for (name, f) in jobs
        file = joinpath(dir, name * ".jls"); isfile(file) && continue; t = @elapsed r = try f() catch e; println(name, ": ", sprint(showerror, e)[1:min(end, 300)]); continue end
        serialize(file, r); GC.gc(false); println(name, ": ", length(r), " states in ", round(Int, t), " s", isempty(r) ? "" : @sprintf(", last at %.3f, E_N at first %.3f", r[end].r, beam_negativity(r[1].σ))); flush(stdout)
    end
end
