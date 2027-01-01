# Covariance matrix of the fields of the beams at ±k (homodyne detection, src/probed_planar.jl, planar_quadratures) along the loop and against the probe wavevector: without probe
# (`vac`: local oscillators in the shape of the beams of a weak probe), with probes of flux u (µW, u = S·F; `probe`), on the lower branch (`low`). One file per path in NC_CACHE/field.
include("nc_study_run.jl")
"""Plane `p` with other baths or effects of the reservoir: same stationary state."""
rebath(p; T=p.bath === nothing ? nothing : p.bath.T, n_x=p.n_x, nonradiative=p.nonradiative, reservoir=p.reservoir) = ProbedPlane((f === :bath ? (T === nothing ? nothing : PhononBath(; T)) : f === :n_x ? n_x : f === :nonradiative ? nonradiative : f === :reservoir ? reservoir : getfield(p, f) for f in fieldnames(ProbedPlane))...)
function fields(s; probe=true, variants=((; T=2.0), (; T=0.3), (; n_x=0.1, nonradiative=0.1)), f=1.5e6)
    b = probe ? s.a : [h == 0 ? s.a[h+s.p.H+1] : zero(s.a[1]) for h in -s.p.H:s.p.H]; det, shape = OPEN ? (pins(s.p; q=Inf), gaussian_lo(s.p; d=lo_shift(s.k))) : (pins(s.p), s.a)
    q(p) = planar_quadratures(p, b, s.ω, det; shape, f); o = q(s.p)
    (; s.P, s.k, s.u, ω=s.ω / 2π * 1e3, o..., others=[(; v, q(rebath(s.p; v...)).σ) for v in variants], share=share(s), i21=planar_flux(s.p, pins(s.p), s.a, -1) / planar_flux(s.p, pins(s.p), s.a, 1))
end
function fpath(rs, k, u, Pj, start; fresh=false, probe=true, H=2, variants=(), kw...)
    out = Any[]; prev = nothing
    for r in rs
        s = prev === nothing || fresh ? tuned(r * Pj, k, u; a0=start(r * Pj), H, kw...) : tuned(r * Pj, k, u; prev, H, kw...); s === nothing && (prev === nothing || fresh ? continue : break)
        push!(out, (; r, fields(s; probe, variants)...)); prev = s
    end; out
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); dir = mkpath(cachedir("field")); jobs = Any[]; allv = ((; T=2.0), (; T=0.3), (; n_x=0.1, nonradiative=0.1))
    R = [3.0, 2.5, 2.0, 1.75, 1.5, 1.35, 1.2, 1.1, 1.07, 1.045, 1.03, 1.02, 1.01, 1.0]
    for β in (1.84, 0.49, 3.2)
        string(β) in ARGS || continue; Ps, st = branch(; β); Pj = Ps[end]; up(P) = st[argmin(abs.(Ps .- P))]; println("β $β, higher branch from ", Ps[1] / Pj)
        for k in (β == 1.84 ? KSET : [0.2, 0.5]); push!(jobs, ("vac_$(β)_$k", () -> fpath(R, k, 0.01, Pj, up; β, probe=false, H=1, variants=k in (0.2, 0.5) ? allv : ()))); end
        β == 1.84 || continue
        for k in (OPEN ? (0.2,) : (0.2, 0.5)), u in (1.6, 16.0, 48.0); push!(jobs, ("probe_$(β)_$(k)_$u", () -> fpath(R[3:end], k, u, Pj, up; β))); end
        s0 = spot(0.2; β); φ0, _, _ = DDN._radnewton(s0, fill(1e-3 + 0im, s0.grid.N), 1.0; tol=1e-11, maxiter=60, verbose=false); PL = 0.2 .* 1.01 .^ (0:300); lo = follow(PL, φ0; β); down(P) = lo[argmin(abs.(PL[1:length(lo)] .- P))]; rup = PL[length(lo)] / Pj
        for k in KSET; push!(jobs, ("low_$(β)_$k", () -> fpath([0.25, 0.5, 0.7, 0.85, 0.93, 0.97, 0.99, 1.0] .* rup, k, 0.01, Pj, down; β, probe=false, H=1, fresh=true))); end
    end
    Threads.@threads :greedy for (name, f) in jobs
        file = joinpath(dir, name * ".jls"); isfile(file) && continue; t = @elapsed r = try f() catch e; println(name, ": ", sprint(showerror, e)[1:min(end, 300)]); continue end
        serialize(file, r); GC.gc(false); println(name, ": ", length(r), " states in ", round(Int, t), " s", isempty(r) ? "" : @sprintf(", at r = %.3f: squeezing %.2f dB, E_N %.2f", r[1].r, 10log10(beam_squeezing(r[1].σ)), beam_negativity(r[1].σ))); flush(stdout)
    end
end
