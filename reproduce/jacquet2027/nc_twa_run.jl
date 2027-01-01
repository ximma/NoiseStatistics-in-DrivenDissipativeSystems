# Trajectories of nc_twa.jl for the first, second and fourth points of the measurement, with the parameters of nc_spot_figure.jl (β = 1.84, interaction × 0.16, first
# point at 1.045 times the power of the turning point), detected with efficiency 1. Probe: weak (50 photons/ps, linear theory expected) or that of the fit (detected power/0.07).
# One and two probes (along x and y). Control: no fluid. One file per trajectory in NC_CACHE/twa; finished files are skipped.
include("nc_twa.jl")
const RJ = 1.045; const ETA = 0.07; const SG = 0.16; const XP = [(KP, 0.0, 1), (-KP, 0.0, -1)]; const YP = [(0.0, KP, 1), (0.0, -KP, -1)]
const CASES = [(; i, kind, probes) for (i, kind, probes) in ((1, :strong, 1), (1, :weak, 1), (2, :strong, 1), (2, :weak, 1), (4, :strong, 1), (4, :weak, 1), (1, :strong, 2), (2, :strong, 2))]
"""Radial state, linear response and amplitude of the probe of case `c`."""
function prepare(Ps, st, c; β=1.84)
    i = argmin(abs.(Ps .- RJ * DATA.P[c.i] / DATA.P[1] * Ps[end])); s = probed(Ps[i], st[i]; β, T=nothing)
    F1 = DDN._γrad(s) * sum(abs2, DDN._pinhole_matrix(DET, s.rs.grid, s.nθ, 1) * vec(s.f[1])); F = c.kind === :weak ? 50.0 : photons_per_ps(detected_power()[1][c.i]) / ETA
    (; P=Ps[i], s, F, A=sqrt(F / F1), start=cartesian(st[i], s.rs; S=SG))
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); FFTW.set_num_threads(1); dir = mkpath(joinpath(ENV["NC_CACHE"], "twa")); NT = parse(Int, get(ENV, "NC_TRAJ", "4")); T = 1.0e6
    Ps, st = branch(; β=1.84); pre = [prepare(Ps, st, c) for c in CASES]; jobs = [(k, n) for n in 1:NT for k in 0:length(CASES)]
    Threads.@threads :dynamic for (k, n) in jobs
        file = joinpath(dir, "case$(k)_$(n).jls"); isfile(file) && continue; k == 0 && n > 1 && continue
        if k == 0                                            # probe alone
            q = pre[2]; ψ, nr = q.start; x = trajectory(zero(ψ), zero(nr), 1e-9; t=0.4T, ω=q.s.ω, probes=[(KP, 0.0, q.A)], det=XP, S=SG, seed=7)
        else
            q = pre[k]; two = CASES[k].probes == 2; probes = two ? [(KP, 0.0, q.A), (0.0, KP, q.A)] : [(KP, 0.0, q.A)]; det = two ? [XP; YP] : XP
            a = trajectory(q.start..., q.P; t=3.0e4, ω=q.s.ω, probes, det, S=SG, seed=1000k + 100n)
            x = trajectory(a.ψ, a.nr, q.P; t=T, ω=q.s.ω, probes, det, S=SG, seed=1000k + n)
        end
        serialize(file, (; k, n, case=k == 0 ? nothing : CASES[k], x.counts, x.all, x.dt)); sp = spectra(x.counts, x.dt); I = sp.I; b = 2:6; m = [mean(sp.S[b, u, v]) / sqrt(I[u] * I[v]) for u in 1:2, v in 1:2]
        @printf("case %d traj %d: I %.0f %.0f inner %.0f | excess %.2f %.2f cov %.2f (f ≤ %.2f GHz)\n", k, n, I[1], I[2], I[end], m[1, 1] - 1, m[2, 2] - 1, m[1, 2], sp.f[6]); flush(stdout)
    end
end
