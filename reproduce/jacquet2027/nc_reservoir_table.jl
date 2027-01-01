# Tables of nc_reservoir_run.jl: photon numbers with and without probe, correlation, noise of the intensities and entanglement, the effects of the reservoir added one by one,
# then for other reservoirs; at equal distance from the turning point, and at equal pump power.
include("nc_wedge_table.jl")
rfile(β, lt, gr, k, u) = (f = joinpath(u < 0.1 ? cachedir("reservoir") : joinpath(ENV["NC_CACHE"], "reservoir"), "$(β)_$(lt)_$(gr)_$(k)_$u.jls"); isfile(f) ? deserialize(f) : Any[])
const PREF = last(rfile(1.84, 436.0, 1.33, 0.2, 0.01)).Pabs / 1.01
const SETS = ((0.0, 436.0, 1.33), (0.49, 436.0, 1.33), (1.84, 436.0, 1.33), (3.2, 436.0, 1.33), (1.84, 100.0, 1.33), (1.84, 1500.0, 1.33), (1.84, 436.0, 0.67), (1.84, 436.0, 2.67))
const LAB = ("shift only", "+ loss", "+ response", "+ noise")
if abspath(PROGRAM_FILE) == @__FILE__
    for k in (0.2, 0.5)
        println("\n== effects one by one, β 1.84, k = $k, no probe: r | n_k, n_−k | E_N (all) | E_N (front)"); for q in rfile(1.84, 436.0, 1.33, k, 0.01)
            println(@sprintf("  %.3f ", q.r), join([@sprintf("%s: %.3f %.3f | %.3f | %.3f", l, s.field.n..., en(s.field.σ), en(s.field.σ, FRONT * QE; D=DLO)) for (l, s) in zip(LAB, q.steps)], "   ")); end
        println("\n== effects one by one, β 1.84, k = $k, probe 16 µW, 1.5 MHz: r | e_k, e_−k, cov | λ (dB)"); for q in rfile(1.84, 436.0, 1.33, k, 16.0)
            println(@sprintf("  %.3f ", q.r), join([@sprintf("%s: %.2f %.2f %.2f | %.3f (%.2f)", l, s.int.N[1][1, 1], s.int.N[1][2, 2], s.int.N[1][1, 2], λmin(s.int.N[1]), dB(λmin(s.int.N[1]))) for (l, s) in zip(LAB, q.steps)], "   ")); end
        println("\n== reservoirs, k = $k, no probe: n_k, n_−k, E_N (all), E_N (front), gain; pump absorbed over that of β 1.84 at the turning point")
        for s in SETS; T = rfile(s..., k, 0.01); T16 = rfile(s..., k, 16.0); println("β $(s[1]), $(s[2]) ps, g_r/g $(s[3])")
            for (i, q) in enumerate(T); f = q.steps[end].field; N = i <= length(T16) ? T16[i].steps[end].int.N[1] : fill(NaN, 2, 2); c = N[1, 2] / sqrt((1 + N[1, 1]) * (1 + N[2, 2]))
                println(@sprintf("  %.3f  P %.2f  %.3f %.3f  %.3f %.3f  shift %.3f | probe: %.2f %.2f %.2f  C %.2f  λ %.3f | T 0.3/2 K %.3f %.3f; loss 0.1: n_x 0 / 0.1 / 0.3 %.3f %.3f %.3f", q.r, q.Pabs / PREF, f.n..., en(f.σ), en(f.σ, FRONT * QE; D=DLO), q.shift, N[1, 1], N[2, 2], N[1, 2], c, isnan(N[1]) ? NaN : λmin(N), [en(o.σ) for o in q.others]...)); end; end
    end
end
