# When does the correlation of the two beams prove that it is quantum? Normally ordered noise matrix of the two photocurrents in units of the shot noise,
# N = [e_k cov; cov e_−k]: classical light has N ≥ 0, so cov² > e_k e_−k is the proof, i.e. C > √(e_k e_−k/((1+e_k)(1+e_−k))). Losses multiply N by the efficiency and keep its sign.
# The pairs give a part independent of the probe power, the slow noise of the fluid and that of the pump laser a part proportional to it: there is a largest probe power.
include("nc_spot_scan.jl")
const DET = PinholePair(KP, QPIN; iris=IRIS); const RS = [1.01, 1.02, 1.045, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5]; const FS = [1.5e-3, 0.1, 0.3, 1.0, 2.0]
"""Parts of N at the interaction of nc_spot.jl: `pairs`, and per radiated photon/ps of the beam at k `slow` and `pump` (per unit of two-sided relative noise)."""
function parts(s, f; n_x=0.0, nonradiative=0.0, T=4.0)
    u = (T == 4.0 && n_x == 0 && nonradiative == 0) ? s : ProbedSpot(s.rs, s.ψ0, s.ω, (r, θ) -> profile(:flat, 50.0)(r) * cis(KP * r * cos(θ)); gr_ratio=1 / X02, n_x, nonradiative, bath=PhononBath(; T))
    o = spot_noise(u, DET; flux=1.0, f=f * 1e9); d = Diagonal(1 ./ sqrt.(o.I)); y = d * (o.T_pump .* o.I)
    (; pairs=d * (o.pairs - Diagonal(o.I)) * d, slow=d * o.slow * d, pump=y * y', ratio=o.I[1] / o.I[2])
end
normal(p, F; S=0.16, rin=0.0) = p.pairs .+ S * F .* p.slow .+ DDN._two_sided(rin, 0.0) * F .* p.pump
proof(N) = N[1, 2]^2 > N[1, 1] * N[2, 2]
squeeze(N, η) = 10log10(1 + η * eigmin(Symmetric(N)))               # lowest noise of a weighted difference of the photocurrents, dB
Cof(N, η; floor=0.0) = η * N[1, 2] / sqrt((1 + η * N[1, 1]) * (1 + η * N[2, 2] + floor))
Ccl(N, η; floor=0.0) = (a = η * N[1, 1]; b = η * N[2, 2] + floor; sqrt(a * b / ((1 + a) * (1 + b))))
"""Largest radiated flux at k (photons/ps) for which the correlation proves to be quantum."""
function largest(p; kw...)
    proof(normal(p, 1e-3; kw...)) || return 0.0; lo, hi = 1e-3, 1e8; for _ in 1:80; m = sqrt(lo * hi); proof(normal(p, m; kw...)) ? (lo = m) : (hi = m); end; lo
end
uW(F, η) = F * η / photons_per_ps(1e-3)
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); out = Dict{Any,Any}()
    for β in (1.84, 0.49, 3.2)
        Ps, st = branch(; β); S0 = Dict(r => (i = argmin(abs.(Ps .- r * Ps[end])); probed(Ps[i], st[i]; β)) for r in RS); println("\nβ = $β")
        sets = β == 1.84 ? [(; T=4.0), (; T=2.0), (; T=0.3), (; T=4.0, n_x=0.1, nonradiative=0.1)] : [(; T=4.0)]
        for kw in sets, r in RS, f in (kw == (; T=4.0) ? FS : FS[1:1]); out[(β, kw, r, f)] = parts(S0[r], f; kw...); end
        for kw in sets
            println(kw, "\n  P/P_TP: pairs e_k e_-k cov | slow at 100 photons/ps | largest radiated power at k (µW), g × 0.16: no laser noise, −155, −150, −145 dB/Hz | g nominal | ratio")
            for r in RS
                p = out[(β, kw, r, FS[1])]; n = 16 .* p.slow
                @printf("  %.3f: %.2f %.2f %.2f | %.2f %.2f %.2f | %s | %.1f | %.1f\n", r, p.pairs[1, 1], p.pairs[2, 2], p.pairs[1, 2], n[1, 1], n[2, 2], n[1, 2],
                    join([@sprintf("%.1f", uW(largest(p; rin), 1.0)) for rin in (0.0, from_dB(-155), from_dB(-150), from_dB(-145))], " "), uW(largest(p; S=1.0), 1.0), p.ratio)
            end
        end
        println("largest radiated power (µW) against the analysis frequency ", FS, " GHz"); for r in RS; println("  ", r, ": ", join([@sprintf("%8.1f", uW(largest(out[(β, (; T=4.0), r, f)]), 1.0)) for f in FS])); end
    end
    serialize(joinpath(get(ENV, "NC_CACHE", tempdir()), "predict.jls"), out)
end
