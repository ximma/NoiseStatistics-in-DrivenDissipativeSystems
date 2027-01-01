# Uniform fluid: excess noises, covariance and C against the pump power, per bath; transfer of the laser noise.
include("nc_common.jl")
Pk, Pm = detected_power()
println("detected power (µW): ", round.(1e3 .* Pk; digits=1), "  ", round.(1e3 .* Pm; digits=2), "   ratio ", round.(Pk ./ Pm; digits=1))
println("covariance/√(I1 I2) measured: ", round.(covariance(); digits=3))
for PW in (0.003, 0.03), β in (0.49, 1.84, 3.2)
    xt, Pt = turning(; β)
    @printf("\ndetected probe %.0f µW, β = %.2f: turning point x = %.4f\n P/Pt    x     ω(GHz) ratio a1²/a0² | vac: exc_k exc_-k cov C | all 4 K: exc exc cov C | + I² part | T_pump k,-k | T_probe k,-k\n", 1e3PW, β, xt)
    for (i, r) in enumerate((1.001, 1.01, 1.05, 1.155, 1.302, 1.437, 1.557, 1.656))
        x = x_of_power(r; β); p, gn = fluid(x; β); η = 0.25
        st = try; state_for_flux(p, gn, photons_per_ps(PW), η); catch; @printf("%.3f  no state on the higher branch with this probe\n", r); continue; end; sw = ProbedState(p, gn, 1e-3)
        p0, _ = fluid(x; β, T=nothing, lifetime=1e9)
        s0 = beam_statistics(beam_noise(ProbedState(p0, gn, 1e-3), η)); s = beam_statistics(beam_noise(st, η)); sl = beam_statistics(beam_noise(sw, η))
        T = real(beam_transfer(st, :pump)); U = real(beam_transfer(st, :probe)); b = beam_noise(st, η)
        @printf("%.3f  %.3f  %5.1f  %5.1f  %.3f %s| %.2f %.2f %.2f %.2f | %.2f %.2f %.2f %.2f | %.2f %.2f | %.2f %.2f | %.2f %.2f\n", r, x, p.ω / 2π * 1e3, b.I[1] / b.I[2],
            abs2(st.a[p.H+2] / st.a[p.H+1]), st.stable ? "" : "UNSTABLE ", s0.excess..., s0.covariance, s0.C, s.excess..., s.covariance, s.C, (s.excess .- sl.excess)..., T..., U...)
    end
end
