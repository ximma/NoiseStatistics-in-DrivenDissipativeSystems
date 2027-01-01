# Which parameters of the uniform fluid account for the six points of Figs. 6.10(c) and 6.11(b)? Grid over the position of the
# turning point, the efficiency and the interaction; laser noise and uncorrelated excess noises u_k, u_−k optional.
include("nc_common.jl")
const Pk, _ = detected_power(); const COV = covariance(); const EK, EM = DATA.excess_k, DATA.excess_mk
const σc = 0.1 .* COV .+ 0.03; const σk = 0.1 .* EK .+ 0.1; const σm = 0.1 .* EM .+ 0.15
"""Excess noises and covariance at the six points: turning point at P = 2.222/r0, interaction G × gs, pump noise `rin` (1/Hz)."""
function model(r0, η, gs; β, T=4.0, rin=0.0, probe_rin=0.0, baths=(:ports, :reservoir, :phonons), kw...)
    out = zeros(6, 3)
    for i in 1:6
        x = x_of_power(r0 * DATA.P[i] / DATA.P[1]; β); p, gn = fluid(x; β, T, area=AREA / gs, H=2, kw...)
        st = state_for_flux(p, gn, photons_per_ps(Pk[i]), η); st.stable || error("unstable")
        s = beam_statistics(beam_noise(st, η; baths, lasers=LaserNoise(pump_intensity=rin, probe_intensity=probe_rin)))
        out[i, :] .= (s.excess..., s.covariance)
    end
    out
end
# χ² of the covariance, and of the three quantities with constant uncorrelated noises on the two beams (≥ 0)
function chi2(o)
    u(d, m, σ) = max(0.0, sum((d .- m) ./ σ .^ 2) / sum(1 ./ σ .^ 2)); uk, um = u(EK, o[:, 1], σk), u(EM, o[:, 2], σm)
    c = sum(abs2, (o[:, 3] .- COV) ./ σc)
    (c, c + sum(abs2, (o[:, 1] .+ uk .- EK) ./ σk) + sum(abs2, (o[:, 2] .+ um .- EM) ./ σm), uk, um)
end
if abspath(PROGRAM_FILE) == @__FILE__
    show_model(o) = for (n, j) in (("excess k", 1), ("excess −k", 2), ("covariance", 3)); println("      ", rpad(n, 11), join([@sprintf("%6.2f", v) for v in o[:, j]])); end
    println("measured"); show_model([EK EM COV])
    for β in (0.49, 1.84, 3.2), rin in (0.0, from_dB(-145), from_dB(-135), from_dB(-125))
        grid = vec([(r0, η, gs) for r0 in 1 .+ 10 .^ range(-3.0, -0.4, 14), η in (0.01, 0.02, 0.05, 0.1, 0.2, 0.4), gs in (0.03, 0.1, 0.3, 1.0, 3.0)])
        res = Vector{Any}(nothing, length(grid))
        Threads.@threads for i in eachindex(grid)
            res[i] = try; o = model(grid[i]...; β, rin); (chi2(o), grid[i], o); catch; nothing; end
        end
        ok = filter(!isnothing, res); isempty(ok) && continue
        b = argmin(r -> r[1][2], ok); c = argmin(r -> r[1][1], ok)
        @printf("\nβ = %.2f, pump RIN %.0f dB/Hz: %d of %d points on the higher branch\n", β, 10log10(rin), length(ok), length(grid))
        @printf("  all: χ² %.0f (covariance %.0f), r0 = %.4f η = %.2f g×%.2f, u_k = %.2f u_−k = %.2f\n", b[1][2], b[1][1], b[2]..., b[1][3], b[1][4]); show_model(b[3])
        @printf("  covariance only: χ² %.0f, r0 = %.4f η = %.2f g×%.2f\n", c[1][1], c[2]...)
    end
end
