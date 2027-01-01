# Figure: measured excess noises and covariance (Figs. 6.10c, 6.11b) and the uniform fluid.
include("nc_common.jl")
using CairoMakie
const β = 1.84; const IN = photons_per_ps(0.03) / 0.2                   # radiated flux of the beam at +k, all mirrors
rs = 1 .+ 10 .^ range(-2.5, -0.15, 60)
function curve(η; rin=0.0)
    o = map(rs) do r
        p, gn = fluid(x_of_power(r; β); β)
        try; s = beam_statistics(beam_noise(state_for_flux(p, gn, η * IN, η), η; lasers=LaserNoise(pump_intensity=rin))); (s.excess..., s.covariance); catch; (NaN, NaN, NaN); end
    end
    [getindex.(o, i) for i in 1:3]
end
cs = [(curve(0.2), :black, :solid), (curve(0.03), "#2a78d6", :solid), (curve(0.2; rin=from_dB(-135)), :gray55, :dash)]
fig = Figure(size=(900, 320), fontsize=13)
for (i, (d, lab)) in enumerate(((DATA.excess_k, "excess noise, beam at k"), (DATA.excess_mk, "excess noise, beam at −k"), (covariance(), "covariance of the two beams")))
    ax = Axis(fig[1, i]; yscale=log10, xlabel="pump power / power at the turning point", ylabel=lab, limits=(0.98, 1.72, 0.015, 20), xgridvisible=false, ygridvisible=false,
        yticks=([0.1, 1, 10], ["0.1", "1", "10"]))
    for (c, col, st) in cs; lines!(ax, rs, c[i]; color=col, linestyle=st, linewidth=2); end
    scatter!(ax, DATA.P ./ DATA.P[1], d; color="#e34948", markersize=10, strokecolor=:white, strokewidth=1)
    text!(ax, 0.97, 0.97; text="($('a' + i - 1))", space=:relative, align=(:right, :top))
    if i == 3
        text!(ax, 1.70, cs[1][1][3][end] * 0.92; text="detected fraction 0.2", align=(:right, :top), fontsize=11)
        text!(ax, 1.70, 0.030; text="detected fraction 0.03", align=(:right, :top), fontsize=11, color="#1c5cab")
        text!(ax, 1.22, 1.5; text="with a pump at −135 dB/Hz", align=(:left, :bottom), fontsize=11, color=:gray40)
    end
end
mkpath(joinpath(@__DIR__, "..", "..", "docs", "figures")); f = joinpath(@__DIR__, "..", "..", "docs", "figures", "noise_correlations_uniform")
save(f * ".png", fig; px_per_unit=2); save(f * ".pdf", fig)
