# Figures: trajectories against the linear theory (twa_compare.jls) and the quantum criterion (predict.jls), both in NC_CACHE.
include("nc_predict.jl")
using CairoMakie
const red, blue, gr = "#e34948", "#2a78d6", :gray50; const DIR = joinpath(@__DIR__, "..", "..", "docs", "figures")
lab!(a, i; pos=(0.97, 0.97), align=(:right, :top)) = text!(a, pos...; text="($i)", space=:relative, align)
out(fig, name) = (save(joinpath(DIR, name * ".png"), fig; px_per_unit=2); save(joinpath(DIR, name * ".pdf"), fig))
res, _ = deserialize(joinpath(ENV["NC_CACHE"], "twa_compare.jls"))
fig = Figure(size=(980, 560), fontsize=13); letters = ["a" "b" "c"; "d" "e" "f"]
for (col, pt) in enumerate((1, 2, 4)), row in 1:2
    a = Axis(fig[row, col]; xscale=log10, yscale=log10, limits=(0.018, 2.4, 0.9, 110), xticks=([0.03, 0.1, 0.3, 1], ["0.03", "0.1", "0.3", "1"]), yticks=([1, 10, 100], ["1", "10", "100"]), xgridvisible=false, ygridvisible=false, ylabelsize=12,
        xlabel=row == 2 ? "analysis frequency (GHz)" : "", ylabel=col > 1 ? "" : row == 1 ? "excess noise, beam at k" : "covariance of the two beams", title=row == 1 ? "point $pt: $(round(1.045 * DATA.P[pt] / DATA.P[1], digits=2)) × power of the turning point" : "", titlefont=:regular, titlesize=13)
    for (kind, c) in ((:strong, :black), (:weak, blue))
        j = findfirst(r -> r.c.i == pt && r.c.kind === kind && r.c.probes == 1, res); j === nothing && continue; r = res[j]; q = row == 1 ? 1 : 3
        kind === :strong && lines!(a, r.fc, getindex.(r.cbare, q); color=c, linestyle=:dash); lines!(a, r.fc, getindex.(r.cdressed, q); color=c, linewidth=2)
        y = [row == 1 ? M[1, 1] - 1 : M[1, 2] for M in r.sim.M]; e = [row == 1 ? E[1, 1] : E[1, 2] for E in r.sim.err]
        errorbars!(a, r.sim.f, y, min.(e, 0.8y), e; color=c); scatter!(a, r.sim.f, y; color=c, markersize=9, strokecolor=:white, strokewidth=1)
    end
    lab!(a, letters[row, col]); row == 1 && col == 1 && (text!(a, 0.2, 14; text="probe of the fit", fontsize=11); text!(a, 0.021, 1.15; text="weak probe", fontsize=11, color="#1c5cab"))
end
out(fig, "noise_correlations_twa")
P = deserialize(joinpath(ENV["NC_CACHE"], "predict.jls")); kw = (; T=4.0); get1(r, f=FS[1]; β=1.84) = P[(β, kw, r, f)]; η0 = 0.07
fig = Figure(size=(980, 320), fontsize=13); ax(c; k...) = Axis(fig[1, c]; xgridvisible=false, ygridvisible=false, ylabelsize=12, k...)
a = ax(1; yscale=log10, limits=(1, 2.05, 0.03, 3e4), xlabel="pump power / power of the turning point", ylabel="radiated power at k (µW)", yticks=([0.1, 1, 10, 100, 1000, 1e4], ["0.1", "1", "10", "100", "1000", "10⁴"]))
L(f, β=1.84) = [max(uW(largest(get1(r, f; β)), 1.0), 1e-2) for r in RS]
band!(a, RS, fill(1e-2, length(RS)), L(FS[1]); color=(blue, 0.15)); lines!(a, RS, L(FS[1]); color=:black, linewidth=2); lines!(a, RS, L(1.0); color=:black, linestyle=:dash)
scatter!(a, 1.045 .* DATA.P ./ DATA.P[1], detected_power()[1] .* 1e3 ./ η0; color=red, markersize=10, strokecolor=:white, strokewidth=1)
text!(a, 1.55, 25; text="quantum", color="#1c5cab", fontsize=12); text!(a, 1.07, 3.5e3; text="classical", fontsize=12); lab!(a, "a"; pos=(0.97, 0.03), align=(:right, :bottom))
a = ax(2; xscale=log10, limits=(1, 3e3, -4, 1), xlabel="radiated power at k (µW)", ylabel="noise of the best difference (dB)", xticks=([1, 10, 100, 1000], ["1", "10", "100", "1000"]))
Fs = 10 .^ range(0, 3.5, 80) .* photons_per_ps(1e-3); for (r, c) in ((1.2, blue), (1.5, :black)), (η, l) in ((0.07, :dot), (0.5, :solid), (0.9, :dash)); lines!(a, uW.(Fs, 1.0), [squeeze(normal(get1(r), F), η) for F in Fs]; color=c, linestyle=l, linewidth=2); end
hlines!(a, [0.0]; color=gr, linewidth=1); lab!(a, "b")
a = ax(3; limits=(1, 1.8, 0, 1), xlabel="pump power / power of the turning point", ylabel="correlation C"); 
jr = [r for r in RS if r <= 1.75]; F0 = 50.0 * photons_per_ps(1e-3)
lines!(a, jr, [Cof(normal(get1(r), F0), 0.5) for r in jr]; color=:black, linewidth=2); lines!(a, jr, [Ccl(normal(get1(r), F0), 0.5) for r in jr]; color=:black, linestyle=:dash)
scatter!(a, 1.045 .* DATA.P ./ DATA.P[1], DATA.C; color=red, markersize=10, strokecolor=:white, strokewidth=1); scatter!(a, 1.045 .* DATA.P ./ DATA.P[1], sqrt.(DATA.excess_k .* DATA.excess_mk ./ (1 .+ DATA.excess_k) ./ (1 .+ DATA.excess_mk)); color=:white, strokecolor=red, markersize=9, strokewidth=1.5)
lab!(a, "c"); out(fig, "noise_correlations_quantum")
