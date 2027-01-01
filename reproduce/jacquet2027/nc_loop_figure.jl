# Figure: measured bistability loop and the flat spot, without and with disorder. Reads loop2d.jls (nc_loop_disorder.jl, folder NC_CACHE).
include("nc_loop_fit.jl")
using CairoMakie
const PLAIN = haskey(ENV, "NC_PLAIN"); note!(a...; k...) = PLAIN || text!(a...; k...)                # NC_PLAIN: folder for the version without text in the panels
res = deserialize(joinpath(get(ENV, "NC_CACHE", tempdir()), "loop2d.jls")); j(x) = argmax(diff(log.(x)))
tup(l) = (; l.Ps, l.up, l.dn, Pup=sqrt(l.Ps[j(l.up)] * l.Ps[j(l.up)+1]), Pdown=sqrt(l.Ps[j(l.dn)] * l.Ps[j(l.dn)+1])); get2(c) = tup(only(l for (k, l) in res if k == c))
red, blue = "#e34948", "#2a78d6"; fig = Figure(size=(980, 252), fontsize=15)
for (i, c, up, lab) in ((1, (35, 0.0, 4.0, 1), false, "35 GHz, no disorder"), (2, (35, 4.0, 4.0, 2), true, "35 GHz, disorder 4 GHz rms"))
    l = get2(c); f = fitloop(l; up); ax = Axis(fig[1, i]; xlabel="pump power (a.u.)", ylabel="output × 100 (a.u.)", limits=(0.7, 4.95, 0, 10), xgridvisible=false, ygridvisible=false)
    scatter!(ax, PH, IH; color=(red, 0.55), markersize=6); scatter!(ax, PL, IL; color=(red, 0.55), markersize=6)
    X = l.Ps ./ f[2]; lines!(ax, X, f[3] .* l.up .+ f[4] .* X; color=:black, linewidth=2); lines!(ax, X, f[3] .* l.dn .+ f[4] .* X; color=:black, linewidth=2)
    text!(ax, 0.03, 0.97; text="($('a' + i - 1))" * (PLAIN ? "" : "  $lab"), space=:relative, align=(:left, :top), fontsize=12)
end
ax = Axis(fig[1, 3]; xlabel="rms disorder (GHz)", ylabel="lower turning point / turning point", limits=(-0.4, 6.6, 0.9, 2.2), xgridvisible=false, ygridvisible=false)
for (δ, col, dx) in ((35, :black, -0.08), (26, blue, 0.08)); q = [(k[2] + dx, (t = tup(l); t.Pup / t.Pdown)) for (k, l) in res if k[1] == δ && k[3] == 4.0]; scatter!(ax, first.(q), last.(q); color=col, markersize=9, strokecolor=:white, strokewidth=1); end
hlines!(ax, [PJU / PJD]; color=red, linewidth=2); note!(ax, 0.2, 2.03; text="35 GHz", align=(:left, :center), fontsize=12); note!(ax, 0.3, 1.43; text="26 GHz", align=(:left, :center), fontsize=12, color="#1c5cab")
note!(ax, 3.0, 1.18; text="measured", align=(:center, :bottom), fontsize=12, color="#b02f2e"); text!(ax, 0.97, 0.97; text="(c)", space=:relative, align=(:right, :top), fontsize=12)
f = joinpath(PLAIN ? mkpath(ENV["NC_PLAIN"]) : joinpath(@__DIR__, "..", "..", "docs", "figures"), "noise_correlations_loop"); save(f * ".png", fig; px_per_unit=2); save(f * ".pdf", fig)
for (c, l) in res; c[1] == 35 && c[2] == 4.0 && c[3] == 4.0 && println(c, " ", tup(l).Pup / tup(l).Pdown); end
