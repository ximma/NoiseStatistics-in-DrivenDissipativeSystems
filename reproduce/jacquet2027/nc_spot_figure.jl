# Figure: 100 µm spot against Figs. 6.10 and 6.11. Fit of nc_spot_fit.jl with the probe ≤ 10 % of the fluid.
include("nc_spot_fit.jl")
using CairoMakie
const β = 1.84; const RJ = 1.045; const η = 0.07; const S = 0.16; const FLOOR = 4.5e-9
const LOOP = ([2.197, 2.253, 2.366, 2.478, 2.535, 2.647, 2.872, 2.985, 3.21, 3.436, 3.605, 3.83, 4.0, 4.112], [4.18, 4.18, 5.14, 5.53, 5.98, 6.3, 6.08, 6.64, 6.94, 7.29, 7.72, 7.92, 7.97, 8.43])
Ps, st = branch(; β); Pk, Pmk = detected_power(); p = DATA.P ./ DATA.P[1]
itp(x, y, t) = (i = clamp(searchsortedlast(x, t), 1, length(x) - 1); y[i] + (y[i+1] - y[i]) * (t - x[i]) / (x[i+1] - x[i]))
xs = sort(unique([p; range(1.0, 1.7, 22); 1.01; 1.02; 1.05]))
spotc = map(xs) do x
    q = pieces(Ps, st, RJ * x; β); o = prediction(q, photons_per_ps(itp(p, Pk, x)), η, S, 0.0)
    (o[1], o[2] + FLOOR / (SLOPE * itp(p, Pmk, x)), o[3], o[3] / sqrt((1 + o[1]) * (1 + o[2] + FLOOR / (SLOPE * itp(p, Pmk, x)))), o[6] / sqrt((1 + o[1]) * (1 + o[2] + FLOOR / (SLOPE * itp(p, Pmk, x)))))
end
unic = map(xs) do x
    q, gn = fluid(x_of_power(RJ * x; β); β, area=AREA / S); o = beam_statistics(beam_noise(state_for_flux(q, gn, photons_per_ps(itp(p, Pk, x)), η), η)); f = FLOOR / (SLOPE * itp(p, Pmk, x))
    (o.excess[1], o.excess[2] + f, o.covariance, o.covariance / sqrt((1 + o.excess[1]) * (1 + o.excess[2] + f)))
end
out(kind, w) = (P = branch(; β, kind, w, P0=kind === :gauss ? 3.6 : 3.2); wt = radial_weights(spot(1.0; β).grid); n = [sum(wt .* abs2.(ψ)) for ψ in P[2]]; (P[1] ./ P[1][end], n))
red, blue, gr = "#e34948", "#2a78d6", :gray50
fig = Figure(size=(980, 560), fontsize=13)
mk(pos, i, lab; kw...) = (a = Axis(fig[pos...]; ylabel=lab, ylabelsize=12, xlabel="pump power / power of the first point", xgridvisible=false, ygridvisible=false, kw...); text!(a, 0.97, 0.97; text="($i)", space=:relative, align=(:right, :top)); a)
logk = (; yscale=log10, limits=(0.98, 1.72, 0.03, 15), yticks=([0.1, 1, 10], ["0.1", "1", "10"]))
pts!(a, x, y) = scatter!(a, x, y; color=red, markersize=10, strokecolor=:white, strokewidth=1)
a = mk((1, 1), "a", "light of the fluid (last point = 1)"; limits=(0.95, 1.95, 0, 1.25))
for (kind, w, c, lab, pos) in ((:flat, 50.0, :black, "flat pump", (1.02, 0.78)), (:gauss, 50.0, gr, "Gaussian pump", (1.22, 0.30)))
    r, n = out(kind, w); j = r ./ RJ; k = (j .>= 1) .& (j .<= 1.9); n1 = itp(reverse(j), reverse(n), 1.872); lines!(a, j[k], n[k] ./ n1; color=c, linewidth=2); text!(a, pos...; text=lab, color=c, fontsize=11)
end
let j = range(1.0, 1.9, 60), n = x_of_power.(RJ .* j; β); lines!(a, j, n ./ x_of_power(RJ * 1.872; β); color=blue, linewidth=2); text!(a, 1.03, 1.0; text="uniform fluid", color="#1c5cab", fontsize=11); end
pts!(a, LOOP[1] ./ LOOP[1][1], LOOP[2] ./ LOOP[2][end])
for (pos, i, j, d, lab) in (((1, 2), "b", 1, DATA.excess_k, "excess noise, beam at k"), ((1, 3), "c", 2, DATA.excess_mk, "excess noise, beam at −k"), ((2, 1), "d", 3, covariance(), "covariance of the two beams"))
    ax = mk(pos, i, lab; logk...)
    lines!(ax, xs, getindex.(unic, j); color=blue, linewidth=2); lines!(ax, xs, getindex.(spotc, j); color=:black, linewidth=2); pts!(ax, p, d)
    j == 1 && (text!(ax, 1.05, 4.0; text="spot", fontsize=11); text!(ax, 1.16, 0.045; text="uniform fluid", fontsize=11, color="#1c5cab"))
end
ax = mk((2, 2), "e", "correlation C of the two beams"; limits=(0.98, 1.72, 0, 1)); lines!(ax, xs, getindex.(unic, 4); color=blue, linewidth=2); lines!(ax, xs, getindex.(spotc, 4); color=:black, linewidth=2); pts!(ax, p, DATA.C)
ax = mk((2, 3), "f", "C of kx with the conjugate of ky"; limits=(0.98, 1.72, 0, 1)); lines!(ax, xs, getindex.(spotc, 5); color=:black, linewidth=2)
lines!(ax, [0.98, 1.72], [0.01, 0.01]; color=red, linewidth=2); text!(ax, 1.70, 0.14; text="red: measured (pump power not given)", align=(:right, :bottom), color="#b02f2e", fontsize=11)
f = joinpath(@__DIR__, "..", "..", "docs", "figures", "noise_correlations_spot"); save(f * ".png", fig; px_per_unit=2); save(f * ".pdf", fig)
