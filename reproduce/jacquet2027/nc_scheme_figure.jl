# First figure of the article: bistability curve of the uniform fluid with the working points, collective excitations of the uniform fluid with the probe and
# conjugate modes, and sketch of the detection with the iris and the pinholes. No text in the panels. Written to the folder NC_PLAIN (default docs/figures).
include("nc_common.jl")
using CairoMakie
const red, blue, green, grey = "#e34948", "#2a78d6", "#2e9d5b", :gray55
β = 1.84; xt, Pt = turning(; β); gnof(x) = x * δ0 / (1 + β)
fig = Figure(size=(980, 206), fontsize=15)

# (a) bistability curve of the uniform fluid: energy shift of the polaritons against the pump power, both in units of their values at the turning point
xs = range(0.0, 1.32, 1500); Ps = pump_power.(xs; β) ./ Pt; d = diff(Ps); i1 = findfirst(<(0), d); i2 = findlast(<(0), d) + 1
a = Axis(fig[1, 1]; xlabel="pump power P", ylabel="energy shift / detuning", xgridvisible=false, ygridvisible=false, limits=(0, 3.2, 0, 1.32))
lines!(a, Ps[1:i1], xs[1:i1]; color=:black); lines!(a, Ps[i1:i2], xs[i1:i2]; color=grey, linestyle=:dash); lines!(a, Ps[i2:end], xs[i2:end]; color=:black)
scatter!(a, [1.0], [xt]; color=:white, strokecolor=:black, strokewidth=1.5, markersize=11); scatter!(a, [Ps[i1]], [xs[i1]]; color=:white, strokecolor=:black, strokewidth=1.5, markersize=11, marker=:rect)
for (r, col) in ((1.01, red), (1.2, blue), (2.0, :black)); scatter!(a, [r], [x_of_power(r; β)]; color=col, markersize=10); end
text!(a, 0.97, 0.06; text="(a)", space=:relative, align=(:right, :bottom), fontsize=14)

# (b) collective excitations of the uniform fluid at P = 1.2: normal (solid) and ghost (dashed) branches; pump (black), probe (blue) and conjugate (red) modes
P0 = 1.2; g0 = gnof(x_of_power(P0; β)); ks = range(-0.62, 0.62, 400); ωb(k) = sqrt(max((εkin(k) - δ0 + (2 + β) * g0)^2 - g0^2, 0.0)) / 2π * 1e3
b = Axis(fig[1, 2]; xlabel="wavevector (µm⁻¹)", ylabel="frequency Ω/2π (GHz)", xgridvisible=false, ygridvisible=false, limits=(-0.62, 0.62, -46, 46))
lines!(b, ks, ωb.(ks); color=:black); lines!(b, ks, -ωb.(ks); color=:black, linestyle=:dash)
scatter!(b, [0.0], [0.0]; color=:black, markersize=11); scatter!(b, [KP], [ωb(KP)]; color=blue, markersize=11); scatter!(b, [-KP], [-ωb(KP)]; color=red, markersize=11)
text!(b, 0.03, 0.97; text="(b)", space=:relative, align=(:left, :top), fontsize=14)

# (c) sketch of the detection, light travelling from left to right: pump (black) and probe (blue) on the cavity, probe (blue) and conjugate (red) beams, first lens, iris in
# the image plane (where the beams cross), second lens, mask with the two pinholes in the Fourier plane (which stops the pump), detectors and local oscillators (green)
c = Axis(fig[1, 3]; limits=(-2.7, 10.1, -2.75, 2.75), aspect=DataAspect()); hidedecorations!(c); hidespines!(c)
function beam(p, q, col; w=2.5, style=:solid)
    lines!(c, [p[1], q[1]], [p[2], q[2]]; color=col, linewidth=w, linestyle=style); d = collect(q .- p); d ./= hypot(d...); n = [-d[2], d[1]]; t = collect(q)
    poly!(c, Point2f[Tuple(t .+ 0.26 .* d), Tuple(t .- 0.14 .* d .+ 0.15 .* n), Tuple(t .- 0.14 .* d .- 0.15 .* n)]; color=col)
end
ray(x, y, col; w=2.5) = lines!(c, x, y; color=col, linewidth=w)
sl, yb, xl1, xi, xl2, xm, xd = 0.4, 0.8, 2.0, 4.0, 6.0, 7.55, 8.85        # slope of the beams, their height at the lenses, positions of the lenses, iris, mask and detectors
poly!(c, Rect(-0.09, -1.6, 0.18, 3.2); color="#f3c9c8"); for x in (-0.27, 0.09); poly!(c, Rect(x, -1.6, 0.18, 3.2); color=:gray35); end
beam((-2.5, 0.0), (-0.6, 0.0), :black; w=5); beam((-2.5, -2.5sl), (-0.62, -0.62sl), blue)
ray([0.3, xm], [0.0, 0.0], :black; w=5)
ray([0.3, xl1, xi, xl2], [0.3sl, yb, 0.0, -yb], blue); ray([0.3, xl1, xi, xl2], [-0.3sl, -yb, 0.0, yb], red)
θ = range(0, 2π, 80); for x in (xl1, xl2); poly!(c, Point2f.(x .+ 0.2 .* cos.(θ), 1.55 .* sin.(θ)); color=("#9fc5ee", 0.6), strokecolor=blue, strokewidth=0.8); end
for s in (-1, 1); poly!(c, Rect(xi - 0.07, s > 0 ? 0.32 : -1.55, 0.14, 1.23); color=:black); end
for (y1, y2) in ((-1.6, -1.1), (-0.5, 0.5), (1.1, 1.6)); poly!(c, Rect(xm, y1, 0.14, y2 - y1); color=:black); end
beam((xl2, -yb), (xd - 0.3, -yb), blue); beam((xl2, yb), (xd - 0.3, yb), red)
for s in (-1, 1); poly!(c, Rect(xd, s * yb - 0.33, 0.66, 0.66); color=:gray80, strokecolor=:black, strokewidth=1); beam((xd + 0.33, s * 2.7), (xd + 0.33, s * (yb + 0.62)), green; style=:dash); end
text!(c, 0.02, 0.03; text="(c)", space=:relative, align=(:left, :bottom), fontsize=14)
colsize!(fig.layout, 3, Relative(0.38))
dir = mkpath(get(ENV, "NC_PLAIN", joinpath(@__DIR__, "..", "..", "docs", "figures"))); save(joinpath(dir, "noise_correlations_scheme.pdf"), fig); haskey(ENV, "TMPFIG") && save(joinpath(ENV["TMPFIG"], "scheme.png"), fig; px_per_unit=1.5)
@printf("turning point: shift/δ = %.3f; lower turning point at P = %.2f, shift/δ = %.3f; ω_B(0.2) = %.1f GHz at P = %.1f\n", xt, Ps[i1], xs[i1], ωb(KP), P0)
