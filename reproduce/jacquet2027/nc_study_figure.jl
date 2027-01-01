# Figures of the article: homodyne detection, iris, wedge, reservoir, case of the thesis, check by simulation. Reads the folders field, iris, wedge, reservoir, study, checks of NC_CACHE.
include("nc_reservoir_table.jl"); include("nc_thesis_fit.jl")
using CairoMakie
const red, blue, dkb, grey = "#e34948", "#2a78d6", "#1c5cab", :gray50; const PLAIN = haskey(ENV, "NC_PLAIN"); const DIR = PLAIN ? mkpath(ENV["NC_PLAIN"]) : joinpath(@__DIR__, "..", "..", "docs", "figures")      # NC_PLAIN: folder for the versions without text in the panels (those of the article)
axis(g, i, j; k...) = Axis(g[i, j]; xgridvisible=false, ygridvisible=false, ylabelsize=14, xlabelsize=14, k...)
lab!(a, i; pos=(0.97, 0.97), align=(:right, :top)) = text!(a, pos...; text="($i)", space=:relative, align, fontsize=14)
out(fig, name) = (save(joinpath(DIR, name * ".png"), fig; px_per_unit=2); save(joinpath(DIR, name * ".pdf"), fig))
note!(a, x, y, s; color=:black, align=(:left, :center)) = PLAIN || text!(a, x, y; text=s, color, align, fontsize=11)

# 1. homodyne detection without probe
V = Dict(k => sort(field("vac_1.84_$k"); by=q -> q.r) for k in KS0()); fig = Figure(size=(980, 222), fontsize=15)
a = axis(fig, 1, 1; xlabel="pump power P", ylabel="lowest noise (dB)", limits=(0.97, 3.0, OPEN ? -6.4 : -4.1, 0.25))
for (k, c) in ((0.2, :black), (0.5, blue)), (η, D, l) in ((1.0, 0.0, :solid), (FRONT * QE, DLO, :dash), (OUT * QE, DLO, :dot)); lines!(a, [q.r for q in V[k]], [sq(q.σ, η; D) for q in V[k]]; color=c, linestyle=l, linewidth=2); end
hlines!(a, [0.0]; color=grey, linewidth=1); note!(a, 2.2, -3.83, "0.2 µm⁻¹"); note!(a, 2.2, -2.66, "0.5 µm⁻¹"; color=dkb); lab!(a, "a"; pos=(0.04, 0.03), align=(:left, :bottom))
a = axis(fig, 1, 2; xlabel="wavevector k (µm⁻¹)", ylabel=rich("entanglement E", subscript("N"), " (bits)"), limits=(0.1, 1.1, 0, OPEN ? 2.05 : 1.35))
for (r, c) in ((2.0, :black), (1.2, blue), (1.01, red)); ks = [k for k in KS0() if any(q -> abs(q.r - r) < 1e-3, V[k])]; y = [en(V[k][findfirst(q -> abs(q.r - r) < 1e-3, V[k])].σ) for k in ks]; scatterlines!(a, ks, y; color=c, linewidth=2, markersize=7); end
note!(a, 0.3, 1.16, "2.0"); note!(a, 0.16, 0.8, "1.2"; color=dkb); note!(a, 0.2, 0.1, "1.01 × turning point"; color="#b02f2e"); lab!(a, "b")
a = axis(fig, 1, 3; xlabel="pump power P", ylabel=rich("entanglement E", subscript("N"), " (bits)"), limits=(0.97, 2.1, 0, OPEN ? 2.05 : 1.35))
for (u, c, l) in ((nothing, :black, :solid), (1.6, :black, :dash), (16.0, blue, :solid), (48.0, red, :solid)); T = u === nothing ? V[0.2] : sort(field("probe_1.84_0.2_$u"); by=q -> q.r); lines!(a, [q.r for q in T], [en(q.σ) for q in T]; color=c, linestyle=l, linewidth=2); end
note!(a, 1.42, 1.15, "no probe"; align=(:right, :center)); note!(a, 1.62, 0.78, "16 µW"; color=dkb); note!(a, 1.78, 0.42, "48 µW"; color="#b02f2e"); lab!(a, "c"; pos=(0.97, 0.03), align=(:right, :bottom)); out(fig, "noise_correlations_homodyne")

# 1b. radius of the iris
iris(u) = deserialize(joinpath(ENV["NC_CACHE"], "iris", "iris_0.2_$u.jls")); fig = Figure(size=(560, 226), fontsize=15); RC = ((43.0, :black), (35.0, "#7fb0ea"), (30.0, blue), (20.0, red)); at_R(q, R) = q.det[findfirst(d -> d.R == R, q.det)]
if OPEN            # fields: detected modes without pinholes (nc_modes_run.jl compare) against the apertures of the experiment
    C = sort(deserialize(joinpath(ENV["NC_CACHE"], "modes", "compare.jls")); by=q -> q.r); gw(q, w) = q.waists[findfirst(x -> x[1] == w, q.waists)][2]
    a = axis(fig, 1, 1; xlabel="pump power P", ylabel=rich("entanglement E", subscript("N"), " (bits)"), limits=(0.98, 2.05, 0, 2.3))
    for (f, c, l) in ((q -> q.uniform, :black, :dash), (q -> q.best.e, blue, :solid), (q -> gw(q, WLO), :black, :solid), (q -> q.probe, "#7fb0ea", :solid), (q -> q.experiment, red, :solid)); lines!(a, [q.r for q in C], f.(C); color=c, linestyle=l, linewidth=2); end
    lab!(a, "a"; pos=(0.97, 0.03), align=(:right, :bottom))
else
    a = axis(fig, 1, 1; xlabel="pump power P", ylabel=rich("entanglement E", subscript("N"), " (bits)"), limits=(0.98, 2.05, 0, 1.35)); for (R, c) in RC; T = sort(iris(0.01); by=q -> q.r); scatterlines!(a, [q.r for q in T], [beam_negativity(at_R(q, R).σ) for q in T]; color=c, linewidth=2, markersize=6); end
    note!(a, 2.03, 1.27, "43 µm"; align=(:right, :center)); note!(a, 2.03, 0.8, "30 µm"; align=(:right, :center), color=dkb); note!(a, 2.03, 0.5, "20 µm"; align=(:right, :center), color="#b02f2e"); lab!(a, "a"; pos=(0.97, 0.03), align=(:right, :bottom))
end
a = axis(fig, 1, 2; xlabel="pump power P", ylabel="lowest eigenvalue λ", limits=(0.98, 2.05, -0.65, 1.1)); for (R, c) in RC; T = sort(iris(16.0); by=q -> q.r); scatterlines!(a, [q.r for q in T], [eigmin(Symmetric(at_R(q, R).N)) for q in T]; color=c, linewidth=2, markersize=6); end
hlines!(a, [0.0]; color=grey, linewidth=1); note!(a, 2.03, 0.08, "classical"; align=(:right, :center)); note!(a, 2.03, -0.08, "quantum"; align=(:right, :center)); lab!(a, "b"); out(fig, "noise_correlations_iris")

# 2. wedge
const WS = OPEN ? (0.0, 0.04, 0.2) : (0.0, 0.04, 0.1, 0.2, 0.4); const WC = (:black, "#0b3d7a", "#2a78d6", "#7fb0ea", "#e34948"); fig = Figure(size=(980, 222), fontsize=15)
a = axis(fig, 1, 1; xlabel="slope of the wedge (µeV/µm)", ylabel="lowest power of the higher branch", limits=(-0.02, 0.43, 0.98, 1.12))
last_r(d, w) = wpathfile(w == 0 && d === :against ? :along : d, 0.2, 0.01, w)[end].r; scatterlines!(a, collect(WS), [last_r(:along, w) for w in WS]; color=:black, linewidth=2, markersize=9); lab!(a, "a"; pos=(0.04, 0.97), align=(:left, :top))
a = axis(fig, 1, 2; yscale=log10, xlabel="pump power P", ylabel="excess noise at k, 1.5 MHz", limits=(0.98, 1.52, 0.8, 2000), yticks=([1, 10, 100, 1000], ["1", "10", "100", "1000"]))
for (w, c) in zip(WS, WC); T = sort(wpathfile(:along, 0.2, 16.0, w); by=q -> q.r); lines!(a, [q.r for q in T], [q.N[1][1, 1] for q in T]; color=c, linewidth=2); end
lab!(a, "b")
a = axis(fig, 1, 3; xlabel="pump power P", ylabel=rich("entanglement E", subscript("N"), " (bits)"), limits=(0.98, 2.05, 0, 1.3))
for (w, c) in zip(WS, WC); T = sort(wpathfile(:along, 0.2, 0.01, w); by=q -> q.r); lines!(a, [q.r for q in T], [en(q.σ) for q in T]; color=c, linewidth=2); end
lab!(a, "c"; pos=(0.97, 0.03), align=(:right, :bottom)); out(fig, "noise_correlations_wedge")

# 3. reservoir: effects one by one, then β
fig = Figure(size=(980, 222), fontsize=15); SC4 = (grey, "#7fb0ea", "#2a78d6", :black); T = sort(rfile(1.84, 436.0, 1.33, 0.2, 0.01); by=q -> q.r); T16 = sort(rfile(1.84, 436.0, 1.33, 0.2, 16.0); by=q -> q.r)
a = axis(fig, 1, 1; xlabel="pump power P", ylabel=rich("entanglement E", subscript("N"), " (bits)"), limits=(1, 2.5, 0, OPEN ? 2.4 : 1.45)); for (j, c) in enumerate(SC4); lines!(a, [q.r for q in T], [en(q.steps[j].field.σ) for q in T]; color=c, linewidth=2); end
lab!(a, "a"; pos=(0.97, 0.03), align=(:right, :bottom)); a = axis(fig, 1, 2; xlabel="pump power P", ylabel="lowest eigenvalue λ", limits=(1, 2.5, -0.7, 0.75))
for (j, c) in enumerate(SC4); lines!(a, [q.r for q in T16], [λmin(q.steps[j].int.N[1]) for q in T16]; color=c, linewidth=2); end; hlines!(a, [0.0]; color=grey, linewidth=1); note!(a, 2.45, 0.09, "classical"; align=(:right, :center)); note!(a, 2.45, -0.09, "quantum"; align=(:right, :center)); lab!(a, "b")
a = axis(fig, 1, 3; xlabel="pump power P", ylabel=rich("entanglement E", subscript("N"), " (bits)"), limits=(1, 2.5, 0, OPEN ? 3.4 : 1.95))
for (β, c) in ((0.0, "#7fb0ea"), (0.49, blue), (1.84, :black), (3.2, red)); Q = sort(rfile(β, 436.0, 1.33, 0.2, 0.01); by=q -> q.r); lines!(a, [q.r for q in Q], [en(q.steps[end].field.σ) for q in Q]; color=c, linewidth=2); end
note!(a, 2.46, 1.88, "β = 0"; align=(:right, :center)); note!(a, 2.46, 1.5, "0.49"; align=(:right, :center), color=dkb); note!(a, 2.46, 1.11, "1.84"; align=(:right, :center)); note!(a, 2.46, 0.85, "3.2"; align=(:right, :center), color="#b02f2e"); lab!(a, "c"; pos=(0.97, 0.03), align=(:right, :bottom)); out(fig, "noise_correlations_reservoir")

# 4. thesis, efficiency of the budget
tab = tables(1.84); B = (Inf,); for r0 in 0.97:0.0025:1.15, lv in range(log(VS[1]), log(VS[end]), 60); m = model(tab, r0, lv); (m === nothing || maximum(getindex.(m, 5)) > 0.2) && continue; c, Δ, t = score(m, 0.19, 1:6, 1:0); c < B[1] && (global B = (c, r0, exp(lv), Δ, t, m)); end
(_, r0, v, Δ, t, m) = B; x = r0 .* DATA.P ./ DATA.P[1]; fig = Figure(size=(980, 222), fontsize=15)
for (j, (yl, y, d)) in enumerate((("excess noise at k", [0.19m[i][1] for i in 1:6], DATA.excess_k), ("covariance", [0.19m[i][3] for i in 1:6], covariance())))
    a = axis(fig, 1, j; yscale=log10, xlabel="pump power P", ylabel=yl, limits=(1.0, 1.85, 0.02, 12), yticks=([0.1, 1, 10], ["0.1", "1", "10"])); lines!(a, x, y; color=:black, linewidth=2); j == 2 && lines!(a, x, y .* sqrt.(t); color=:black, linestyle=:dash, linewidth=2); scatter!(a, x, d; color=red, markersize=9); lab!(a, "ab"[j:j])
end
Cm(tt) = [0.19sqrt(tt[i]) * m[i][3] / sqrt((1 + 0.19m[i][1]) * (1 + 0.19tt[i] * m[i][2] + Δ / SQLM[i])) for i in 1:6]; a = axis(fig, 1, 3; xlabel="pump power P", ylabel="correlation C", limits=(1.0, 1.85, 0, 0.8)); lines!(a, x, Cm(ones(6)); color=:black, linewidth=2); lines!(a, x, Cm(t); color=:black, linestyle=:dash, linewidth=2); scatter!(a, x, DATA.C; color=red, markersize=9); lab!(a, "c")
out(fig, "noise_correlations_thesis"); println("figures written; interaction × ", v * 0.19, ", first point ", r0)

# 5. check by simulation: each point is one check in one band of the analysis frequency
Q = deserialize(joinpath(ENV["NC_CACHE"], "checks", "compare.jls")); BC = Dict(0.02 => :black, 0.1 => blue, 0.4 => red); fig = Figure(size=(980, 222), fontsize=15)
pts!(a, x, y, e, c; marker=:circle) = (errorbars!(a, [x], [y], [e]; color=c, whiskerwidth=5); scatter!(a, [x], [y]; color=c, markersize=8, marker))
a = axis(fig, 1, 1; xlabel="lowest noise, theory", ylabel="lowest noise, simulation", limits=(0.35, 1.2, 0.35, 1.2)); lines!(a, [0, 2], [0, 2]; color=grey, linewidth=1); for q in Q; pts!(a, q.th[3], q.m[1], q.e[1], BC[q.lo]; marker=q.u > 0 ? :rect : :circle); end; lab!(a, "a"; pos=(0.04, 0.97), align=(:left, :top))
a = axis(fig, 1, 2; xlabel=rich("entanglement E", subscript("N"), ", theory (bits)"), ylabel=rich("entanglement E", subscript("N"), ", simulation (bits)"), limits=(0.25, 1.3, 0.25, 1.3)); lines!(a, [0, 2], [0, 2]; color=grey, linewidth=1); for q in Q; q.u > 0 || pts!(a, q.th[4], q.m[2], q.e[2], BC[q.lo]); end; lab!(a, "b"; pos=(0.04, 0.97), align=(:left, :top))
a = axis(fig, 1, 3; xscale=log10, yscale=log10, xlabel="noise of the intensities, theory", ylabel="noise of the intensities, simulation", limits=(0.25, 50, 0.25, 50), xticks=([1, 10], ["1", "10"]), yticks=([1, 10], ["1", "10"])); lines!(a, [0.1, 100], [0.1, 100]; color=grey, linewidth=1)
for q in Q; q.u > 0 || continue; for (t, j, mk) in zip(q.N, 3:5, (:circle, :utriangle, :diamond)); pts!(a, t, q.m[j], q.e[j], BC[q.lo]; marker=mk); end; end; lab!(a, "c"; pos=(0.04, 0.97), align=(:left, :top)); out(fig, "noise_correlations_checks")
