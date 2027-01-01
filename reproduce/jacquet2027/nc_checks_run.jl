# Check of the planar theory (src/probed_planar.jl) by trajectories in two dimensions (nc_twa.jl), where nothing is linearised, at points of the studies: loop, angles, lower branch,
# wedge, disorder, thesis. Fields of the beams (homodyne detection) without probe, intensities and fields with it. The lattice phonons are left out on both sides. Interaction at its
# nominal value (S = 1), where the fluctuations are the largest, unless stated. One file per trajectory in NC_CACHE/checks; finished files are skipped.
include("nc_thesis_run.jl"); include("nc_twa.jl"); include("nc_wedge_run.jl")
const CHK = [(; name="loop 1.75", r=1.75, k=0.2, u=0.0, S=1.0), (; name="loop 1.2", r=1.2, k=0.2, u=0.0, S=1.0), (; name="loop 1.045", r=1.045, k=0.2, u=0.0, S=1.0), (; name="angle 0.5", r=1.1, k=0.5, u=0.0, S=1.0),
    (; name="lower branch", r=1.394, k=0.6, u=0.0, S=1.0, low=true), (; name="wedge along", r=1.1, k=0.2, u=0.0, S=1.0, wedge=0.2, dir=:along), (; name="wedge, probe", r=1.2, k=0.2, u=16.0, S=1.0, wedge=0.2, dir=:across),
    (; name="probe, angle 0.5", r=1.1, k=0.5, u=16.0, S=1.0), (; name="disorder", r=1.1, k=0.2, u=0.0, S=1.0, rough=4.0), (; name="thesis, point 1", r=RT[1], k=0.2, u=UT[1], S=ST), (; name="thesis, point 6, disorder", r=RT[6], k=0.2, u=UT[6], S=ST, rough=4.0)]
opt(c, k, d) = hasproperty(c, k) ? getproperty(c, k) : d
"""Values `v` of the cells of the plane `p` at the point (x, y)."""
function value(p, v, x, y)
    at(i, j) = (j < 1 && p.even && (j = 1 - j); 1 <= i <= p.N && 1 <= j <= p.M ? v[i+(j-1)*p.N] : zero(v[1])); X = (x - p.x[1]) / p.dx + 1; Y = (y - p.y[1]) / p.dx + 1; p.even && y < 0 && (Y = (-y - p.y[1]) / p.dx + 1)
    i, j = floor(Int, X), floor(Int, Y); a, b = X - i, Y - j; (1 - a) * (1 - b) * at(i, j) + a * (1 - b) * at(i + 1, j) + (1 - a) * b * at(i, j + 1) + a * b * at(i + 1, j + 1)
end
"""Stationary state of the check `c` (smallest probe for the checks without one), without lattice phonons."""
function cstate(c, B; N=54)
    V = hasproperty(c, :rough) ? rough(c.rough, 4.0, 1; N) : hasproperty(c, :wedge) ? wedge(c.wedge, c.dir; N=c.dir === :across ? N : 66) : nothing; n = V === nothing || opt(c, :dir, :x) === :along ? 66 : N
    tuned(c.r * B.Pj, c.k, max(c.u, 0.01); a0=(opt(c, :low, false) ? B.down : B.up)(c.r * B.Pj), T=nothing, V, N=n, even=V === nothing || opt(c, :dir, :x) === :along, H=c.u > 0 ? 2 : 1)
end
function branches()
    Ps, st = branch(; β=1.84); s0 = spot(0.2; β=1.84); φ0, _, _ = DDN._radnewton(s0, fill(1e-3 + 0im, s0.grid.N), 1.0; tol=1e-11, maxiter=60, verbose=false); PL = 0.2 .* 1.01 .^ (0:300); lo = follow(PL, φ0; β=1.84)
    (; Pj=Ps[end], up=P -> st[argmin(abs.(Ps .- P))], down=P -> lo[argmin(abs.(PL[1:length(lo)] .- P))])
end
"""Start of the trajectories, drives, potential and detected modes on the Cartesian grid."""
function setup(c, s; N=96, L=144.0)
    p = s.p; dx = L / N; xs = ((1:N) .- 0.5 .- N / 2) .* dx; H = p.H; a = [h == 0 || c.u > 0 ? s.a[h+H+1] : zero(s.a[1]) for h in -H:H]; g(v) = [value(p, v, x, y) for x in xs, y in xs]
    ψ = sum(g(a[h+H+1]) .* [cis(h * p.k * x) for x in xs, _ in xs] for h in -H:H) ./ sqrt(c.S); V = all(==(0), p.V) ? nothing : g(p.V); z = s.ω > 0 ? 1 : -1; det = [(p.k, 0.0, z), (-p.k, 0.0, -z)]    # sign: side of the pump on which the beam is
    shapes = map(det, (1, -1)) do (kx, ky, _), sg; idx, E = pinhole2d(xs, dx, kx, ky); f = (g(s.a[sg+H+1]).*[cis(sg * p.k * x) for x in xs, _ in xs])[idx]; e = E * ComplexF32.(f); e ./ norm(e); end
    (; ψ, nr=abs2.(ψ) .* (1.84 * X02), V, det, shapes, probes=[(p.k, 0.0, c.u > 0 ? s.A / sqrt(c.S) : 0.0)], vac=[(idx = pinhole2d(xs, dx, kx, ky); w = idx[2]' * e; 1 - sum(abs2, w) / dx^2) for ((kx, ky, _), e) in zip(det, shapes)])
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); FFTW.set_num_threads(1); dir = mkpath(joinpath(ENV["NC_CACHE"], "checks")); NT = parse(Int, get(ENV, "NC_TRAJ", "4")); T = parse(Float64, get(ENV, "NC_T", "1.0e6")); B = branches()
    S = Vector{Any}(undef, length(CHK)); Threads.@threads :greedy for k in eachindex(CHK); S[k] = cstate(CHK[k], B); S[k] === nothing && println("no state: ", CHK[k].name); end
    serialize(joinpath(dir, "states.jls"), [(c, s) for (c, s) in zip(CHK, S)]); println(count(!isnothing, S), " states"); flush(stdout)
    Threads.@threads :greedy for (n, k) in [(n, k) for n in 1:NT for k in eachindex(CHK) if S[k] !== nothing]
        file = joinpath(dir, "check$(k)_$n.jls"); isfile(file) && continue; c, s = CHK[k], S[k]; q = setup(c, s); ω = abs(s.ω); s.ω < 0 && c.u > 0 && error("probe below the pump: $(c.name)"); kw = (; ω, q.probes, q.det, c.S, q.V, q.shapes)
        t = @elapsed begin; a = trajectory(q.ψ, q.nr, s.P; t=3.0e4, kw..., seed=1000k + 100n); x = trajectory(a.ψ, a.nr, s.P; t=T, kw..., seed=1000k + n); end
        serialize(file, (; k, n, x.counts, x.all, x.amps, x.dt, q.vac)); println(c.name, ", trajectory $n: $(round(Int, t)) s, fluxes ", round.(vec(mean(x.counts; dims=1)) ./ x.dt, digits=3), ", calculated ", round.([planar_flux(s.p, pins(s.p), s.a, h) / c.S for h in (1, -1)], digits=3)); flush(stdout)
    end
end
