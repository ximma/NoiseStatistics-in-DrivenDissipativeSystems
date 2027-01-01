# Radius of the iris: noise of the intensities (probe of u = 16 µW) and fields (no probe) when the edge of the spot is stopped. One file per path in NC_CACHE/iris.
include("nc_field_run.jl")
const RIRIS = (43.0, 35.0, 30.0, 25.0, 20.0)
function ipath(rs, k, u, Pj, up; T=4.0, kw...)
    out = Any[]; prev = nothing
    for r in rs
        s = prev === nothing ? tuned(r * Pj, k, u; a0=up(r * Pj), H=u < 0.1 ? 1 : 2, kw...) : tuned(r * Pj, k, u; prev, H=u < 0.1 ? 1 : 2, kw...); s === nothing && break; p = s.p; b = u > 0.1 ? s.a : [h == 0 ? s.a[h+p.H+1] : zero(s.a[1]) for h in -p.H:p.H]
        det = map(RIRIS) do R
            d = pins(p; iris=R); q = planar_quadratures(p, b, s.ω, d; shape=s.a); o = u > 0.1 ? planar_noise(p, s.a, s.ω, d) : nothing; residual = planar_flux(p, PlanarPinhole(p; q=QPIN, iris=R, shift=(k, 0.0)), s.a, 0)
            (; R, q.σ, q.n, N=o === nothing ? nothing : (o.S - Diagonal(o.I)) ./ sqrt.(o.I * o.I'), I=[planar_flux(p, d, s.a, h) for h in (1, -1)], T=o === nothing ? nothing : o.T_pump ./ o.I, residual)
        end; push!(out, (; r, s.ω, det)); prev = s
    end; out
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); dir = mkpath(joinpath(ENV["NC_CACHE"], "iris")); Ps, st = branch(; β=1.84); Pj = Ps[end]; up(P) = st[argmin(abs.(Ps .- P))]
    Threads.@threads :greedy for (k, u) in [(k, u) for u in (0.01, 16.0) for k in (0.2, 0.5)]
        file = joinpath(dir, "iris_$(k)_$u.jls"); isfile(file) && continue; t = @elapsed r = ipath([2.0, 1.5, 1.2, 1.1, 1.045, 1.02, 1.01], k, u, Pj, up); serialize(file, r); println("\nk $k u $u: $(round(Int, t)) s")
        for q in r, d in q.det; @printf("  r %.3f iris %2.0f  noise %6.2f dB  E_N %.3f  n %.3f %.3f  light %.2f pump light in the pinhole / beam %.2g", q.r, d.R, 10log10(beam_squeezing(d.σ)), beam_negativity(d.σ), d.n..., d.I[1] / q.det[1].I[1], d.residual / d.I[1])
            d.N === nothing || @printf("  | e_k %.2f e_-k %.2f cov %.2f λ %.3f (%.2f dB)", d.N[1, 1], d.N[2, 2], d.N[1, 2], eigmin(Symmetric(d.N)), eigmin(Symmetric(d.N)) > -1 ? 10log10(1 + eigmin(Symmetric(d.N))) : NaN); println(); end; flush(stdout)
    end
end
