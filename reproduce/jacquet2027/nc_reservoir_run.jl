# Effect of the reservoir on the beams at ±k: photon numbers with and without probe, correlation and noise of the intensities, entanglement.
# (a) its effects one by one on the same fluid (`reservoir` = loss, response, fluctuations); (b) β, lifetime, split between coupling and conversion at fixed β, exciton background.
# No probe (u = 0.01, fields only) and probe of u = 16 µW (intensities). One file per path in NC_CACHE/reservoir.
include("nc_field_run.jl")
const STEPS = ((false, false, false), (true, false, false), (true, true, false), (true, true, true))
function rpath(rs, k, u, Pj, up; β, kw...)
    out = Any[]; prev = nothing; H = u < 0.1 ? 1 : 2
    for r in rs
        s = prev === nothing ? tuned(r * Pj, k, u; a0=up(r * Pj), β, H, kw...) : tuned(r * Pj, k, u; prev, β, H, kw...); s === nothing && break; p = s.p
        steps = map(STEPS) do f; q = (; s..., p=rebath(p; reservoir=f)); (; f, field=fields(q; probe=u > 0.1, variants=()), int=u > 0.1 ? summary(q; φs=()) : nothing); end
        others = map(((; T=0.3), (; T=2.0), (; n_x=0.0, nonradiative=0.1), (; n_x=0.1, nonradiative=0.1), (; n_x=0.3, nonradiative=0.1))) do v; (; v, σ=fields((; s..., p=rebath(p; v...)); probe=u > 0.1, variants=()).σ); end
        push!(out, (; r, Pabs=r * Pj * turning(; β, δ=δ0, γ=γ0)[2], gain=[planar_flux(p, pins(p), s.a, h) for h in (1, -1)] ./ s.A^2, shift=center(p, s.a), steps, others)); prev = s
    end; out
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); dir = mkpath(cachedir("reservoir")); jobs = Any[]; R = [2.5, 1.75, 1.35, 1.2, 1.1, 1.045, 1.02, 1.01]
    for (β, lifetime, gr_ratio) in ((1.84, 436.0, 1 / X02), (0.0, 436.0, 1 / X02), (0.49, 436.0, 1 / X02), (3.2, 436.0, 1 / X02), (1.84, 100.0, 1 / X02), (1.84, 1500.0, 1 / X02), (1.84, 436.0, 0.5 / X02), (1.84, 436.0, 2 / X02))
        Ps, st = branch(; β); Pj = Ps[end]; up = P -> st[argmin(abs.(Ps .- P))]
        OPEN && (lifetime, gr_ratio) != (436.0, 1 / X02) && continue                       # fields only: the intensities do not depend on the local oscillators
        for k in (OPEN ? (0.2,) : (0.2, 0.5)), u in (OPEN ? (0.01,) : (0.01, 16.0)); push!(jobs, ("$(β)_$(lifetime)_$(round(gr_ratio, digits=2))_$(k)_$u", () -> rpath(R, k, u, Pj, up; β, lifetime, gr_ratio))); end
    end
    println(length(jobs), " paths"); flush(stdout)
    Threads.@threads :greedy for (name, f) in jobs
        file = joinpath(dir, name * ".jls"); isfile(file) && continue; t = @elapsed r = try f() catch e; println(name, ": ", sprint(showerror, e)[1:min(end, 300)]); continue end
        serialize(file, r); GC.gc(false); println(name, ": ", length(r), " states in ", round(Int, t), " s", isempty(r) ? "" : ", E_N at first " * join([@sprintf("%.2f", beam_negativity(q.field.σ)) for q in r[1].steps], " → ")); flush(stdout)
    end
end
