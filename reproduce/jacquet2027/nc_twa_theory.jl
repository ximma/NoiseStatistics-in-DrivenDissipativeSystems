# Linear theory (nc_spot*.jl) for the cases of nc_twa_run.jl, against the trajectories: excess noises and covariance from 13 MHz to 1.5 GHz, for the bare fluid and for the
# fluid that carries the probe (state of the radial code with the light of the simulated fluid, flux of the simulated beam). Writes twa_compare.jls in NC_CACHE.
include("nc_twa_run.jl")
norm2(S, I) = [S[u, v] / sqrt(max(I[u] * I[v], 1e-30)) for u in axes(S, 1), v in axes(S, 2)]
"""Linear theory at the frequencies `fs` (GHz) for the flux `F`: excess noises, covariance, covariance with the conjugate of a second probe at 90°."""
function linear(s, F, fs; S=SG)
    map(fs) do f
        o = spot_noise(s, DET; flux=F, f=f * 1e9); c = spot_statistics(o, 1.0; slow=S)
        (c.excess..., c.covariance, S * sum(o.channels[ℓ][1, 2] * cos(ℓ * π / 2) for ℓ in keys(o.channels)) / sqrt(o.I[1] * o.I[2]), o.I[2] / o.I[1])
    end
end
inner(s, ψ=s.ψ0) = (g = s.rs.grid; DDN._γrad(s) * sum(radial_weights(g) .* (g.r .< IRIS) .* abs2.(ψ)) / SG)
"""Shot noise missing in the simulated photocurrents: the iris replaces the light that it stops by vacuum, which has to be added (fraction of the shot noise of each beam)."""
function iris_vacuum(s)
    g = s.rs.grid; w = repeat(radial_weights(g) ./ s.nθ, 1, s.nθ)[:]
    map(((s.f[1], 1), (conj.(s.f[2]), -1))) do (f, sgn); E = DDN._pinhole_matrix(DET, g, s.nθ, sgn); c = E * vec(f); 1 - sum(abs2, (E' * c) ./ sqrt.(w)) / sum(abs2, c); end
end
"""Mean, spectra and jackknife error over segments of the files of case k; bands of frequency `bs` (index ranges)."""
function simulated(k, bs; nseg=256)
    fl = filter(isfile, [joinpath(ENV["NC_CACHE"], "twa", "case$(k)_$n.jls") for n in 1:99]); X = Any[]; I = zeros(0, 0)
    for f in fl; d = deserialize(f); c = d.counts; L = size(c, 1) ÷ 4; for j in 0:3; push!(X, spectra(c[j*L+1:(j+1)*L, :], d.dt; nseg)); end; end
    Im = mean(x.I for x in X); st(Y) = (J = mean(y.I for y in Y); [norm2(mean(mean(y.S[b, :, :]; dims=1)[1, :, :] for y in Y), J) for b in bs]); all = st(X); n = length(X)
    jk = [st(X[setdiff(1:n, j)]) for j in 1:n]; err = [sqrt.((n - 1) / n .* sum((x[b] .- all[b]) .^ 2 for x in jk)) for b in eachindex(bs)]; (; I=Im, f=[mean(X[1].f[b]) for b in bs], M=all, err, n)
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); Ps, st = branch(; β=1.84); bs = [2:3, 4:6, 7:12, 13:24, 25:48, 49:96]; res = Any[]
    for (k, c) in enumerate(CASES)
        q = prepare(Ps, st, c); any(n -> isfile(joinpath(ENV["NC_CACHE"], "twa", "case$(k)_$n.jls")), 1:99) || continue; local m = simulated(k, bs; nseg=512); va = iris_vacuum(q.s); va = c.probes == 2 ? [va...; va...] : [va...]; for M in m.M, j in eachindex(va); M[j, j] += va[j]; end; bare = linear(q.s, q.F, m.f)
        lights = [inner(q.s, ψ) for ψ in st]; j = argmin(abs.(lights .- m.I[end])); u = q.s
        d = ProbedSpot(spot(Ps[j]; β=1.84), st[j], u.ω, (r, θ) -> profile(:flat, 50.0)(r) * cis(KP * r * cos(θ)); gr_ratio=1 / X02); dressed = linear(d, m.I[1], m.f); fc = 10 .^ range(log10(0.02), log10(2.2), 14); push!(res, (; c, va, fc, cbare=linear(q.s, q.F, fc), cdressed=linear(d, m.I[1], fc), q.F, P=q.P / Ps[end], Pd=Ps[j] / Ps[end], sim=m, bare, dressed, inner0=inner(u)))
        println("\nvacuum of the iris: ", round.(va, digits=3)); @printf("point %d, %s, %d probe(s): flux %.0f asked, %.0f found; I_-k/I_k %.3f, linear %.3f; inner light %.0f, without probe %.0f (as P/P_TP = %.3f instead of %.3f)\n", c..., q.F, m.I[1], m.I[2] / m.I[1], bare[1][5], m.I[end], inner(u), Ps[j] / Ps[end], q.P / Ps[end])
        for (b, f) in enumerate(m.f)
            M, E = m.M[b], m.err[b]; @printf("  %.2f GHz  sim e_k %.2f±%.2f  e_-k %.2f±%.2f  cov %.2f±%.2f | bare %.2f %.2f %.2f | dressed %.2f %.2f %.2f", f, M[1, 1] - 1, E[1, 1], M[2, 2] - 1, E[2, 2], M[1, 2], E[1, 2], bare[b][1:3]..., dressed[b][1:3]...)
            c.probes == 2 && @printf(" | kx with conj. ky: sim %.2f±%.2f bare %.2f dressed %.2f", M[1, 4], E[1, 4], bare[b][4], dressed[b][4]); println()
        end
    end
    vs = let z = prepare(Ps, st, CASES[2]).s; iris_vacuum(ProbedSpot(z.rs, zero(z.ψ0), z.ω, (r, θ) -> profile(:flat, 50.0)(r) * cis(KP * r * cos(θ)); gr_ratio=1 / X02)); end
    m0 = simulated(0, bs; nseg=512); foreach(M -> M[1, 1] += vs[1], m0.M); println("\nvacuum of the iris, probe alone: ", vs[1]); println("\nprobe alone: e_k = ", [@sprintf("%.3f±%.3f", m0.M[b][1, 1] - 1, m0.err[b][1, 1]) for b in eachindex(bs)]); serialize(joinpath(ENV["NC_CACHE"], "twa_compare.jls"), (res, m0))
end
