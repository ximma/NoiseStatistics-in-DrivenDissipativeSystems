# Trajectories of nc_checks_run.jl against the planar theory, in bands of the analysis frequency: covariance matrix of the fields (lowest noise, E_N), noise of the intensities with a probe.
include("nc_checks_run.jl")
const FB = ((0.02, 0.1), (0.1, 0.4), (0.4, 1.2))                        # GHz
function blocks(k; nseg=512, nb=4, dir="checks")
    X = Any[]; for f in filter(isfile, [joinpath(ENV["NC_CACHE"], dir, "check$(k)_$n.jls") for n in 1:99]); d = deserialize(f); L = size(d.counts, 1) ÷ nb
        for j in 0:nb-1; r = j*L+1:(j+1)*L; a = d.amps[r, :]; Y = [2real.(a[:, 1]) 2imag.(a[:, 1]) 2real.(a[:, 2]) 2imag.(a[:, 2])]; q = spectra(Y, d.dt; nseg); push!(X, (; f=q.f, σ=q.S .* d.dt, c=spectra(d.counts, d.dt; nseg), d.vac, d.dt)); end; end
    X
end
function observables(X, b)
    σ = mean(dropdims(mean(x.σ[b, :, :]; dims=1); dims=1) for x in X); σ += Diagonal(X[1].vac[[1, 1, 2, 2]]); I = mean(x.c.I for x in X); S = mean(dropdims(mean(x.c.S[b, :, :]; dims=1); dims=1) for x in X)[1:2, 1:2] ./ sqrt.(I[1:2] * I[1:2]')
    (beam_squeezing(σ), beam_negativity(σ), S[1, 1] - 1 + X[1].vac[1], S[2, 2] - 1 + X[1].vac[2], S[1, 2], I[2] / I[1])
end
"""
Covariance matrix of the theory at `f` (GHz) as the trajectories record it: their amplitudes are averages over one period of the beat with the pump, which lets in, at f ≠ 0, a small part of the
light at the neighbouring multiples of the beat frequency (weights sinc²), first of all the noise at the frequency of the pump. A homodyne detection with an electronic filter does not.
"""
function recorded(s, base, f)
    f0 = abs(s.ω) / 2π * 1e3; w(x) = x == 0 ? 1.0 : (sinpi(x) / (π * x))^2; W = [w(f / f0 + n) for n in -2:2]
    sum(W[n+3] * planar_quadratures(s.p, base, s.ω, pins(s.p); shape=s.a, f=abs(f + n * f0) * 1e9).σ for n in -2:2) + (1 - sum(W)) * I
end
const FT = [0.001, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7, 1.0, 1.4]
"""
Noise of the intensities (e_k, e_−k, covariance) of the theory at the frequencies `fs` (GHz) with the resolution of the spectra of the trajectories: segments of duration `Ts` (ps) under a Hann
window. The spectrum falls by a factor 3 within 0.3 GHz near the turning point, so the resolution (0.03–0.06 GHz) and the average over the band matter.
"""
function resolved(s, fs, Ts)
    N = tmap(f -> nmat(planar_noise(s.p, s.a, s.ω, pins(s.p); f=f * 1e9)), FT); T = Ts * 1e-3; x = range(-6 / T, 6 / T, 241); t = range(0, 1, 401)[1:400] .+ 1 / 800
    K = [abs2(sum(sinpi.(t) .^ 2 .* cis.(2π * v * T .* t))) for v in x]; K ./= sum(K)
    map(((1, 1), (2, 2), (1, 2))) do (i, j); y = [n[i, j] for n in N]
        at(f) = (f = clamp(abs(f), FT[1], FT[end]); k = clamp(searchsortedlast(FT, f), 1, length(FT) - 1); y[k] + (y[k+1] - y[k]) * (f - FT[k]) / (FT[k+1] - FT[k])); [sum(K[m] * at(f + x[m]) for m in eachindex(x)) for f in fs]; end
end
tmap(g, v) = (o = Vector{Any}(undef, length(v)); Threads.@threads :greedy for i in eachindex(v); o[i] = g(v[i]); end; o)
if abspath(PROGRAM_FILE) == @__FILE__
    Sx = deserialize(joinpath(ENV["NC_CACHE"], "checks", "states.jls")); out = Any[]
    for (k, (c, s)) in enumerate(Sx)
        X = blocks(k); isempty(X) && continue; println("\n$(c.name): r = $(round(c.r, digits=3)), k = $(c.k), u = $(round(c.u, digits=1)) µW, S = $(c.S), $(length(X)) segments"); n = length(X); base = c.u > 0 ? s.a : [h == 0 ? s.a[h+s.p.H+1] : zero(s.a[1]) for h in -s.p.H:s.p.H]
        R = c.u > 0 ? resolved(s, X[1].f, 512 * X[1].dt) : nothing
        for (lo, hi) in FB
            b = findall(f -> lo <= f < hi, X[1].f); isempty(b) && continue; m = observables(X, b); J = [observables(X[setdiff(1:n, j)], b) for j in 1:n]; e = [sqrt((n - 1) / n * sum((x[i] - m[i])^2 for x in J)) for i in eachindex(m)]
            fs = range(lo, hi, 4); fm = [(a + b) / 2 for (a, b) in zip(fs[1:3], fs[2:4])]; σt = mean(planar_quadratures(s.p, base, s.ω, pins(s.p); shape=s.a, f=f * 1e9).σ for f in fm); σr = mean(recorded(s, base, f) for f in fm); th = [beam_squeezing(σt), beam_negativity(σt), beam_squeezing(σr), beam_negativity(σr)]
            @printf("  %.2f–%.2f GHz  noise %.3f ± %.3f (theory %.3f, as recorded %.3f)   E_N %.3f ± %.3f (theory %.3f, as recorded %.3f)", lo, hi, m[1], e[1], th[1], th[3], m[2], e[2], th[2], th[4])
            if c.u > 0; N = mean.(getindex.(R, Ref(b))); @printf("   e_k %.2f ± %.2f (%.2f)  e_−k %.2f ± %.2f (%.2f)  cov %.2f ± %.2f (%.2f)", m[3], e[3], N[1], m[4], e[4], N[2], m[5], e[5], N[3]); push!(out, (; c.name, c.u, lo, hi, m, e, th, N)); else; push!(out, (; c.name, c.u, lo, hi, m, e, th)); end; println()
        end
    end
    serialize(joinpath(ENV["NC_CACHE"], "checks", "compare.jls"), out)
end
