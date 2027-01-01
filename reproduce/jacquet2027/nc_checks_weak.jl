# Is the excess of the simulated noise over the linear theory near the turning point a non-linear effect? The check "probe, angle 0.5" again with an interaction 10 times weaker and the same
# product interaction × flux: the linear theory gives the same noise per photon, the fluctuations are √10 times smaller relative to the fluid. Files in NC_CACHE/checks_weak.
include("nc_checks_table.jl")
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); FFTW.set_num_threads(1); dir = mkpath(joinpath(ENV["NC_CACHE"], "checks_weak")); Sx = deserialize(joinpath(ENV["NC_CACHE"], "checks", "states.jls")); k = 8; c0, s = Sx[k]; c = merge(c0, (; S=0.1))
    q = setup(c, s); kw = (; ω=abs(s.ω), q.probes, q.det, c.S, q.V, q.shapes)
    Threads.@threads :greedy for n in 1:4
        file = joinpath(dir, "check$(k)_$n.jls"); isfile(file) && continue; a = trajectory(q.ψ, q.nr, s.P; t=3.0e4, kw..., seed=90000 + 100n); x = trajectory(a.ψ, a.nr, s.P; t=1.0e6, kw..., seed=90000 + n); serialize(file, (; k, n, x.counts, x.all, x.amps, x.dt, q.vac))
    end
    X = blocks(k; dir="checks_weak"); n = length(X); R = resolved(s, X[1].f, 512 * X[1].dt)
    for (lo, hi) in FB
        b = findall(f -> lo <= f < hi, X[1].f); m = observables(X, b); J = [observables(X[setdiff(1:n, j)], b) for j in 1:n]; e = [sqrt((n - 1) / n * sum((x[i] - m[i])^2 for x in J)) for i in eachindex(m)]; N = mean.(getindex.(R, Ref(b))); @printf("  %.2f–%.2f GHz  e_k %.2f ± %.2f (%.2f)  e_−k %.2f ± %.2f (%.2f)  cov %.2f ± %.2f (%.2f)\n", lo, hi, m[3], e[3], N[1], m[4], e[4], N[2], m[5], e[5], N[3])
    end
end
