# Detected modes of the homodyne detection without probe (src/probed_planar.jl, planar_quadratures). `align`: displacement ±d of Gaussian local oscillators that gives the largest
# entanglement, for each probe wavevector (NC_CACHE/modes/align.jls, read by `lo_shift`). `compare`: along the higher branch at k = 0.2 µm⁻¹, entanglement with the apertures of the
# experiment, without pinholes (local oscillators in the profile of the beams of a weak probe, Gaussian ones of several waists and alignments), for the best pair of modes behind the
# iris, with a stop for the pump, and in the uniform fluid (NC_CACHE/modes/compare.jls).
include("nc_study_run.jl")
vacuum(s) = [h == 0 ? s.a[h+s.p.H+1] : zero(s.a[1]) for h in -s.p.H:s.p.H]
EN(s, det, shape; f=1.5e6) = beam_negativity(planar_quadratures(s.p, vacuum(s), s.ω, det; shape, f).σ)
gauss(s; w=WLO, d=0.0, iris=IRIS) = EN(s, pins(s.p; q=Inf, iris), gaussian_lo(s.p; w, d))
"""Displacement of the local oscillators with the largest entanglement: grid, then parabola through the three best points."""
function aligned(s; w=WLO, ds=-2.0:1.0:12.0)
    e = [gauss(s; w, d) for d in ds]; i = clamp(argmax(e), 2, length(ds) - 1); a, b, c = e[i-1], e[i], e[i+1]; d = ds[i] + step(ds) * (a - c) / (2 * (a - 2b + c)); (; d, e=gauss(s; w, d), e0=gauss(s; w))
end
"""Gaussian local oscillators with a stop of radius `q` (µm⁻¹) at the wavevector of the pump in the Fourier plane, behind the iris: the detected modes are the local oscillators without their part in the stop."""
function stopped(s; q=0.09, w=WLO, d=0.0, iris=IRIS, f=1.5e6)
    p = s.p; cell = p.dx^2 * DDN._fold(p); o = pins(p; q=Inf, iris); g = gaussian_lo(p; w, d); beams = Tuple{Int,Vector{ComplexF64}}[]; lost = Float64[]
    for h in (1, -1); u = DDN._harm(g, h); st = PlanarPinhole(p; q, iris, shift=(-h * p.k, 0.0), nq=12); all = o.E' * (o.E * u); v = all .- st.E' * (st.E * u); push!(lost, 1 - real(dot(u, v)) / real(dot(u, all))); v ./= sqrt(real(dot(u, v))); push!(beams, (h, v)); push!(beams, (h, im .* v)); end
    σ = real.(DDN._planar_spectrum(p, vacuum(s), s.ω, 2π * f * 1e-12, beams).S); for b in 1:4; σ[b, b] += 1 - sum(abs2, beams[b][2]) / cell; end; (; e=beam_negativity((σ + σ') / 2), lost)
end
"""Covariance of the quadratures (X, P of each mode of the beam at k, then at −k) of the orthonormal modes `V` (columns) behind the iris."""
function basiscov(s, V; f=1.5e6)
    p = s.p; cell = p.dx^2 * DDN._fold(p); beams = Tuple{Int,Vector{ComplexF64}}[]; for h in (1, -1), i in axes(V, 2); w = sqrt(cell) .* V[:, i]; push!(beams, (h, w)); push!(beams, (h, im .* w)); end
    σ = real.(DDN._planar_spectrum(p, vacuum(s), s.ω, 2π * f * 1e-12, beams).S); (σ + σ') / 2
end
"""4×4 covariance of the modes α (beam at k) and β (beam at −k), complex unit vectors in the basis."""
function pair(Σ, α, β)
    r = length(α); T = zeros(4, 4r)
    for i in 1:r; T[1, 2i-1] = real(α[i]); T[1, 2i] = imag(α[i]); T[2, 2i-1] = -imag(α[i]); T[2, 2i] = real(α[i]); T[3, 2r+2i-1] = real(β[i]); T[3, 2r+2i] = imag(β[i]); T[4, 2r+2i-1] = -imag(β[i]); T[4, 2r+2i] = real(β[i]); end
    T * Σ * T'
end
"""Pair of modes with the largest logarithmic negativity: first singular pair of ⟨A_i B_j⟩, then gradient steps. Modes within `band` (µm⁻¹) of ±k behind the iris."""
function bestpair(s; band=0.3, iris=IRIS, iters=300)
    F = svd(PlanarPinhole(s.p; q=band, iris, nq=12).E); r = count(>(0.5 * F.S[1]), F.S); V = Matrix(F.V[:, 1:r]); Σ = basiscov(s, V)
    A = [complex(Σ[2i-1, 2r+2j-1] - Σ[2i, 2r+2j], Σ[2i-1, 2r+2j] + Σ[2i, 2r+2j-1]) / 4 for i in 1:r, j in 1:r]; G = svd(A); x = [real(G.U[:, 1]); imag(G.U[:, 1]); real(G.V[:, 1]); -imag(G.V[:, 1])]
    unpack(x) = (a = complex.(x[1:r], x[r+1:2r]); c = complex.(x[2r+1:3r], x[3r+1:4r]); (a ./ norm(a), c ./ norm(c))); cost(x) = symplectic_min(pair(Σ, unpack(x)...); pt=true); c0 = cost(x); st = 0.3
    for _ in 1:iters
        g = [(y = copy(x); y[i] += 1e-5; (cost(y) - c0) / 1e-5) for i in 1:4r]; ng = norm(g); ng < 1e-7 && break
        while st > 1e-6; y = x .- st .* g ./ ng; c = cost(y); if c < c0; a, d = unpack(y); x = [real(a); imag(a); real(d); imag(d)]; c0 = c; st *= 1.5; break; end; st /= 2; end; st <= 1e-6 && break
    end
    α, β = unpack(x); u, v = V * α, V * β; X = [x for x in s.p.x, _ in s.p.y][:]; R = [hypot(x, y) for x in s.p.x, y in s.p.y][:]
    (; e=-log2(c0), modes=r, first=beam_negativity(pair(Σ, G.U[:, 1], conj.(G.V[:, 1]))), centre=(sum(X .* abs2.(u)), sum(X .* abs2.(v))), rms=(sqrt(sum(R .^ 2 .* abs2.(u))), sqrt(sum(R .^ 2 .* abs2.(v)))), conjugate=abs(sum(u .* v)))
end
"""Logarithmic negativity of the modes at ±k of the uniform fluid at the power `r`, all baths, every radiated photon detected."""
function uniform_en(r, k; β=1.84, f=1.5e6)
    p, gn = fluid(x_of_power(r; β); β, k, H=1); st = ProbedState(p, gn, 0.0; F1=0.0); H = p.H; N = 2H + 1; Ω = 2π * f * 1e-12; κ = DDN._γrad(p); w = zeros(ComplexF64, 4, 3N); j = 0
    for h in (1, -1), ph in (1.0, -im); j += 1; w[j, h+H+1] = ph; w[j, N+(-h+H+1)] = conj(ph); end
    y = w * ((-im * Ω * I - DDN._probed_matrix(p, st.a, st.ν; Ω)) \ Matrix{ComplexF64}(I, 3N, 3N)); P = Diagonal([ones(2N); zeros(N)]); Q, _ = DDN._probed_noise(st, Ω)
    σ = κ .* y * Q * y' + w * P * w' ./ 2 - κ / 2 .* (y * P * w' + (y * P * w')'); beam_negativity(real.(σ + σ') ./ 2)
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); dir = mkpath(joinpath(ENV["NC_CACHE"], "modes")); Ps, st = branch(; β=1.84); Pj = Ps[end]; up(P) = st[argmin(abs.(Ps .- P))]; state(r, k) = tuned(r * Pj, k, 0.01; a0=up(r * Pj), H=1, β=1.84)
    if "align" in ARGS
        T = Vector{Any}(undef, length(KSET)); Threads.@threads :greedy for (i, k) in collect(enumerate(KSET))
            a = aligned(state(2.0, k)); b = aligned(state(1.045, k)); T[i] = (; k, a.d, a.e, a.e0, near=b); @printf("k %.2f: d = %.2f µm, E_N %.3f (%.3f at d = 0) at P = 2; d = %.2f, E_N %.3f (%.3f) at 1.045\n", k, a.d, a.e, a.e0, b.d, b.e, b.e0); flush(stdout)
        end; serialize(joinpath(dir, "align.jls"), T)
    end
    if "compare" in ARGS
        R = [3.0, 2.5, 2.0, 1.75, 1.5, 1.35, 1.2, 1.1, 1.07, 1.045, 1.03, 1.02, 1.01]; T = Vector{Any}(undef, length(R)); d0 = lo_shift(KP)
        Threads.@threads :greedy for (i, r) in collect(enumerate(R))
            s = state(r, KP); q = (; r, experiment=EN(s, pins(s.p), s.a), probe=EN(s, pins(s.p; q=Inf), s.a), probe30=EN(s, pins(s.p; q=Inf, iris=30.0), s.a), waists=[(w, gauss(s; w, d=d0)) for w in (9.0, 12.0, 16.0, 20.0, 26.0, 34.0)],
                shifts=[(d, gauss(s; d=d0 + d)) for d in (-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0)], stop=stopped(s; d=d0), stop13=stopped(s; q=0.13, d=d0),
                best=bestpair(s), uniform=uniform_en(r, KP)); T[i] = q
            @printf("P %.3f: experiment %.3f | no pinhole, probe profile %.3f (iris 30: %.3f) | Gaussian %s | shifted %s | pump stop 0.09: %.3f (lost %.3f %.3f), 0.13: %.3f (lost %.3f %.3f) | best pair %.3f (%d modes, rms %.1f µm) | uniform %.3f\n", r, q.experiment, q.probe, q.probe30,
                join([@sprintf("%g: %.3f", x...) for x in q.waists], " "), join([@sprintf("%g: %.3f", x...) for x in q.shifts], " "), q.stop.e, q.stop.lost..., q.stop13.e, q.stop13.lost..., q.best.e, q.best.modes, q.best.rms[1], q.uniform); flush(stdout)
        end; serialize(joinpath(dir, "compare.jls"), T)
    end
end
