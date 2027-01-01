# Stochastic simulation in two dimensions of the spot with its probes: truncated Wigner trajectories of the fluid and of the reservoir,
# with the photocurrents behind the iris and the pinholes. Nothing is linearised, and the probes act on the fluid and on the reservoir.
#
# Step: kinetic energy and drives (Fourier space, exact), then in each cell half of the interaction, the losses, the other half. The losses are a beam splitter,
#   out = s ψ − t ζ,  ψ → t ψ + s ζ,  t = e^{−κdt}, ζ the vacuum (1/2dx² per cell), so that the commutators are exact. `out` is split between the light
# (fraction p) and the reservoir (fraction q = γ_in/γ), with the vacuum a′ of the second port: light √p out − √q a′, reservoir √q out + √p a′.
# The reservoir counts the second and decays with its shot noise. a′ and the reservoir are updated every `M` steps (2 ps).
# Bath left out with respect to section 6 of the note: lattice phonons (see nc_twa_theory.jl for their size).
include("nc_spot_scan.jl")
using FFTW, Random, Statistics
const DET = PinholePair(KP, QPIN; iris=IRIS)
"""Iris and pinhole centred on (kx, ky), seen from the cells of the Cartesian grid `xs`, reduced to its few modes."""
function pinhole2d(xs, dx, kx, ky; d=DET, tol=1e-3)
    cells = [(x, y) for x in xs, y in xs][:]; keep = [clamp((d.iris - hypot(x...)) / dx + 0.5, 0, 1) for x in cells]; idx = findall(>(0), keep)
    pts = [(kx + q * cos(φ), ky + q * sin(φ), d.q / d.nq * q * 2π / 4d.nq) for q in ((1:d.nq) .- 0.5) .* d.q ./ d.nq for φ in 2π .* ((1:4d.nq) .- 0.5) ./ 4d.nq]
    E = [sqrt(w) * dx^2 * keep[i] / 2π * cis(-(a * cells[i][1] + b * cells[i][2])) for (a, b, w) in pts, i in idx]
    F = svd(E); r = count(>(tol * F.S[1]), F.S); idx, ComplexF32.(Diagonal(F.S[1:r]) * F.Vt[1:r, :])
end
"""
Trajectory of duration `t` (ps) from `ψ, nr`. `probes`: list of (kx, ky, amplitude), all of frequency `ω`; `S`: interaction over its nominal value.
Returns the photons per bin of one period 2π/ω behind the pinholes (kx, ky, sign) of `det`: `counts`, at the frequency of the beam (+ω or −ω; the light of the pump
averages to zero over the period), then those emitted inside the iris; `all`, at any frequency, the light of the pump included. `amps`: amplitudes (√photons per bin, vacuum 1/2) of the
modes `shapes` (one unit vector per pinhole, in the basis of `pinhole2d`), as a homodyne detection measures them. Also the final state.
"""
function trajectory(ψ, nr, P; t, ω, probes, det, S=0.16, β=1.84, δ=δ0, γ=γ0, noise=true, seed=1, L=144.0, dtmax=0.2, M=10, lifetime=436.0, gr_ratio=1 / X02, V=nothing, w=50.0, t0=0.0, shapes=nothing)
    K = ceil(Int, 2π / ω / (M * dtmax)); dt = 2π / ω / (K * M); N = size(ψ, 1); dx = L / N; xs = ((1:N) .- 0.5 .- N / 2) .* dx; ks = 2π .* fftfreq(N, 1 / dx); r = [hypot(a, b) for a in xs, b in xs]; rng = Xoshiro(seed)
    pol = spot_pol(; γ); g = S * pol.g; gr = gr_ratio * g; γr = 1 / lifetime; γin = β * γr / gr_ratio; D = DDN._radD(pol); v = noise ? 1 / 2dx^2 : 0.0
    λ = [-im * (D * (a^2 + b^2) - δ) for a in ks, b in ks]; src(μ) = (z = λ .+ im * μ; @. ifelse(abs(z) < 1e-9, dt + 0im, (exp(λ * dt) - cis(-μ * dt)) / z))
    f = profile(:flat, w).(r); Ek = ComplexF32.(exp.(λ .* dt)); Sp = ComplexF32.(-im * sqrt(P * turning(; β, δ=δ0, γ=γ0)[2] / g) .* fft(ComplexF64.(f)) .* src(0.0))
    Sω = ComplexF32.(-im .* fft(sum(A .* f .* [cis(a * x + b * y) for x in xs, y in xs] for (a, b, A) in probes)) .* src(ω))
    ab = [x > 65 ? 0.3 * ((x - 65) / 20)^2 : 0.0 for x in r]; tt = Float32.(exp.(-(γ / 2 .+ ab) .* dt)); ss = sqrt.(1 .- tt .^ 2); q = Float32.(γin ./ (γ .+ 2ab)); inn = Float32.(r .< IRIS)
    pins = [(pinhole2d(xs, dx, a, b)..., s) for (a, b, s) in det]; nb = round(Int, t / (K * M * dt)); out = zeros(Float64, nb, length(det) + 1); all = zeros(Float64, nb, length(det)); amps = zeros(ComplexF64, nb, shapes === nothing ? 0 : length(det))
    x = similar(ψ, ComplexF32); pf, pb = plan_fft!(x; flags=FFTW.MEASURE), plan_ifft!(x; flags=FFTW.MEASURE); ψ = ComplexF32.(ψ); nr = Float32.(nr)
    loop!(ψ, nr, out, all, amps, shapes, Ek, Sp, Sω, tt, ss, q, inn, V === nothing ? zeros(Float32, N, N) : Float32.(V), pins, pf, pb, rng, (; g, gr, γr, v, dt, M, K, ω, dx, nb, noise, t0))
    (; ψ, nr, counts=out, all, amps, dt=K * M * dt)
end
function loop!(ψ, nr, out, all, amps, shapes, Ek, Sp, Sω, tt, ss, q, inn, V, pins, pf, pb, rng, c)
    N = length(ψ); g, gr, h, v = Float32(c.g), Float32(c.gr), Float32(c.dt / 2), Float32(c.v); n0 = 2v; σ = sqrt(v / 2); dx2 = c.dx^2
    z = zeros(Float32, 2, N); cnt = zeros(Float32, N); Ot, Op, Om = (zeros(ComplexF32, N) for _ in 1:3); dr = Float32(1 - exp(-c.γr * c.M * c.dt)); iM = Float32(1 / sqrt(c.M)); ph = @. h * (gr * nr + V) - h * g * n0
    buf = [zeros(ComplexF32, length(p[1])) for p in pins]; res = [zeros(ComplexF32, size(p[2], 1)) for p in pins]; sumres = deepcopy(res); vac = [c.noise ? sum(abs2, p[2]) / dx2 / 2 : 0.0 for p in pins]; pmean = 1 .- q
    for d in 1:c.nb, b in (d-1)*c.K+1:d*c.K
        fill!(cnt, 0); fill!(Ot, 0); fill!(Op, 0); fill!(Om, 0)
        for m in 1:c.M
            t = c.t0 + ((b - 1) * c.M + m - 1) * c.dt; e = ComplexF32(cis(-c.ω * t)); u = ComplexF32(cis(c.ω * (t + c.dt))); uc = conj(u)
            pf * ψ; @inbounds @simd for i in 1:N; ψ[i] = Ek[i] * ψ[i] + Sp[i] + e * Sω[i]; end; pb * ψ
            c.noise && randn!(rng, z)
            @inbounds @simd for i in 1:N
                a = ψ[i]; φ = ph[i] + h * g * abs2(a); φ2 = φ * φ; a *= complex(1 - φ2 / 2 + φ2 * φ2 / 24, -φ * (1 - φ2 / 6 + φ2 * φ2 / 120))
                ζ = complex(σ * z[1, i], σ * z[2, i]); o = ss[i] * a - tt[i] * ζ; a = tt[i] * a + ss[i] * ζ
                φ = ph[i] + h * g * abs2(a); φ2 = φ * φ; ψ[i] = a * complex(1 - φ2 / 2 + φ2 * φ2 / 24, -φ * (1 - φ2 / 6 + φ2 * φ2 / 120))
                cnt[i] += abs2(o); Ot[i] += o; Op[i] += u * o; Om[i] += uc * o
            end
        end
        c.noise && randn!(rng, z)                            # a′: vacuum of the second port, one draw per bin
        tot = 0.0
        @inbounds @simd for i in 1:N; tot += inn[i] * pmean[i] * (cnt[i] - c.M * v); end
        for (j, (idx, E, s)) in enumerate(pins)
            O = s > 0 ? Op : Om; x = buf[j]; r = ComplexF32(σ * cis(s * c.ω * (c.t0 + (b - 0.5) * c.M * c.dt)))     # a′ in the frame of the beam
            @inbounds for (k, i) in enumerate(idx); x[k] = iM * sqrt(pmean[i]) * O[i] - sqrt(q[i]) * r * complex(z[1, i], z[2, i]); end
            mul!(res[j], E, x); all[d, j] += sum(abs2, res[j]) - vac[j]; sumres[j] .+= res[j]
            b == d * c.K && (out[d, j] = sum(abs2, sumres[j]) / c.K - vac[j]; shapes === nothing || (amps[d, j] = dot(shapes[j], sumres[j]) / sqrt(c.K)); fill!(sumres[j], 0))
        end
        out[d, end] += tot * dx2
        @inbounds @simd for i in 1:N; cnt[i] = q[i] * (cnt[i] - c.M * v) + 2iM * sqrt(q[i] * pmean[i]) * σ * (real(Ot[i]) * z[1, i] + imag(Ot[i]) * z[2, i]); end
        c.noise && randn!(rng, z)
        @inbounds @simd for i in 1:N
            nr[i] += cnt[i] - dr * nr[i] + ifelse(c.noise, sqrt(max(nr[i], 0f0) * dr / Float32(dx2)) * z[1, i], 0f0); ph[i] = h * (gr * nr[i] + V[i]) - h * g * n0
        end
    end
    ψ
end
"""Low-frequency spectral matrix of the photocurrents (units: photons/ps), by segments of `nseg` bins (Hann window, half overlap); rows of `f` in GHz."""
function spectra(counts, dt; nseg=256)
    K = size(counts, 2); w = [sinpi((i - 0.5) / nseg)^2 for i in 1:nseg]; out = Matrix{ComplexF64}[]; P = plan_rfft(zeros(nseg)); acc = zeros(ComplexF64, nseg ÷ 2 + 1, K, K); n = 0; m = vec(mean(counts; dims=1))
    for a in 1:nseg÷2:size(counts, 1)-nseg+1
        X = hcat((P * (w .* (counts[a:a+nseg-1, k] .- m[k])) for k in 1:K)...); for i in 1:K, j in 1:K; acc[:, i, j] .+= X[:, i] .* conj.(X[:, j]); end; n += 1
    end
    (; f=(0:nseg÷2) ./ (nseg * dt) .* 1e3, S=real.(acc) ./ (n * sum(abs2, w) * dt), n, I=m ./ dt)
end
"""State of the radial code on the Cartesian grid, for the interaction `S`: field and reservoir."""
function cartesian(ψ, rs; N=96, L=144.0, S=0.16, β=1.84, gr_ratio=1 / X02)
    gr = rs.grid; dx = L / N; xs = ((1:N) .- 0.5 .- N / 2) .* dx; itp(x) = (y = x / gr.dr + 0.5; k = clamp(floor(Int, y), 1, gr.N - 1); ψ[k] + (ψ[k+1] - ψ[k]) * (y - k))
    φ = [itp(hypot(a, b)) for a in xs, b in xs] ./ sqrt(S); φ, abs2.(φ) .* (β / gr_ratio)
end
