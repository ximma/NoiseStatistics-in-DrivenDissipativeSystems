# Loop of the flat spot in two dimensions with the wedge (0.04 µeV/µm) and a random potential of given rms value and correlation length.
include("nc_loop.jl")
using FFTW, Random
const N2 = 128; const LBOX = 170.0; const DX = LBOX / N2; const XS = ((1:N2) .- 0.5 .- N2 / 2) .* DX; const KS = 2π .* fftfreq(N2, 1 / DX)
"""Potential (ps⁻¹): Gaussian disorder of rms `rms` (GHz) and correlation ⟨V(r)V(0)⟩ ∝ exp(−r²/ℓc²), wedge along x."""
function potential(rms, ℓc, seed; wedge=0.04e-3 / 0.6582)
    z = fft(randn(MersenneTwister(seed), N2, N2)) .* [exp(-(a^2 + b^2) * ℓc^2 / 8) for a in KS, b in KS]; V = real.(ifft(z)); V .-= mean(V); V .*= 2π * 1e-3 * rms / std(V)
    V .+ wedge .* XS
end
"""Quasi-static ramp through `Ps` with the potential `V`: light of the fluid at each power, and the density in units of δ/(g(1+β)) at the powers `snap`."""
function ramp2d(Ps, V; β=1.84, δ=δ0, γ=γ0, w=50.0, t=3000.0, dt=0.2, tol=3e-6, snap=())
    pol = spot_pol(; γ); Pt = turning(; β, δ=δ0, γ=γ0)[2]; Gn = (1 + β) * pol.g; r = [hypot(a, b) for a in XS, b in XS]; ab = [x > 65 ? 0.3 * ((x - 65) / 20)^2 : 0.0 for x in r]
    Fk = fft(ComplexF64.(profile(:flat, w).(r))); D = DDN._radD(pol); Lk = [-im * (D * (a^2 + b^2) - δ) - γ / 2 for a in KS, b in KS]; E = exp.(Lk .* dt); S = -im .* Fk .* (E .- 1) ./ Lk
    ψ = zeros(ComplexF64, N2, N2); pf, pb = plan_fft!(ψ), plan_ifft!(ψ); half() = (@. ψ *= cis(-(Gn * abs2(ψ) + V) * dt / 2) * exp(-ab * dt / 2)); out = Float64[]; pics = Dict{Float64,Matrix{Float64}}()
    for P in Ps
        A = sqrt(P * Pt / pol.g); n0 = 0.0
        for k in 1:round(Int, t / dt)
            half(); pf * ψ; @. ψ = E * ψ + A * S; pb * ψ; half()
            if k % 500 == 0; n1 = sum(abs2, ψ); abs(n1 - n0) < tol * n1 && break; n0 = n1; end
        end
        push!(out, sum(abs2, ψ) * DX^2); P in snap && length(out) > length(Ps) ÷ 2 && (pics[P] = Gn .* abs2.(ψ) ./ δ)
    end
    out, pics
end
jumps(Ps, up, dn) = (j(x) = argmax(diff(log.(x))); (sqrt(Ps[j(up)] * Ps[j(up)+1]), sqrt(Ps[j(dn)] * Ps[j(dn)+1]), exp(maximum(diff(log.(up)))), exp(maximum(diff(log.(dn))))))
function loop2d(V; Pmin, Pmax, step=1.03, kw...)
    Ps = Pmin .* step .^ (0:round(Int, log(Pmax / Pmin) / log(step))); n, pics = ramp2d([Ps; reverse(Ps)], V; kw..., snap=(Ps[end], Ps[end÷2])); K = length(Ps); (; Ps, up=n[1:K], dn=reverse(n[K+1:end]), pics)
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); FFTW.set_num_threads(1)
    cases = [(δG, rms, ℓc, s) for δG in (35, 26) for (rms, ℓc) in ((0.0, 4.0), (2.0, 4.0), (4.0, 4.0), (6.0, 4.0), (4.0, 8.0), (4.0, 2.0)) for s in 1:(rms == 0 ? 1 : 4)]; res = Vector{Any}(undef, length(cases))
    Threads.@threads :dynamic for i in eachindex(cases)
        (δG, rms, ℓc, s) = cases[i]; δ = 2π * δG * 1e-3; Pu = turning(; β=1.84, δ)[2] / turning(; β=1.84)[2]
        l = loop2d(potential(rms, ℓc, s); Pmin=0.8Pu, Pmax=2.8Pu, δ); res[i] = (cases[i], l); j = jumps(l.Ps, l.up, l.dn)
        c = [x for (P, q) in l.pics if P == l.Ps[end] for x in q[[hypot(a, b) < 35 for a in XS, b in XS]]]
        @printf("δ %d  rms %.0f GHz  ℓc %.0f µm  seed %d: down %.3f  up %.3f  ratio %.2f  steps ×%.1f ×%.1f  density rms inside 35 µm %.3f\n", cases[i]..., j[2] / Pu, j[1] / Pu, j[1] / j[2], j[3], j[4], std(c) / mean(c)); flush(stdout)
    end
    serialize(joinpath(get(ENV, "NC_CACHE", tempdir()), "loop2d.jls"), res)
end
