# What the disorder that narrows the loop does to the two beams: powers behind the pinholes, probe scattered elastically to −k, and
# response of the two beams to the pump power (the slow noise is a common modulation of the spot, proportional to this response).
include("nc_loop_disorder.jl")
const NPAD = 512; const KP2 = 2π .* fftfreq(NPAD, 1 / DX); const IR = [clamp((43.0 - hypot(a, b)) / DX + 0.5, 0, 1) for a in XS, b in XS]
"""Evolution of the stationary state to the power `P` (units of nc_spot.jl) from `ψ`."""
function settle(ψ, P, V; β=1.84, δ=δ0, γ=γ0, t=6000.0, dt=0.2, tol=1e-9)
    pol = spot_pol(; γ); Pt = turning(; β)[2]; Gn = (1 + β) * pol.g; r = [hypot(a, b) for a in XS, b in XS]; ab = [x > 65 ? 0.3 * ((x - 65) / 20)^2 : 0.0 for x in r]
    Fk = fft(ComplexF64.(profile(:flat, 50.0).(r))) .* sqrt(P * Pt / pol.g); D = DDN._radD(pol); Lk = [-im * (D * (a^2 + b^2) - δ) - γ / 2 for a in KS, b in KS]; E = exp.(Lk .* dt); S = -im .* Fk .* (E .- 1) ./ Lk
    ψ = copy(ψ); pf, pb = plan_fft!(ψ), plan_ifft!(ψ); half() = (@. ψ *= cis(-(Gn * abs2(ψ) + V) * dt / 2) * exp(-ab * dt / 2)); n0 = 0.0
    for k in 1:round(Int, t / dt)
        half(); pf * ψ; @. ψ = E * ψ + S; pb * ψ; half()
        k % 500 == 0 && (n1 = sum(abs2, ψ); abs(n1 - n0) < tol * n1 && break; n0 = n1)
    end
    ψ
end
"""Powers behind the pinholes for a probe at (KP, 0), frequency `ω`: at +k and −k, and the part of each at the frequency of the probe."""
function beams(ψ, ω, V; β=1.84, δ=δ0, γ=γ0, t=250.0, dt=0.1)
    pol = spot_pol(; γ); g = pol.g; D = DDN._radD(pol); r = [hypot(a, b) for a in XS, b in XS]; ab = [x > 65 ? 0.3 * ((x - 65) / 20)^2 : 0.0 for x in r]
    U = (2 + β) * g .* abs2.(ψ) .+ V; W = g .* ψ .^ 2; λ = sqrt.(complex.(U .^ 2 .- abs2.(W))); h = dt / 2; c, s = cos.(λ .* h) .* exp.(-ab .* h), sin.(λ .* h) ./ λ .* exp.(-ab .* h)
    La = [-im * (D * (a^2 + b^2) - δ - ω) - γ / 2 for a in KS, b in KS]; Lb = [im * (D * (a^2 + b^2) - δ + ω) - γ / 2 for a in KS, b in KS]; Ea, Eb = exp.(La .* dt), exp.(Lb .* dt)
    Sa = -im .* fft([profile(:flat, 50.0)(hypot(x, y)) * cis(KP * x) for x in XS, y in XS]) .* (Ea .- 1) ./ La; a, b = zeros(ComplexF64, N2, N2), zeros(ComplexF64, N2, N2); pf, pb = plan_fft!(a), plan_ifft!(a)
    function half(); @inbounds for i in eachindex(a); x, y = a[i], b[i]; a[i] = c[i] * x - im * s[i] * (U[i] * x + W[i] * y); b[i] = c[i] * y + im * s[i] * (U[i] * y + conj(W[i]) * x); end; end
    for _ in 1:round(Int, t / dt); half(); pf * a; pf * b; @. a = Ea * a + Sa; @. b = Eb * b; pb * a; pb * b; half(); end
    f(u) = (z = zeros(ComplexF64, NPAD, NPAD); z[1:N2, 1:N2] .= u .* IR; abs2.(fft(z))); A, B = f(a), f(conj.(b)); pin(X, s) = sum(X[i, j] for i in 1:NPAD, j in 1:NPAD if hypot(KP2[i] - s * KP, KP2[j]) < 0.075)
    (; pk=pin(A, 1) + pin(B, 1), pm=pin(A, -1) + pin(B, -1), el=pin(A, -1), fwm=pin(B, -1))
end
"""Frequency of the probe that maximises the light at +k."""
function tune(ψ, V; δ=δ0, kw...)
    x = max(1.05, mean(((1 + 1.84) * spot_pol().g .* abs2.(ψ) ./ δ)[[hypot(a, b) < 25 for a in XS, b in XS]])); B = x * δ / 2.84; A = (x - 1) * δ + B + εkin(KP); ω0 = sqrt(A^2 - B^2)
    ws = ω0 .* (0.7:0.15:1.45); q = [beams(ψ, w, V; δ, t=150.0, kw...).pk for w in ws]; i = clamp(argmax(q), 2, length(ws) - 1); a, b, c = q[i-1:i+1]; ws[i] + 0.15ω0 * clamp((a - c) / (2 * (a - 2b + c)), -1, 1)
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); FFTW.set_num_threads(1); rr = 1.03 .* DATA.P ./ DATA.P[1]
    cases = [(35, 0.0, 1), (26, 0.0, 1), (35, 4.0, 1), (35, 4.0, 2), (35, 4.0, 3), (35, 4.0, 4), (26, 2.0, 1), (26, 2.0, 2)]; res = Vector{Any}(undef, length(cases))
    Threads.@threads :dynamic for q in eachindex(cases)
        (δG, rms, s) = cases[q]; δ = 2π * δG * 1e-3; Pu = turning(; β=1.84, δ)[2] / turning(; β=1.84)[2]; V = potential(rms, 4.0, s); rms == 0 && (V .= 0)
        ψ = settle(zeros(ComplexF64, N2, N2), 3.2Pu, V; δ, t=1500.0); P = 2.2Pu; st = Dict{Float64,Matrix{ComplexF64}}(); Ps = Float64[]
        while true; φ = settle(ψ, P, V; δ); sum(abs2, φ) < 0.6sum(abs2, ψ) && length(Ps) > 0 && break; ψ = φ; push!(Ps, P); st[P] = φ; P *= 0.987; P < 0.6Pu && break; end
        Pd = Ps[end]; T = map(rr) do r
            j = argmin(abs.(Ps .- r * Pd)); j = clamp(j, 2, length(Ps) - 1); b0, b1, b2 = (w = tune(st[Ps[j]], V; δ); (beams(st[Ps[j]], w, V; δ), beams(st[Ps[j-1]], w, V; δ), beams(st[Ps[j+1]], w, V; δ))); d = log(Ps[j-1] / Ps[j+1])
            (b0.pk / b0.pm, b0.el / b0.pm, log(b1.pk / b2.pk) / d, log(b1.pm / b2.pm) / d)
        end
        res[q] = (Pd / Pu, T); println("done ", cases[q]); flush(stdout)
    end
    serialize(joinpath(get(ENV, "NC_CACHE", tempdir()), "probe2d.jls"), (cases, res)); println("powers r = ", round.(rr, digits=2), " times the power of the turning point")
    for (c, (Pd, T)) in zip(cases, res)
        println("\nδ $(c[1]) GHz, disorder $(c[2]) GHz, seed $(c[3]): turning point at ", round(Pd, digits=3)); for (n, i) in (("I_k/I_-k", 1), ("elastic share at −k", 2), ("dlnI_k/dlnP", 3), ("dlnI_-k/dlnP", 4)); println("   ", rpad(n, 20), join([@sprintf("%7.2f", t[i]) for t in T])); end
    end
end
