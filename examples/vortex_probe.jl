# A vortex of charge 4 in a driven polariton fluid, probed by a second laser focused next to its core.
#
# Which waves can the core of a vortex hold? The fluid turns fast close to the core, and a wave that is carried
# against the rotation can cost less energy than the fluid at rest: it responds below the pump frequency although its
# norm is positive. Such negative-energy waves were observed in Guerrero et al., PRL 135, 243801 (2025).
#   1. The pump, a Gaussian beam with four units of orbital angular momentum, sustains the vortex. Its stationary
#      state is computed in two dimensions, with the exciton reservoir following the density.
#   2. The probe, a weak spot of 3 µm centred 7 µm away from the axis, excites waves of many angular momenta at one
#      frequency. The field it creates is computed by integrating the full equation in time, at two probe frequencies.
#   3. The vortex is axisymmetric, so that each angular momentum also obeys a radial equation of its own. The radial
#      solver gives the spectrum for every m, and checks the two-dimensional simulation.
# The sample is that of Falque et al., PRL 135, 023401 (2025), with the reservoir shift β = 0.49 of the PRL on vortices;
# the pump (waist, detuning, intensity) is chosen for the example and is not that of the experiment.
#
#   julia -t 4 --project=examples examples/vortex_probe.jl          (about a minute on a laptop)
using DrivenDissipativeNoise, CairoMakie, FFTW, LinearAlgebra, Printf
FFTW.set_num_threads(Threads.nthreads())
out = mkpath(joinpath(@__DIR__, "output"))

sample = lkb_gaas_polariton(); ħ = sample.ħ
pol = Polariton(; ħ, m=sample.m, γ=sample.γ, g=0.01, ω0=0.0)      # in 2D g is in µm²/ps; it only sets the density scale
C, β = 4, 0.49                                                    # vortex charge; reservoir shift relative to g n
δ0 = 0.18 / ħ                                                     # detuning of the pump, ps⁻¹
waist, core = 45.0, 2.0                                           # µm
F0 = 1.75 * sqrt(δ0 / ((1 + β) * pol.g)) * pol.γ / 2                # above the bistability loop in the pumped region
envelope = GaussianEnvelope(waist)
Rwall = 70.0; absorber = RadialAbsorber(1.0, 55.0)                # absorbing layer beyond 55 µm

# 1. The stationary vortex, from the radial equation and then in two dimensions
rg = RadialGrid(Rwall; dr=0.1)
rs = radial_setup(pol, rg; C, δ0, F=r -> F0 * tanh(r / core)^C * envelope(r), β, absorber)
ψr = radial_steady_state(rs)
grid = Grid2D(2Rwall, 192)
s = make_setup(pol, grid; ωp=δ0, pump=VortexPump(; F0, C, r_p=core, envelope), wigner_shift=false)
s = remake(s; κ=s.κ .+ absorber_profile(grid, absorber, Rwall))
dt = 0.04
t1 = @elapsed vortex = reservoir_relax(s; β, u0=radial_to_cartesian(grid, rg.r, ψr, C), dt, tol=1e-8)
s, ψ0 = vortex.s, vortex.ψ
P = PolarProjector(grid, rg; rmax=40.0, upsample=4)
prof = ring_profiles(s, ψ0, P; C); J = eachindex(P.rs); nr = abs2.(ψr)
@printf("vortex: %.0f s; density, 2D against radial: %.1e of its maximum; ħgn = %.3f meV at r = 20 µm\n",
    t1, maximum(abs, prof.n .- nr[J]) / maximum(nr), ħ * pol.g * nr[findfirst(>=(20.0), rg.r)])

# 2. The probe spot, at a frequency below the pump and at one above
r0, σ, A = 7.0, 3.0, 1e-4 * F0
spot(r, θ) = A * exp(-(r^2 + r0^2 - 2r * r0 * cos(θ)) / σ^2)
r, θ = polar(grid)
ħωs = [-0.040, 0.250]                                             # meV, from the pump frequency
probes = [ArrayProbe(complex.(spot.(r, θ)), e / ħ) for e in ħωs]
protocol = Probe2DProtocol(; t_on=30.0, t_relax=160.0, nsamples=200, Δt=1.0, dt)
t2 = @elapsed tones = probe_tones(s, ψ0, probes; protocol)        # .plus: at the probe frequency; .minus: its conjugate

# 3. The same response from the radial equation of each m, for the part of the spot with angular momentum C + m
ms = -14:8; nθ = 128; θs = 2π .* (0:nθ-1) ./ nθ
bog = Dict(m => radial_bogoliubov(rs, ψr, m) for m in ms)
part(ℓ) = [sum(spot(x, a) * cis(-ℓ * a) for a in θs) / nθ for x in rg.r]
radial = [radial_response(bog[m], part(C + m), e / ħ) for m in ms, e in ħωs]
weight(u) = sum(2π .* P.rs .* rg.dr .* abs2.(u))                  # |u|² integrated over r < 40 µm
ring = [ring_response(P, tones.plus[:, :, b], tones.minus[:, :, b], C, m) for m in ms, b in eachindex(ħωs)]
W2 = weight.(getfield.(ring, :u)); W1 = [weight(x.u[J]) for x in radial]
for (b, e) in enumerate(ħωs)
    du = maximum(maximum(abs, ring[i, b].u .- radial[i, b].u[J]) for i in eachindex(ms)) / maximum(maximum(abs, x.u[J]) for x in radial[:, b])
    dv = maximum(maximum(abs, ring[i, b].v .- radial[i, b].v[J]) for i in eachindex(ms)) / maximum(maximum(abs, x.v[J]) for x in radial[:, b])
    @printf("probe at %+.3f meV: 2D against radial, all m: %.1e (probe frequency), %.1e (conjugate); strongest m = %d\n",
        e, du, dv, ms[argmax(W1[:, b])])
end
@printf("probes: %.0f s\n", t2)

# Spectrum in the core: response of each m to a probe covering the vortex, summed over 3 < r < 9 µm
ħω = -0.20:0.005:0.40; mmap = -12:4
mask = findall(x -> 3 <= x <= 9, rg.r)
S = zeros(length(mmap), length(ħω))
Threads.@threads for i in eachindex(mmap)
    b = radial_bogoliubov(rs, ψr, mmap[i]); f = [envelope(x) * tanh(x)^abs(C + mmap[i]) for x in rg.r]
    S[i, :] = [sum(rg.r[mask] .* abs2.(radial_response(b, f, e / ħ).u[mask])) for e in ħω]
end
for m in (-5, -4, -3)
    md = radial_eigs(bog[m], -0.05 / ħ - im * pol.γ / 2; howmany=8)
    j = argmin([md.norm[k] > 0.5 && radial_weight(md, k, 0, 12) > 0.5 ? real(md.ω[k]) : Inf for k in eachindex(md.ω)])
    @printf("m = %d: lowest wave of the core at %+.3f meV, damping %.2f γ/2, norm %+.2f, %.0f %% of its weight within 12 µm\n",
        m, ħ * real(md.ω[j]), -2imag(md.ω[j]) / pol.γ, md.norm[j], 100radial_weight(md, j, 0, 12))
end

# Figure
x = grid.x .- box_center(grid)[1]; y = grid.y .- box_center(grid)[2]
fig = Figure(size=(1500, 860), fontsize=15)
function panel!(pos, z, title; lim=40, kw...)
    ax = Axis(pos; title, xlabel="x (µm)", ylabel="y (µm)", aspect=DataAspect(), limits=(-lim, lim, -lim, lim))
    heatmap!(ax, x, y, z; kw...); ax
end
panel!(fig[1, 1], ħ * pol.g .* abs2.(ψ0), "interaction energy ħgn of the fluid"; colormap=:grays)
panel!(fig[1, 2], angle.(ψ0), "phase of the fluid"; colormap=:twilight, colorrange=(-π, π))
circle = [Point2f(r0 + σ * cos(a), σ * sin(a)) for a in range(0, 2π, 100)]
for (b, e) in enumerate(ħωs)
    z = real.(tones.plus[:, :, b]); c = maximum(abs, z)
    ax = panel!(fig[1, 2+b], z, @sprintf("probe at %+.2f meV: Re δψ", e); lim=30, colormap=:balance, colorrange=(-c, c))
    lines!(ax, circle; color=:black, linestyle=:dot)
end
ax = Axis(fig[2, 1:2]; xlabel="angular momentum m relative to the fluid", ylabel="ħω from the pump (meV)",
    title="waves at 3 < r < 9 µm: response to a wide probe of each m", xticks=mmap[1]:2:mmap[end])
heatmap!(ax, mmap, ħω, S; colormap=Reverse(:grays)); hlines!(ax, [0.0]; color=:black, linewidth=1)
hlines!(ax, ħωs; color=[:steelblue, :firebrick], linestyle=:dash)
for (b, col) in ((1, :steelblue), (2, :firebrick))
    axm = Axis(fig[2, 2+b]; xlabel="angular momentum m", ylabel="weight of the response", xticks=-12:4:8,
        title=@sprintf("probe at %+.2f meV: 2D (dots), radial (line)", ħωs[b]))
    lines!(axm, ms, W1[:, b] ./ maximum(W1[:, b]); color=:black)
    scatter!(axm, ms, W2[:, b] ./ maximum(W1[:, b]); color=col, markersize=11)
end
save(joinpath(out, "vortex_probe.png"), fig)
println("figure: ", joinpath(out, "vortex_probe.png"))
