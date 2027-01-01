# Noise correlations of the conjugate modes at ±k (Falque, PhD thesis, tel-05238306, chapter 6): data read from the figures
# and parameters of the fluid. Shared by the nc_*.jl scripts (see README.md in this folder).
using DrivenDissipativeNoise, LinearAlgebra, Printf, Serialization
# Detected modes of the homodyne detection. Default: iris and pinholes of the experiment, local oscillators in the profile of the beams of a weak probe behind them.
# NC_MODES=open: no pinholes, Gaussian local oscillators (nc_study.jl, `gaussian_lo`); the results go to the cache folders with the suffix _open.
const OPEN = get(ENV, "NC_MODES", "") == "open"; cachedir(name) = joinpath(ENV["NC_CACHE"], name * (OPEN ? "_open" : ""))

# Figs. 6.10 and 6.11, from the coordinates of the markers in the PDF. Pump power in the units of the figure
const DATA = (
    P=[2.222, 2.566, 2.893, 3.194, 3.459, 3.679],
    noise_k=[-64.58, -66.15, -67.94, -68.19, -68.36, -68.48],          # dBm, dark noise included
    noise_mk=[-73.39, -73.37, -73.40, -73.27, -73.27, -73.26],
    excess_k=[5.99, 2.22, 0.68, 0.39, 0.33, 0.28],                     # (noise − SQL)/SQL
    excess_mk=[2.73, 1.48, 1.15, 1.14, 1.18, 1.19],
    C=[0.612, 0.308, 0.107, 0.100, 0.057, 0.022])
const DARK = -74.4                                                     # dBm
const SLOPE = 1.97e-6                                                  # Fig. 6.6: shot noise (mW) per mW of light
const PHOTON = 6.626e-34 * 2.998e8 / 0.836e-6                          # J
lin(x) = 10.0^(x / 10)
"""Covariance of the photocurrents normalised to √(I₁I₂), from C and the excess noises."""
covariance(d=DATA) = d.C .* sqrt.((1 .+ d.excess_k) .* (1 .+ d.excess_mk))
"""Detected powers (mW) of the two beams, from the noise without the dark noise, the excess noise and the calibration."""
detected_power(d=DATA) = ((lin.(d.noise_k) .- lin(DARK)) ./ (1 .+ d.excess_k) ./ SLOPE, (lin.(d.noise_mk) .- lin(DARK)) ./ (1 .+ d.excess_mk) ./ SLOPE)
photons_per_ps(mW) = mW * 1e-3 / PHOTON * 1e-12

# fluid: detuning of the thesis; linewidth and mass from the dispersion relation of Fig. 6.5(a); X₀² from the mass
const δ0 = 2π * 35e-3; const γ0 = 2π * 18.1e-3; const KP = 0.2; const MASS = 1.35e-34; const X02 = 0.75
const AREA = π * 50.0^2; const ħg = 0.0101 * X02^2                      # µm², meV µm²
εkin(k) = 1.0546e-34 / MASS * k^2 / 2                                   # ps⁻¹ (ħ/m in µm²/ps has the same value as in m²/s × 10⁰)
"""Fluid with interaction energy x·δ/(1+β): x = 1 at the turning point of the uniform fluid without losses."""
function fluid(x; β, T=4.0, n_x=0.0, nonradiative=0.0, gr_ratio=1 / X02, δ=δ0, γ=γ0, lifetime=436.0, area=AREA, k=KP, H=3)
    gn = x * δ / (1 + β); q = (; δ, γ, G=ħg / 0.6582 / area, εk=εkin(k), β, lifetime, gr_ratio, H, nonradiative, n_x, bath=T === nothing ? nothing : PhononBath(; T))
    p = ProbedFluid(; q..., ω=bogoliubov_frequency(ProbedFluid(; q..., ω=1.0), gn))
    p, gn
end
pump_power(x; β, δ=δ0, γ=γ0) = (gn = x * δ / (1 + β); gn * (((1 + β) * gn - δ)^2 + γ^2 / 4))
"""Turning point of the uniform fluid: x and pump power."""
function turning(; β, δ=δ0, γ=γ0)
    n = (2δ + sqrt(δ^2 - 3γ^2 / 4)) / 3; x = n / δ; (x, pump_power(x; β, δ, γ))
end
function x_of_power(r; β, δ=δ0, γ=γ0)                                   # r = P/P_turning ≥ 1
    xt, Pt = turning(; β, δ, γ); lo, hi = xt, 4.0
    for _ in 1:100; c = (lo + hi) / 2; pump_power(c; β, δ, γ) < r * Pt ? (lo = c) : (hi = c); end
    hi
end
"""State with the detected flux `Ik` (photons/ps) in the beam at +k for the efficiency `η`."""
function state_for_flux(p, gn, Ik, η)
    n1 = Ik / η / p.γ
    for _ in 1:30
        st = ProbedState(p, gn, n1); I1 = beam_noise(st, η).I[1]
        abs(I1 / Ik - 1) < 1e-6 && return st
        n1 *= Ik / I1
    end
    error("flux not reached")
end
