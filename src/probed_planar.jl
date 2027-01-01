# Fluid at rest in two dimensions with a probe of any strength at (k, ω), and the intensity noise of the beams at (k, ω) and (−k, −ω) behind an iris and two pinholes.
# Counterpart in space of probed_uniform.jl; probed_radial.jl is its limit for a weak probe and a round spot.
#
#   ψ = Σ_h a_h(r) e^{ih(kx − ωt)},  |h| ≤ H,   i∂ₜa_h = [D(−i∇ + hk)² − δ − hω + V − iκ]a_h + g Σ_d n_d a_{h−d} + Σ_d G_d n_d a_{h−d} + F_h,
#
# n_d = Σ_j a_{j+d} a_j*, and G_d = g_r γ_in/(γ_r − idω) + lattice response at dω: the reservoir (and the lattice) follow each harmonic of the density.
# The envelopes a_h are smooth whatever k: finite differences of order 4. The same matrix 𝓜(Ω) of the fluctuations z = (δa_h, δa_h*) gives the Newton steps of the stationary
# state (Ω = 0) and the noise: δI_b(Ω) = v_b·z + direct vacuum, y_b = (−iΩ − 𝓜)^{-T} v_b, then one sum over the independent sources: vacuum of the light (A₁) and of the
# conversion into the reservoir (A₂), shot noise of the decay of the reservoir, lattice phonons, pump laser. Nothing but the fluctuations is linearised.
# Without potential the problem is even in y and half of the plane is enough.

"""
    ProbedPlane(; N, L, δ, γ, D, g, β, lifetime, gr_ratio, F, probe, k, V, nonradiative, n_x, bath, even, H=2, reservoir=(true, true, true))

Grid `N × N` of side `L` (µm) (`even`: upper half only), fluid parameters as in [`ProbedFluid`](@ref) with D = ħ/2m, pump profile `F(r)` and probe profile `probe(r)` (the amplitude of
the probe is an argument of [`solve_plane`](@ref)), probe wavevector `k`, harmonics up to `H`. `reservoir`: effects of the reservoir on the noise (loss of the polaritons converted, response to the density,
fluctuations of its population); without them it only shifts the energy. The stationary state must be computed with the three.
"""
struct ProbedPlane{B}
    N::Int
    M::Int
    dx::Float64
    x::Vector{Float64}
    y::Vector{Float64}
    δ::Float64
    γ::Float64
    D::Float64
    g::Float64
    γr::Float64
    γin::Float64
    gr::Float64
    k::Float64
    F::Vector{ComplexF64}
    P::Vector{ComplexF64}
    V::Vector{Float64}
    nonradiative::Float64
    n_x::Float64
    bath::B
    even::Bool
    H::Int
    reservoir::NTuple{3,Bool}
    D1::SparseMatrixCSC{Float64,Int}
    Δ::SparseMatrixCSC{Float64,Int}
end
function _fd(N, dx, even)
    M = even ? N ÷ 2 : N; I_, J_, V1, I2, J2, V2 = Int[], Int[], Float64[], Int[], Int[], Float64[]; id(i, j) = i + (j - 1) * N
    for j in 1:M, i in 1:N, s in -2:2
        c1 = (1 / 12, -2 / 3, 0.0, 2 / 3, -1 / 12)[s+3]; c2 = (-1 / 12, 4 / 3, -5 / 2, 4 / 3, -1 / 12)[s+3] / dx^2
        1 <= i + s <= N && (push!(I_, id(i, j)); push!(J_, id(i + s, j)); push!(V1, c1 / dx); push!(I2, id(i, j)); push!(J2, id(i + s, j)); push!(V2, c2))
        q = j + s; even && q < 1 && (q = 1 - q); 1 <= q <= M && (push!(I2, id(i, j)); push!(J2, id(i, q)); push!(V2, c2))
    end
    sparse(I_, J_, V1, N * M, N * M), sparse(I2, J2, V2, N * M, N * M)
end
function ProbedPlane(; N::Integer=66, L::Real=132.0, δ, γ, D, g, β, lifetime=436.0, gr_ratio=1 / 0.32, F, probe, k, V=nothing, nonradiative=0.0, n_x=0.0, bath=nothing, even=V === nothing, H::Integer=2, reservoir=(true, true, true))
    iseven(N) || throw(ArgumentError("N must be even")); dx = L / N; x = ((1:N) .- 0.5 .- N / 2) .* dx; y = even ? x[N÷2+1:end] : x; M = length(y); D1, Δ = _fd(N, dx, even)
    r = [hypot(a, b) for a in x, b in y][:]; γr = 1 / lifetime; v = V === nothing ? zeros(N * M) : vec(Float64.(V)); length(v) == N * M || throw(DimensionMismatch("potential and grid"))
    ProbedPlane(Int(N), M, dx, collect(x), collect(y), Float64(δ), Float64(γ), Float64(D), Float64(g), γr, β * γr / gr_ratio, gr_ratio * g, Float64(k), ComplexF64.(F.(r)), ComplexF64.(probe.(r)), v,
        Float64(nonradiative), Float64(n_x), bath, even, Int(H), reservoir, D1, Δ)
end
_fold(p::ProbedPlane) = p.even ? 2 : 1
# response of the potential seen by the polaritons to the harmonic of the density at the frequency z
_back(p::ProbedPlane, z) = (p.reservoir[2] ? p.gr * p.γin / (p.γr - im * z) : 0.0im) + (p.bath === nothing ? 0.0im : -im / 2 * _signed_shape(p.bath, z) * p.bath.strength * p.bath.ratio * p.g)
_mean(p::ProbedPlane, d, ω) = _back(p, d * ω) + (d == 0 && !p.reservoir[2] ? p.gr * p.γin / p.γr : 0.0)      # on the stationary state
_H(a) = length(a) ÷ 2
_harm(a, h) = abs(h) > _H(a) ? nothing : a[h+_H(a)+1]
function _products(a)
    T = Vector{ComplexF64}; n = Dict{Int,T}(); s = Dict{Int,T}(); m = length(a[1]); H = _H(a)
    for d in -2H:2H; n[d] = zeros(ComplexF64, m); s[d] = zeros(ComplexF64, m); end
    for i in -H:H, j in -H:H; n[i-j] .+= a[i+H+1] .* conj.(a[j+H+1]); s[i+j] .+= a[i+H+1] .* a[j+H+1]; end
    n, s
end
_kinetic(p, h) = -p.D .* p.Δ .- (2im * p.D * h * p.k) .* p.D1
function _residual(p::ProbedPlane, a, ω, A)                  # −i × (right-hand side of i∂ₜa_h)
    n, _ = _products(a); H = p.H; map(-H:H) do h
        R = _kinetic(p, h) * a[h+H+1] .+ (p.D * (h * p.k)^2 - p.δ - h * ω - im * p.γ / 2 .+ p.V) .* a[h+H+1]
        for j in -H:H; d = h - j; R .+= (p.g + _mean(p, d, ω)) .* n[d] .* a[j+H+1]; end
        h == 0 && (R .+= p.F); h == 1 && (R .+= A .* p.P); -im .* R
    end
end
"""Matrix 𝓜(Ω) of z = (δa_h, δa_h*), h = −H … H."""
function _planar_matrix(p::ProbedPlane, a, ω, Ω)
    n, s = _products(a); H = p.H; Q = 2H + 1; o = H + 1; B = Dict(d => _back(p, d * ω + Ω) for d in -2H:2H); blocks = Matrix{SparseMatrixCSC{ComplexF64,Int}}(undef, 2Q, 2Q)
    for h in -H:H, j in -H:H
        d0 = h - j; c = _mean(p, d0, ω); aa = (2p.g + c) .* n[d0]; ab = p.g .* s[h+j]; ba = p.g .* conj.(s[h+j]); bb = conj.((2p.g + c) .* n[d0])
        for d in -2H:2H
            u = _harm(a, h - d); u === nothing || (q = _harm(a, j - d); q === nothing || (aa = aa .+ B[d] .* u .* conj.(q)); q = _harm(a, j + d); q === nothing || (ab = ab .+ B[d] .* u .* q))
            u = _harm(a, h + d); u === nothing || (q = _harm(a, j - d); q === nothing || (ba = ba .+ B[d] .* conj.(u) .* conj.(q)); q = _harm(a, j + d); q === nothing || (bb = bb .+ B[d] .* conj.(u) .* q))
        end
        if h == j
            K = _kinetic(p, h); e = p.D * (h * p.k)^2 - p.δ - h * ω
            blocks[h+o, j+o] = -im .* K + spdiagm(0 => -im .* (aa .+ e .+ p.V) .- p.γ / 2); blocks[h+o+Q, j+o+Q] = im .* conj.(K) + spdiagm(0 => im .* (bb .+ e .+ p.V) .- p.γ / 2)
        else
            blocks[h+o, j+o] = spdiagm(0 => -im .* aa); blocks[h+o+Q, j+o+Q] = spdiagm(0 => im .* bb)
        end
        blocks[h+o, j+o+Q] = spdiagm(0 => -im .* ab); blocks[h+o+Q, j+o] = spdiagm(0 => im .* ba)
    end
    reduce(vcat, [reduce(hcat, blocks[i, :]) for i in 1:2Q])
end
function _planar_lu(p, a, ω, Ω)
    n = p.N * p.M; q = 4p.H + 2; perm = vec(permutedims(reshape(1:q*n, n, q))); A = -im * Ω * I - _planar_matrix(p, a, ω, Ω); lu(A[perm, perm]), perm
end

# the factors live outside of Julia's memory: freed at once, the garbage collector does not see their size
_free!(F) = (finalize(F.numeric); finalize(F.symbolic); nothing)
_drop!(cache) = (cache[] === nothing || _free!(cache[][1]); cache[] = nothing)

"""Iris of radius `iris` and pinhole of radius `q`, its centre displaced by `shift` (µm⁻¹) from the beam, seen from the envelope of a beam: the field behind them is `E*a` (photons/ps when squared).
`q = Inf`: the iris alone, for a homodyne detection in which the local oscillator selects the mode."""
struct PlanarPinhole
    E::Matrix{ComplexF64}
end
function PlanarPinhole(p::ProbedPlane; q, iris=Inf, nq=8, tol=1e-4, shift=(0.0, 0.0))
    p.even && shift[2] != 0 && throw(ArgumentError("a displacement along y needs the whole plane"))
    keep = [clamp((iris - hypot(a, b)) / p.dx + 0.5, 0, 1) for a in p.x, b in p.y][:]; X = [(a, b) for a in p.x, b in p.y][:]
    if isinf(q); idx = findall(>(0), keep); E = zeros(ComplexF64, length(idx), length(keep)); for (r, i) in enumerate(idx); E[r, i] = p.dx * sqrt(_fold(p)) * keep[i]; end; return PlanarPinhole(E); end
    pts = [(shift[1] + v * cos(φ), shift[2] + v * sin(φ), q / nq * v * 2π / 4nq) for v in ((1:nq) .- 0.5) .* q ./ nq for φ in 2π .* ((1:4nq) .- 0.5) ./ 4nq]
    e(a, b, i) = cis(-(a * X[i][1] + b * X[i][2])); E = [sqrt(w) * p.dx^2 * keep[i] / 2π * (p.even ? e(a, b, i) + e(a, -b, i) : e(a, b, i)) for (a, b, w) in pts, i in eachindex(X)]
    F = svd(E); r = count(>(tol * F.S[1]), F.S); PlanarPinhole(Diagonal(F.S[1:r]) * F.Vt[1:r, :])
end
_γ2(p::ProbedPlane) = p.reservoir[1] ? p.γin : 0.0
_κ0(p::ProbedPlane) = (1 - p.nonradiative) * (p.γ - _γ2(p))
planar_flux(p, d::PlanarPinhole, a, h) = _κ0(p) * sum(abs2, d.E * _harm(a, h))

"""
    solve_plane(p, a, ω, A; tol=1e-9, maxiter=40, cache=Ref{Any}(nothing))

Stationary state (a₋ₕ, …, aₕ) for the probe `A·probe(r)` at the frequency `ω`, by Newton's method from `a`. The factorised matrix
is kept in `cache` and used again, also by the next calls, as long as each step divides the residual by 3. Returns the state and whether it converged.
"""
function solve_plane(p::ProbedPlane, a, ω, A; tol=1e-9, maxiter=40, cache=Ref{Any}(nothing))
    a = [copy(x) for x in a]; m = p.N * p.M; scale = norm(p.F) + abs(A) * norm(p.P); R = _residual(p, a, ω, A); nr = norm(reduce(vcat, R))
    for _ in 1:maxiter
        nr < tol * scale && return a, true
        fresh = cache[] === nothing; fresh && (cache[] = _planar_lu(p, a, ω, 0.0)); F, perm = cache[]; rhs = reduce(vcat, [R; [conj.(x) for x in R]]); z = similar(rhs); z[perm] = F \ rhs[perm]; λ = 1.0
        while true
            b = [a[i] .+ λ .* z[(i-1)*m+1:i*m] for i in eachindex(a)]; Rb = _residual(p, b, ω, A); nb = norm(reduce(vcat, Rb))
            if !fresh && !(nb < nr / 3); _drop!(cache); nb < nr && ((a, R, nr) = (b, Rb, nb)); break; end
            if nb < (1 - λ / 4) * nr || λ < 1 / 128; nb > nr / 3 && _drop!(cache); a, R, nr = b, Rb, nb; break; end
            λ /= 2
        end
        isfinite(nr) || return a, false
    end
    a, nr < tol * scale
end

"""
Spectral matrix at Ω of the observables X_b = Σ_cells conj(w_b)·δout_h + c.c. (`beams`: list of (h, w)), without the vacuum that replaces the light stopped by the iris.
`slow`: sources at the frequency of the fluid (h = 0 and reservoir). `src`: linear forms, y the adjoint response.
"""
function _planar_spectrum(p::ProbedPlane, a, ω, Ω, beams)
    m = p.N * p.M; κ0 = _κ0(p); H = p.H; Q = 2H + 1; o = H + 1; nb = length(beams); F, perm = _planar_lu(p, a, ω, Ω); cell = p.dx^2 * _fold(p)   # the half plane holds the even part of the sources, of half the variance
    V = zeros(ComplexF64, 2Q * m, nb); for (b, (h, w)) in enumerate(beams); V[(h+o-1)*m+1:(h+o)*m, b] = sqrt(κ0) .* conj.(w); V[(h+o+Q-1)*m+1:(h+o+Q)*m, b] = sqrt(κ0) .* w; end
    Y = zeros(ComplexF64, 2Q * m, nb); Y[perm, :] = transpose(F) \ V[perm, :]; _free!(F); n, _ = _products(a); γ2 = _γ2(p); γ1 = p.γ - γ2; gn = p.reservoir[3] ? p.gr : 0.0
    src = map(1:nb) do b
        y = [Y[(i-1)*m+1:i*m, b] for i in 1:2Q]; hb, w = beams[b]
        q = Dict(d => begin                                   # derivative with respect to a potential at the harmonic d
            s = zeros(ComplexF64, m); for h in -H:H; u = _harm(a, h - d); u === nothing || (s .-= im .* y[h+o] .* u); u = _harm(a, h + d); u === nothing || (s .+= im .* y[h+o+Q] .* conj.(u)); end; s
        end for d in -2H:2H)
        ν = Dict(d => q[d] .* gn ./ (p.γr - im * (d * ω + Ω)) for d in -2H:2H); L = Vector{Vector{ComplexF64}}()
        for h in -H:H, c in (0, Q)                           # vacuum of the light: radiated, then lost; vacuum of the conversion
            dir = hb == h ? (c == 0 ? conj.(w) : w) : zeros(ComplexF64, m); yy = y[h+o+c]
            push!(L, (sqrt(κ0) .* yy .- dir) ./ sqrt(2)); push!(L, sqrt(γ1 - κ0) * sqrt((1 + 2p.n_x) / 2) .* yy)
            x = sqrt(γ2) .* yy; for d in -2H:2H; u = _harm(a, c == 0 ? h - d : h + d); u === nothing || (x = x .- sqrt(γ2) .* ν[d] .* (c == 0 ? conj.(u) : u)); end; push!(L, x ./ sqrt(2))
        end
        (; y, q, ν, L)
    end
    S = zeros(ComplexF64, nb, nb); slow = zeros(ComplexF64, nb, nb)
    for i in 1:nb, j in 1:nb
        dotc(u, v) = sum(u .* conj.(v)) / cell
        for l in eachindex(src[i].L); t = dotc(src[i].L[l], src[j].L[l]); S[i, j] += t; 6H + 1 <= l <= 6H + 6 && (slow[i, j] += t); end
        for d in -2H:2H, e in -2H:2H
            abs(d - e) > 2H && continue; νs = p.γin .* n[d-e] ./ (p.γr - im * (d - e) * ω); t = sum(src[i].ν[d] .* p.γr .* νs .* conj.(src[j].ν[e])) / cell; S[i, j] += t; d == e == 0 && (slow[i, j] += t)
        end
        p.bath === nothing || for d in -2H:2H; t = p.bath.strength * p.bath.ratio * p.g * _noise_shape(p.bath, d * ω + Ω) * dotc(src[i].q[d], src[j].q[d]); S[i, j] += t; d == 0 && (slow[i, j] += t); end
    end
    (; S, slow, src, n, cell)
end

"""
    planar_noise(p, a, ω, d::PlanarPinhole, d2=d; f=1.5e6)

Fluxes `I` (photons/ps, every radiated photon detected) of the beams at k and −k behind the iris and the pinholes `d` (at k) and `d2` (at −k), and spectral matrix `S` of their photocurrents at the frequency `f`
(Hz), the shot noise being `S = I`. `T_pump`: d I/d ln(pump power). `slow`: contribution of the sources at the frequency of the fluid (h = 0 and reservoir), and `forms` their linear forms per cell.
"""
function planar_noise(p::ProbedPlane, a, ω, d::PlanarPinhole, d2::PlanarPinhole=d; f=1.5e6)
    κ0 = _κ0(p); hs = (1, -1); H = p.H; out = [sqrt(κ0) .* _harm(a, h) for h in hs]; ds = (d, d2); w = [q.E' * (q.E * x) for (q, x) in zip(ds, out)]; I0 = [sum(abs2, q.E * x) for (q, x) in zip(ds, out)]          # δI = Σ_cells w* δout + c.c.
    (; S, slow, src, n, cell) = _planar_spectrum(p, a, ω, 2π * f * 1e-12, [(hs[b], w[b]) for b in 1:2])
    for b in 1:2; S[b, b] += I0[b] - sum(abs2, w[b]) / cell; end                                                              # vacuum that replaces the light stopped by the iris
    Tp = [real(sum(src[b].y[H+1] .* (-im .* p.F ./ 2) .+ src[b].y[3H+2] .* conj.(-im .* p.F ./ 2))) for b in 1:2]
    forms = [(src[b].L[6H+1:6H+6]..., src[b].ν[0] .* sqrt.(p.γin .* real.(n[0]))) for b in 1:2]
    (; I=I0, S=real.(S), slow=real.(slow), T_pump=Tp, forms, cell)
end

"""
    planar_quadratures(p, a, ω, d::PlanarPinhole; shape=a, f=1.5e6)

Covariance matrix `σ` (vacuum = 1) of the quadratures (X₁, P₁, X₂, P₂) of the beams at k and −k, measured by balanced homodyne detection with local oscillators at the frequencies of
the beams and in the profile of the light that the state `shape` sends through the pinholes: X is the amplitude of that light. `slow`: part of the sources at the frequency of the fluid;
`T_pump`: response of the quadratures to d ln(pump power). `n`: normally ordered occupations and `m` = |⟨A₁A₂⟩| of the two modes, without their mean value.
"""
function planar_quadratures(p::ProbedPlane, a, ω, d::PlanarPinhole; shape=a, f=1.5e6)
    H = p.H; beams = Tuple{Int,Vector{ComplexF64}}[]
    for h in (1, -1); e = d.E * _harm(shape, h); w = d.E' * e ./ norm(e); push!(beams, (h, w)); push!(beams, (h, im .* w)); end
    (; S, slow, src, cell) = _planar_spectrum(p, a, ω, 2π * f * 1e-12, beams); σ = real.(S); for b in 1:4; σ[b, b] += 1 - sum(abs2, beams[b][2]) / cell; end; σ = (σ + σ') / 2
    Tp = [real(sum(src[b].y[H+1] .* (-im .* p.F ./ 2) .+ src[b].y[3H+2] .* conj.(-im .* p.F ./ 2))) for b in 1:4]
    (; σ, slow=real.(slow), T_pump=Tp, n=(tr(σ[1:2, 1:2]) / 4 - 0.5, tr(σ[3:4, 3:4]) / 4 - 0.5), m=abs(complex(σ[1, 3] - σ[2, 4], σ[1, 4] + σ[2, 3])) / 4)
end
"""Covariance matrix after a detection of efficiency `η`, with the electronic noise `D` (units of the vacuum) per quadrature."""
lossy(σ, η; D=0.0) = η .* σ + (1 - η + D) * I
const _J2 = [0.0 1 0 0; -1 0 0 0; 0 0 0 1; 0 0 -1 0]
"""Smallest symplectic eigenvalue of `σ` (`pt`: after partial transposition). Physical states have ν ≥ 1; the two beams are entangled if and only if the one of the partial transpose is below 1."""
symplectic_min(σ; pt=false) = (T = Diagonal([1.0, 1, 1, pt ? -1 : 1]); minimum(abs.(eigvals(im .* _J2 * (T * σ * T)))))
"""Logarithmic negativity (bits) of the two beams."""
beam_negativity(σ) = max(0.0, -log2(symplectic_min(σ; pt=true)))
"""Lowest noise (vacuum = 1) of any combination of the quadratures of the two beams."""
beam_squeezing(σ) = eigmin(Symmetric(σ))
