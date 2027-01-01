# Fluid in two dimensions with a probe of any strength: stationary state and noise of the conjugate beams (src/probed_planar.jl).
using DrivenDissipativeNoise, LinearAlgebra, Test
const DDNp = DrivenDissipativeNoise

@testset "noise of the probed plane" begin
    ħ = 0.6582; δ = 2π * 0.035; γ = 0.075 / ħ; β = 1.0; k = 0.25; gr_ratio = 2.0; lifetime = 40.0
    pol = Polariton(; ħ, m=1.35e-34 / 1.0546e-34 * ħ, γ, g=0.005 / ħ, ω0=0.0); gn = 1.2δ / (1 + β); F0 = sqrt(gn / pol.g * (((1 + β) * gn - δ)^2 + γ^2 / 4))
    shape(r) = exp(-(r / 22.0)^8); Fp(r) = F0 * shape(r); bath = PhononBath(; T=4.0)
    rs = radial_setup(pol, RadialGrid(50.0; dr=0.25); C=0, δ0=δ, β, F=Fp); ψ0 = radial_steady_state(rs)
    ω = bogoliubov_frequency(ProbedFluid(; δ, γ, G=1e-6, εk=kinetic(pol, k), ω=1.0, β), gn); itp(r) = (j = clamp(floor(Int, r / 0.25 + 0.5), 1, rs.grid.N - 1); t = r / 0.25 + 0.5 - j; (1 - t) * ψ0[j] + t * ψ0[j+1])
    plane(; N=50, L=80.0, H=2, scale=1.0, even=true) = ProbedPlane(; N, L, δ, γ, D=DDNp._radD(pol), g=pol.g, β, lifetime, gr_ratio, F=r -> scale * Fp(r), probe=shape, k, H, bath, even)
    start(p) = [h == 0 ? ComplexF64[itp(hypot(x, y)) for x in p.x, y in p.y][:] : zeros(ComplexF64, p.N * p.M) for h in -p.H:p.H]
    p = plane(); d = PlanarPinhole(p; q=0.1, iris=20.0); a, ok = solve_plane(p, start(p), ω, 1e-3 * F0); o = planar_noise(p, a, ω, d)
    norm2(S, I) = S ./ sqrt.(I * I')

    @testset "weak probe: radial theory" begin
        s = ProbedSpot(rs, ψ0, ω, (r, θ) -> shape(r) * cis(k * r * cos(θ)); lifetime, gr_ratio, nθ=64, bath); r = spot_noise(s, PinholePair(k, 0.1; iris=20.0); flux=o.I[1])
        @test ok
        @test o.I[2] / o.I[1] ≈ r.I[2] / r.I[1] rtol = 0.03
        @test norm2(o.S, o.I) ≈ norm2(r.pairs .+ r.slow, r.I) rtol = 0.03
        @test o.T_pump ./ o.I ≈ r.T_pump rtol = 0.05
    end

    @testset "strong probe" begin
        A = 0.12F0; b, okb = solve_plane(p, a, ω, A); J = [planar_flux(p, d, b, h) for h in (1, -1)]; n = planar_noise(p, b, ω, d; f=1.0)
        @test okb && n.I ≈ J
        # modulation of the pump: static change of the state
        e = 1e-3; I(x) = (q = plane(; scale=x); t = solve_plane(q, b, ω, A); [planar_flux(q, d, t[1], h) for h in (1, -1)])
        @test n.T_pump ≈ (I(1 + e / 2) .- I(1 - e / 2)) ./ 2e rtol = 1e-3
        # harmonics, and factorised matrix kept from another state
        q = plane(; H=3); c, _ = solve_plane(q, [[zero(b[1])]; b; [zero(b[1])]], ω, A); @test norm2(planar_noise(q, c, ω, d).S, J) ≈ norm2(planar_noise(p, b, ω, d).S, J) rtol = 5e-3
        cache = Ref{Any}(nothing); solve_plane(p, a, ω, 0.1F0; cache); @test solve_plane(p, a, ω, A; cache)[1] ≈ b rtol = 1e-7
        # half plane = whole plane
        w = plane(; even=false, N=40); h = plane(; N=40); dw, dh = PlanarPinhole(w; q=0.1, iris=20.0), PlanarPinhole(h; q=0.1, iris=20.0)
        sw, sh = solve_plane(w, start(w), ω, A)[1], solve_plane(h, start(h), ω, A)[1]; @test planar_noise(w, sw, ω, dw).S ≈ planar_noise(h, sh, ω, dh).S rtol = 1e-6
    end

    @testset "quadratures" begin
        A = 0.12F0; b, _ = solve_plane(p, a, ω, A); n = planar_noise(p, b, ω, d); q = planar_quadratures(p, b, ω, d)
        @test q.σ[[1, 3], [1, 3]] ≈ norm2(n.S, n.I) rtol = 1e-9            # intensity = amplitude quadrature
        @test q.T_pump[[1, 3]] ≈ n.T_pump ./ sqrt.(n.I) rtol = 1e-9
        @test symplectic_min(q.σ) ≥ 1 - 1e-9                              # uncertainty relation
        v = planar_quadratures(p, start(p), ω, d; shape=a); @test v.σ ≈ planar_quadratures(p, a, ω, d).σ rtol = 5e-3       # weak probe = no probe
        @test v.σ[1, 2] ≈ 0 atol = 0.02; @test symplectic_min(v.σ) ≥ 1 - 1e-9; @test beam_negativity(v.σ) > 0.05
        @test 0 < beam_negativity(lossy(v.σ, 0.2)) < beam_negativity(v.σ)
        # iris alone (the local oscillator selects the mode): limit of a wide pinhole, physical state, vacuum without interaction (below)
        o = PlanarPinhole(p; q=Inf, iris=20.0); wide = PlanarPinhole(p; q=1.2, iris=20.0, nq=24); @test planar_flux(p, o, a, 1) ≈ planar_flux(p, wide, a, 1) rtol = 0.02
        vo = planar_quadratures(p, start(p), ω, o; shape=a); @test symplectic_min(vo.σ) ≥ 1 - 1e-9; @test beam_negativity(vo.σ) > 0.05
        # without interaction the light is in its vacuum state
        l = ProbedPlane(; N=50, L=80.0, δ, γ, D=p.D, g=1e-14, β, lifetime, gr_ratio, F=Fp, probe=shape, k); e, _ = solve_plane(l, [zeros(ComplexF64, 1250) for _ in 1:5], ω, A)
        @test planar_quadratures(l, e, ω, d; shape=a).σ ≈ I rtol = 1e-8
        @test planar_quadratures(l, e, ω, o; shape=a).σ ≈ I rtol = 1e-8
        # reservoir: its effects one by one; a frozen one is a potential, so that the state stays physical
        sw(f) = DDNp.ProbedPlane((x === :reservoir ? f : getfield(p, x) for x in fieldnames(ProbedPlane))...); E(f) = beam_negativity(planar_quadratures(sw(f), a, ω, d).σ)
        fr = sw((false, false, false)); @test symplectic_min(planar_quadratures(fr, a, ω, d).σ) ≥ 1 - 1e-9
        @test maximum(norm, DDNp._residual(fr, start(p), ω, 0.0) .- DDNp._residual(p, start(p), ω, 0.0)) < 1e-12
        @test E((false, false, false)) > E((true, false, false)) > E((true, true, true))
    end
end
