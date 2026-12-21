# Exciton–photon model and dynamic reservoir. Runs on its own
# (`julia --project test/test_excitonphoton.jl`) or from runtests.jl.
using DrivenDissipativeNoise, Test, FFTW, Statistics, LinearAlgebra

@testset "exciton–photon model and dynamic reservoir" begin
    ep = ddgpe_sample()                          # ddGPE examples/physical_constants.py, ħ = 0.654
    lr = lp_reduction(ep)
    ħ = ep.ħ
    rel(a, b) = abs(a - b) / abs(b)

    @testset "parameters and LP reduction" begin
        @test isapprox(ep.ωX, 2269.78593; atol=1e-5) && isapprox(ep.ωC0, 2267.21713; atol=1e-5) && isapprox(ep.Ω, 3.876147; atol=1e-6)
        @test isapprox(ep.g0, 0.0152905; rtol=1e-5) && isapprox(ep.γX, 2.29358e-3; rtol=1e-5) && isapprox(ep.γC, 0.162888; rtol=1e-5)
        @test isapprox(ep.γin, 3.85177e-4; rtol=1e-5) && ep.γr == ep.γX
        @test isapprox(lr.X02, 0.342729; rtol=1e-5) && isapprox(lr.X0, 0.585431; rtol=1e-5) && isapprox(lr.C0, 0.810723; rtol=1e-5)
        @test isapprox(ħ * lr.ω_LP0, 1480.929452; atol=1e-6) && isapprox(lr.ω_LP0, 2264.418123; atol=1e-6)
        @test isapprox(ħ * lr.γ_LP, 0.070533; rtol=1e-5) && isapprox(lr.γ_LP, 0.107849; rtol=1e-5)
        @test ħ * lp_reduction(ep; reservoir=true).γ_LP ≈ 0.070785 rtol = 1e-5
        @test all(isapprox(ħ * lp_loss(ep, k), v; rtol=2e-4) for (k, v) in zip((0.25, 0.5, 1, 1.5), (0.06997, 0.06823, 0.06083, 0.04778)))
        @test isapprox(lr.g_LP, 1.79607e-3; rtol=1e-5) && isapprox(lr.g_r, 5.24050e-3; rtol=1e-5)
        @test isapprox(lr.m_over_ħ, 0.489204; rtol=1e-6) && isapprox(lr.m_LP, 0.319939; rtol=1e-5) && isapprox(lr.mC_over_ħ, 0.321540; rtol=1e-5)
        @test lp_reduction(ddgpe_sample(; ħ=0.6582, keep_rates=true)).m_LP ≈ 0.321994 rtol = 1e-5
        @test ddgpe_sample(; ħ=0.6582, keep_rates=true).ωX == ep.ωX               # rates are the invariant
        @test isapprox(lr.F_LP_over_F, 0.810723; rtol=1e-5) && isapprox(hopfield(ep, 1.5^2)[2], 0.6638; rtol=1e-4)
        @test isapprox(lr.nr_over_n, 0.16794; rtol=1e-4) && lr.β ≈ 0.49
        # lossless LP kinetic energy (µeV) and the non-parabolic LP kinetic term of `Polariton`
        for (k, e, d) in ((0.25, 41.605, 0.001), (0.5, 164.33, 0.014), (1.0, 622.26, 0.20), (1.5, 1260.70, 0.78))
            @test isapprox(1e3ħ * lp_kinetic(ep, k), e; atol=0.01)
            @test isapprox(1e3ħ * (kinetic(lr.pol, k) - lp_kinetic(ep, k)), d; atol=0.005)
        end
        # the lossy LP resonance lies 0.12 µeV above the lossless ω_LP0
        @test 1e3ħ * (lr.ω_LP - lr.ω_LP0) ≈ 0.1163 atol = 1e-3
        @test abs(lr.C_eff / lr.C0 - (1 + 3.22e-5 + 3.370e-3im)) < 1e-6
        # homogeneous turning points (exact exciton–photon model, §3)
        for (Δ, kp, Fu, Fd) in ((0.13, 0.0, 1.0814, 0.7580), (0.15, 0.0, 1.3134, 0.8298), (0.20, 2π * 10 / 257.0039, 1.4207, 0.8484))
            tp = ep_turning_points(ep, lr.ω_LP0 + Δ / ħ; kp)
            @test isapprox(tp.F[1], Fu; atol=1e-4) && isapprox(tp.F[2], Fd; atol=1e-4)
        end
        # LP model with g_LP, γ_LP and C0 (§3; at k_p ≠ 0 the doc's LP column uses γ_LP(k_p) and C_{k_p})
        for (Δ, kp, Fu, Fd) in ((0.13, 0.0, 1.0762, 0.6930), (0.15, 0.0, 1.3079, 0.7463), (0.20, 0.24448, 1.4374, 0.7691))
            p = Polariton(; ħ, m=lr.m_LP, γ=lp_loss(ep, kp), g=lr.g_LP, ω0=lr.ω_LP0)
            δ = Δ / ħ - lp_kinetic(ep, kp)
            F = sqrt.(pump_intensity.(Ref(p), δ, turning_points(p, δ))) ./ hopfield(ep, kp^2)[2]
            @test isapprox(F[1], Fu; atol=1e-4) && isapprox(F[2], Fd; atol=1e-4)
        end
    end

    @testset "(e) ddGPE linear step H' = U diag(λ) U" begin
        ωp = lr.ω_LP0 + 0.15 / ħ
        H, Hd = ep_linear_matrix(ep, ωp, 0.0), ep_linear_matrix(ep, ωp, 0.0; propagator=:ddgpe)
        D = 1e3ħ .* (Hd .- H)                                                  # µeV, §1
        @test isapprox(D[1, 1], -0.04 - 23.66im; atol=0.01) && isapprox(D[2, 2], 0.04 + 23.66im; atol=0.01)
        @test isapprox(D[1, 2], -0.11 + 7.84im; atol=0.01) && D[1, 2] == D[2, 1]
        D15 = 1e3ħ .* (ep_linear_matrix(ep, ωp, 1.5^2; propagator=:ddgpe) .- ep_linear_matrix(ep, ωp, 1.5^2))
        @test isapprox(imag(D15[1, 1]), -25.9; atol=0.05) && isapprox(D15[1, 2], -0.13 - 3.10im; atol=0.01)
        @test isapprox(-2e3ħ * imag(Hd[1, 1]), 48.8; atol=0.05) && isapprox(-2e3ħ * imag(Hd[2, 2]), 59.2; atol=0.1)
        @test sort(eigvals(Matrix(Hd)); by=real) ≈ collect(ep_eigenvalues(ep, 0.0) .- ωp) rtol = 1e-12   # same eigenvalues
        # equal losses: H' = H
        epe = ExcitonPhoton(; ħ, ωX=ep.ωX, ωC0=ep.ωC0, Ω=ep.Ω, g0=ep.g0, γX=0.1, γC=0.1, kz=ep.kz)
        for k2 in (0.0, 1.0, 4.0)
            @test maximum(abs, ep_linear_matrix(epe, ωp, k2; propagator=:ddgpe) .- ep_linear_matrix(epe, ωp, k2)) < 1e-13
        end
        # time stepping: equal losses give the same run; unequal ones the analytic H' state
        g = Grid(20.0, 8)
        F = 1.6
        for (e, same) in ((epe, true), (ep, false))
            sts = Dict(p => ep_homogeneous_states(e, ωp, F; propagator=p)[end] for p in (:exact, :ddgpe))
            u0 = (fill(sts[:exact].X, g.N), fill(sts[:exact].C, g.N))
            runs = Dict(p => ep_evolve(ep_setup(e, g; ωp, F, propagator=p), u0, (0.0, 1500.0); dt=0.005) for p in (:exact, :ddgpe))
            Xe, Xd = runs[:exact].X[1, end], runs[:ddgpe].X[1, end]
            if same
                @test abs(Xe - Xd) < 1e-12 * abs(Xe)
            else
                @test rel(Xd, sts[:ddgpe].X) < 4e-5 && rel(runs[:ddgpe].C[1, end], sts[:ddgpe].C) < 4e-5   # O(dt²) splitting
                ΔX = sts[:ddgpe].X - sts[:exact].X                                     # expected model difference
                @test abs(ΔX) > 1e-3 * abs(Xe)
                @test abs((Xd - Xe) - ΔX) < 0.02abs(ΔX)
            end
        end
    end

    @testset "drive convention (linear oscillator)" begin
        e0 = ExcitonPhoton(; ħ, ωX=ep.ωX, ωC0=ep.ωC0, Ω=ep.Ω, g0=0.0, γX=ep.γX, γC=ep.γC, kz=ep.kz)
        g = Grid(10.0, 4)
        ωp, ω, A = lr.ω_LP0 + 0.1, -0.3, 0.7
        s = ep_setup(e0, g; ωp, drives=PhotonDrive(fill(A + 0im, g.N), t -> cis(-ω * t)))
        r = ep_evolve(s, nothing, (0.0, 600.0); dt=0.002)
        H = Matrix(ep_linear_matrix(e0, ωp, 0.0))
        a = (ω * I - H) \ [0, A]                     # i∂ψ = Hψ + F e^{−iωt}: ψ = (ω − H)⁻¹ F e^{−iωt}
        @test isapprox(r.X[1, end], a[1] * cis(-ω * r.t[end]); rtol=1e-6)
        @test isapprox(r.C[1, end], a[2] * cis(-ω * r.t[end]); rtol=1e-6)
    end

    @testset "(c) homogeneous steady state on the bistability curve" begin
        ωp = lr.ω_LP0 + 0.15 / ħ
        g = Grid(20.0, 8)
        errs = Dict{Float64,Float64}()
        for dt in (0.01, 0.005)
            e = 0.0
            for F in (0.5, 1.0, 1.6), st in ep_homogeneous_states(ep, ωp, F)[[1, end]]
                s = ep_setup(ep, g; ωp, F)
                r = ep_relax(s; dt, u0=(fill(1.01st.X, g.N), fill(st.C, g.N)), tol=1e-12, Δt_check=5.0, T_max=4000.0)
                @test r.converged && std(abs2.(r.X)) < 1e-12
                nX, nC = abs2(r.X[1]), abs2(r.C[1])
                e = max(e, rel(nX, abs2(st.X)), rel(ep_pump_intensity(ep, ωp, nX), F^2),
                    rel(nC, nX * abs2(ep.ωX - ωp - im * ep.γX / 2 + ep.g0 * nX) / ep.Ω^2))
            end
            errs[dt] = e
        end
        @test errs[0.005] < 5e-5 && 3.5 < errs[0.01] / errs[0.005] < 4.5          # O(dt²)
        # 2D: from the empty cavity with an overshoot of the drive, onto the upper branch at F = 1
        g2 = Grid2D(16.0, 8)
        up = ep_homogeneous_states(ep, ωp, 1.0)[end]
        s2 = ep_setup(ep, g2; ωp, drives=PhotonDrive(fill(1.0 + 0im, 8, 8), t -> 1 + 2exp(-t / 30)))
        r2 = ep_relax(s2; dt=0.005, tol=1e-12, Δt_check=5.0, T_max=4000.0, t_min=300.0)
        @test r2.converged && maximum(abs, r2.X .- up.X) < 4e-5abs(up.X) && maximum(abs, r2.C .- up.C) < 4e-5abs(up.C)
    end

    @testset "(a) two-branch Bogoliubov dispersion (step map, extrapolated in dt)" begin
        # Linearised step map in the basis (a_X, a_C, b̄_X, b̄_C) of δψ = a e^{iqx} + conj(b̄) e^{−iqx},
        # by central differences of the full nonlinear step; ω = i log(μ)/(n dt).
        ωp = lr.ω_LP0 + 0.15 / ħ
        F = 1.6                                                                   # monostable, gn ≈ 0.7 meV
        g = Grid(50.0, 32); x = g.x
        proj(v, q) = sum(v .* cis.(-q .* x)) / length(x)
        function stepmap(s, X0, C0, q, dt, nst; ε=1e-6)
            M = zeros(ComplexF64, 4, 4)
            for col in 1:4
                out = map((1, -1)) do sg
                    a = zeros(ComplexF64, 4); a[col] = sg * ε
                    st = ep_stepper(s, (X0 .+ a[1] .* cis.(q .* x) .+ conj(a[3]) .* cis.(-q .* x),
                        C0 .+ a[2] .* cis.(q .* x) .+ conj(a[4]) .* cis.(-q .* x)), 0.0; dt)
                    advance!(st, nst)
                    f = ep_fields(st); (copy(f.X), copy(f.C))
                end
                dX, dC = (out[1][1] .- out[2][1]) ./ 2ε, (out[1][2] .- out[2][2]) ./ 2ε
                M[:, col] = [proj(dX, q), proj(dC, q), conj(proj(dX, -q)), conj(proj(dC, -q))]
            end
            M
        end
        for prop in (:exact, :ddgpe), j in (2, 8)
            q = 2π * j / g.L
            st0 = ep_homogeneous_states(ep, ωp, F; propagator=prop)[end]
            ana = ep_bogoliubov(ep, ωp, st0.X, st0.C, q; propagator=prop)
            @test count(w -> abs(real(w)) > 5, ana) == 2                          # UP and its partner
            s = ep_setup(ep, g; ωp, F, propagator=prop)
            ωs = map((0.02, 0.01, 0.005)) do dt
                r = ep_relax(s; dt, u0=(fill(st0.X, g.N), fill(st0.C, g.N)), tol=1e-13, Δt_check=1.0, T_max=2000.0)
                n = round(Int, 0.2 / dt)
                sort(im .* log.(eigvals(stepmap(s, r.X, r.C, q, dt, n))) ./ (n * dt); by=real)
            end
            e = [maximum(abs, w .- ana) for w in ωs]
            @test all(3.5 .< e[1:2] ./ e[2:3] .< 4.5)                              # second order in dt
            ωR = (8 .* ωs[3] .- 6 .* ωs[2] .+ ωs[1]) ./ 3                           # removes O(dt) and O(dt²)
            @test maximum(abs, ωR .- ana) < 5e-7                                    # ps⁻¹ (|ω| up to 9.7)
        end
    end

    @testset "(b) LP model at small k and low density" begin
        # Bogoliubov LP branch of the exciton–photon model vs the LP model (pol of lp_reduction) at equal
        # LP density n_LP = |−X0 ψ_X + C0 ψ_C|². The raw difference is the k-dependent LP loss
        # |γ_LP(q) − γ_LP(0)|/2 (∝ q²). With γ_LP(q) the residual is ≤ (g0 n_X/Ω)(ε_LP(q) + γ_LP) + 1e-5 ps⁻¹:
        # it vanishes linearly in the density (the Hopfield fractions change by O(g0 n_X/Ω)).
        ωp = lr.ω_LP0 + 0.05 / ħ                                                   # monostable LP
        δ = ωp - lr.ω_LP
        function lpbogo(nLP, q, γ)
            gn, ε = lr.g_LP * nLP, lp_kinetic(ep, q)
            s = sqrt(complex((ε + 2gn - δ)^2 - gn^2))
            [-im * γ / 2 - s, -im * γ / 2 + s]
        end
        res = Float64[]
        for F in (0.01, 0.04, 0.16), q in (0.1, 0.2, 0.4)
            st = ep_homogeneous_states(ep, ωp, F)[1]
            nLP, nX = abs2(-lr.X0 * st.X + lr.C0 * st.C), abs2(st.X)
            ω = ep_bogoliubov(ep, ωp, st.X, st.C, q)[2:3]
            γq = lp_loss(ep, q)
            @test maximum(abs, ω .- lpbogo(nLP, q, lr.γ_LP)) < abs(γq - lr.γ_LP) / 2 + (ep.g0 * nX / ep.Ω) * 0.3 + 1e-5
            r = maximum(abs, ω .- lpbogo(nLP, q, γq))
            @test r < (ep.g0 * nX / ep.Ω) * (lp_kinetic(ep, q) + lr.γ_LP) + 1e-5
            q == 0.1 && push!(res, r / (ep.g0 * nX))
            # homogeneous density at F_LP = C0 F, |F_LP|² = n[(g n − δ)² + γ²/4]
            pl = first(filter(n -> n > 0, real.(eigvals([2δ/lr.g_LP -(δ^2 + lr.γ_LP^2 / 4)/lr.g_LP^2 abs2(lr.C_eff * F)/lr.g_LP^2; 1 0 0; 0 1 0]))))
            @test abs(nLP / pl - 1) < ep.g0 * nX / ep.Ω + 1e-4
        end
        @test res[3] / res[2] < 1.6 && res[2] / res[1] < 1.6                    # residual ∝ density
        # time domain: exciton–photon run vs LP-model run (1D, homogeneous, F = 0.04)
        g = Grid(20.0, 8)
        F = 0.04
        rE = ep_relax(ep_setup(ep, g; ωp, F); dt=0.01, tol=1e-13, T_max=3000.0)
        sL = make_setup(lr.pol, g; ωp, pump=fill(lr.C_eff * F, g.N), wigner_shift=false)
        ψL = relax(sL; dt=0.01, tol=1e-13, T_max=3000.0).ψ
        ψLP = -lr.X0 * rE.X[1] + lr.C0 * rE.C[1]
        @test abs(abs2(ψLP) / abs2(ψL[1]) - 1) < 2e-4 && abs(angle(ψLP / ψL[1])) < 2e-4
    end

    @testset "(d) dynamic reservoir" begin
        # LP model: ∂t n_r = γ_in|ψ|² − γ_r n_r, shift g_r n_r, loss γ_in. Matching frozen model:
        # Vres = β g|ψ|², β = g_r γ_in/(g γ_r), κ + γ_in/2. Fast reservoir (γ_r = 0.2 ps⁻¹) to keep it short.
        pol = Polariton(; γ=0.1, g=0.01)
        γin, γr, β = 0.02, 0.2, 1.0
        resv = DynamicReservoir(; γin, γr, gr=β * pol.g * γr / γin)
        δ = 0.05                                                                   # < √3(γ + γ_in)/2: monostable
        g = Grid(40.0, 16)
        F = 0.3
        s = make_setup(pol, g; ωp=pol.ω0 + δ, pump=fill(F + 0im, g.N), wigner_shift=false)
        r = dynamic_reservoir_relax(s; reservoir=resv, dt=0.01, tol=1e-12, T_max=3000.0)
        n, nr = abs2(r.ψ[1]), r.nr[1]
        @test r.converged && std(abs2.(r.ψ)) < 1e-12 * n
        @test rel(nr, γin * n / γr) < 1e-12                                        # analytic reservoir density
        pfroz = Polariton(; γ=pol.γ + γin, g=(1 + β) * pol.g)
        @test rel(pump_intensity(pfroz, δ, n), F^2) < 1e-6                          # frozen-reservoir bistability curve
        # inhomogeneous: Gaussian pump; dynamic vs the frozen self-consistent state (reservoir_steady_state)
        gi = Grid(80.0, 64)
        Fx = [0.3exp(-(x - 40)^2 / 15^2) + 0im for x in gi.x]
        si = make_setup(pol, gi; ωp=pol.ω0 + δ, pump=Fx, wigner_shift=false)
        rd = dynamic_reservoir_relax(si; reservoir=resv, dt=0.01, tol=1e-11, T_max=4000.0)
        # frozen V_res = β g|ψ|², solved exactly (Newton on the stationary GPE, no time-step error)
        sf, ψf = reservoir_newton(remake(si; κ=si.κ .+ γin / 2), rd.ψ; β, tol=1e-13)
        @test rd.converged && maximum(abs, rd.ψ .- ψf) < 2e-5 * maximum(abs, ψf)              # O(dt²)
        @test maximum(abs, resv.gr .* rd.nr .- sf.Vres) < 4e-5 * maximum(sf.Vres)
        # exciton–photon model, ddGPE form (fed by |ψ_X|² + |ψ_C|², γ_in on both losses, shift on the exciton)
        epr = ExcitonPhoton(; ħ, ωX=ep.ωX, ωC0=ep.ωC0, Ω=ep.Ω, g0=ep.g0, γX=ep.γX, γC=ep.γC, kz=ep.kz, γin=0.01, γr=0.1)
        ωp = lr.ω_LP0 + 0.05 / ħ
        gE = Grid(20.0, 8)
        FE = 0.4
        sE = ep_setup(epr, gE; ωp, F=FE, reservoir=:ddgpe)
        rE = ep_relax(sE; dt=0.005, tol=1e-12, T_max=3000.0)
        nX, nC, nrE = abs2(rE.X[1]), abs2(rE.C[1]), rE.nr[1]
        @test rE.converged && rel(nrE, epr.γin * (nX + nC) / epr.γr) < 1e-11
        VX = epr.g0 * nrE
        @test rel(ep_pump_intensity(epr, ωp, nX; reservoir=true, VX), FE^2) < 1e-5
        @test rel(nC, nX * abs2(epr.ωX - ωp - im * (epr.γX + epr.γin) / 2 + epr.g0 * (nX + nrE)) / epr.Ω^2) < 1e-5
        # the frozen-reservoir model with the same n_r (exciton potential g0 n_r, γ_in in both losses)
        epl = ExcitonPhoton(; ħ, ωX=epr.ωX, ωC0=epr.ωC0, Ω=epr.Ω, g0=epr.g0, γX=epr.γX + epr.γin, γC=epr.γC + epr.γin, kz=epr.kz)
        rF = ep_relax(ep_setup(epl, gE; ωp, F=FE, VX); dt=0.005, tol=1e-12, T_max=3000.0)
        @test rel(rF.X[1], rE.X[1]) < 1e-9 && rel(rF.C[1], rE.C[1]) < 1e-9
        # inhomogeneous exciton–photon run: dynamic vs frozen self-consistent (fixed point on n_r)
        gI = Grid(60.0, 48)
        FI = [0.4exp(-(x - 30)^2 / 10^2) + 0im for x in gI.x]
        rD = ep_relax(ep_setup(epr, gI; ωp, F=FI, reservoir=:ddgpe); dt=0.005, tol=1e-11, T_max=4000.0)
        nrF = zeros(gI.N); st = nothing
        for _ in 1:60
            st = ep_relax(ep_setup(epl, gI; ωp, F=FI, VX=epr.g0 .* nrF); dt=0.005, tol=1e-12, T_max=600.0,
                u0=st === nothing ? nothing : (st.X, st.C))
            nn = epr.γin .* (abs2.(st.X) .+ abs2.(st.C)) ./ epr.γr
            maximum(abs, nn .- nrF) < 1e-12 * maximum(nn) && break
            nrF .= 0.5 .* nrF .+ 0.5 .* nn
        end
        @test rD.converged && maximum(abs, rD.X .- st.X) < 1e-7 * maximum(abs, st.X) && maximum(abs, rD.nr .- nrF) < 1e-7 * maximum(nrF)
        # half-step accuracy: the reservoir time stepping converges as dt²
        sR = ep_setup(epr, gI; ωp, F=FI, reservoir=:ddgpe)
        ref = ep_evolve(sR, nothing, (0.0, 20.0); dt=0.00125)
        e = [maximum(abs, ep_evolve(sR, nothing, (0.0, 20.0); dt).nr[:, end] .- ref.nr[:, end]) for dt in (0.01, 0.005)]
        @test 3.5 < e[1] / e[2] < 4.6
    end
end
