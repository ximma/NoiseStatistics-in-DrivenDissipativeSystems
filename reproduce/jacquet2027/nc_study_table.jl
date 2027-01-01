# Tables of the study: where the correlation of the two beams is classical or quantum, along the loop and against the probe wavevector, from the states of nc_study_run.jl maps.
# Quantum: cov² > e_k e_−k for the normally ordered noise N (nc_predict.jl); `D` = 10 log₁₀(1 + η λ), λ the lowest eigenvalue of N, is the noise of the best weighted difference.
include("nc_study.jl")
const SS = (0.16, 0.21, 0.30, 1.0)                                      # interaction over its nominal value: fits, then nominal
load(name) = (f = joinpath(ENV["NC_CACHE"], "study", name * ".jls"); isfile(f) ? deserialize(f) : Any[])
lowest(N) = eigmin(Symmetric(N)); proof(N) = N[1, 2]^2 > N[1, 1] * N[2, 2] && N[1, 1] > 0 && N[2, 2] > 0 || lowest(N) < 0
best_dB(N, η) = 10log10(1 + η * min(lowest(N), 0.0))
corr(N, η=1.0) = η * N[1, 2] / sqrt((1 + η * N[1, 1]) * (1 + η * N[2, 2]))
bound(N, η=1.0) = η * sqrt(max(N[1, 1] * N[2, 2], 0.0)) / sqrt((1 + η * N[1, 1]) * (1 + η * N[2, 2]))
if abspath(PROGRAM_FILE) == @__FILE__
    rup = deserialize(joinpath(ENV["NC_CACHE"], "study", "lower.jls")); KS0 = [0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.05]
    for (side, ks, us) in (("up", KS0, [0.16, 1.6, 4.8, 16.0, 48.0, 160.0]), ("low", KS0, [0.16, 1.6, 8.0])), k in ks, u in us
        T = load("$(side)_1.84_$(k)_$u"); isempty(T) && continue; @printf("\n%s k %.2f u %.2f µW: last state at %.3f\n", side, k, u, T[end].r)
        println("   r      ω    share  Ik/I-k    T_k   T_-k |  e_k   e_-k   cov  λ   C  | slow e_k e_-k cov | 1 GHz e_k e_-k cov λ | ctl90")
        for r in T
            N, M, s = r.N[1], r.N[2], r.slow[1]; @printf("%.3f %6.1f %6.3f %7.1f %6.2f %6.2f | %6.2f %6.2f %6.2f %6.2f %5.2f | %6.2f %6.2f %6.2f | %5.2f %5.2f %5.2f %5.2f | %.2f\n", r.r, r.ω, r.share, 1 / r.i21, r.T..., N[1, 1], N[2, 2], N[1, 2], lowest(N), corr(N), s[1, 1], s[2, 2], s[1, 2], M[1, 1], M[2, 2], M[1, 2], lowest(M), r.ctl[1])
        end
    end
end
