# The case of the thesis with the efficiency of the budget (no fit of η): what the six points should have shown. The measured ratio of the two beams (16–18, calculation 6–9) fixes the
# share t of the light of the beam at −k that reaches the photodiode, relative to the beam at k: e_−k → t e_−k, covariance → √t covariance.
include("nc_study_fit.jl")
const RM = detected_power()[1] ./ detected_power()[2]
function score(m, η, usek, usec)
    t = [min(1.0, 1 / (m[i][4] * RM[i])) for i in 1:6]; d = [DATA.excess_mk[i] - η * t[i] * m[i][2] for i in 1:6]; u = 1 ./ SQLM; Δ = max(0.0, sum(d .* u ./ SC.m .^ 2) / sum(abs2, u ./ SC.m))
    (sum(abs2((η * m[i][1] - DATA.excess_k[i]) / SC.k[i]) for i in usek) + sum(Float64[abs2((η * sqrt(t[i]) * m[i][3] - covariance()[i]) / SC.c[i]) for i in usec]), Δ, t)
end
if abspath(PROGRAM_FILE) == @__FILE__
    println("measured ratio of the beams: ", round.(RM, digits=1))
    for β in (1.84, 0.49, 3.2)
        isfile(joinpath(ENV["NC_CACHE"], "study", "fit_$(β)_4.5_6.jls")) || continue; tab = tables(β)
        for η in (0.19, 0.24, 0.28), (lab, uk, uc) in (("e_k alone", 1:6, 1:0), ("e_k and the covariance near the turning point", 1:6, 1:2)), ms in (0.2,)
            B = (Inf,); for r0 in 0.97:0.0025:1.15, lv in range(log(VS[1]), log(VS[end]), 60); m = model(tab, r0, lv); (m === nothing || maximum(getindex.(m, 5)) > ms) && continue; c, Δ, t = score(m, η, uk, uc); c < B[1] && (B = (c, r0, exp(lv), Δ, t, m)); end
            isempty(B[2:end]) && continue; c, r0, v, Δ, t, m = B; @printf("\nβ %.2f, η %.2f, %s: score %.0f, first point at %.3f, interaction × %.2f, share of the probe %.2f–%.2f, t = %s\n", β, η, lab, c, r0, v * η, extrema(getindex.(m, 5))..., join(round.(t, digits=2), " "))
            for (n, f) in (("e_k", i -> η * m[i][1]), ("  measured", i -> DATA.excess_k[i]), ("e_-k", i -> η * t[i] * m[i][2] + Δ / SQLM[i]), ("  measured", i -> DATA.excess_mk[i]), ("cov, t = 1", i -> η * m[i][3]), ("cov", i -> η * sqrt(t[i]) * m[i][3]), ("  measured", i -> covariance()[i]),
                    ("C", i -> η * sqrt(t[i]) * m[i][3] / sqrt((1 + η * m[i][1]) * (1 + η * t[i] * m[i][2] + Δ / SQLM[i]))), ("  measured", i -> DATA.C[i]))
                println("   ", rpad(n, 14), join([@sprintf("%8.2f", f(i)) for i in 1:6])); end
        end
    end
end
