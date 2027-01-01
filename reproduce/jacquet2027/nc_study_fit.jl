# Fit of the six points of Figs. 6.10(c) and 6.11(b) with the fluid that carries its probe (states of nc_study_run.jl fit). Unknown: position r₀ of the first point (units of the power of the turning point
# without probe), v = S/η (interaction over its nominal value, over the efficiency), η, constant noise at −k. The noise detected is ηN(r, v·P_detected).
include("nc_study_run.jl")
const SC = (c=0.1 .* covariance() .+ 0.03, k=0.1 .* DATA.excess_k .+ 0.05, m=0.1 .* DATA.excess_mk .+ 0.15); const SQLM = SLOPE .* detected_power()[2]
logN(r) = log.([r.N[1][1, 1], r.N[1][2, 2], r.N[1][1, 2], r.i21, r.share])
"""Tables per point and v: positions (first point equivalent) and logarithms of e_k, e_−k, covariance, ratio, share of the probe."""
function tables(β)
    map(VS) do v; map(1:6) do i; o = deserialize(joinpath(ENV["NC_CACHE"], "study", "fit_$(β)_$(v)_$i.jls")); x = DATA.P[i] / DATA.P[1]; s = sort(o; by=q -> q.r); ([q.r / x for q in s], logN.(s)); end; end
end
function at(t, r0)
    x, y = t; (r0 < x[1] - 1e-6 || r0 > x[end] + 1e-6) && return nothing; i = clamp(searchsortedlast(x, r0), 1, length(x) - 1); w = (r0 - x[i]) / (x[i+1] - x[i]); (1 - w) .* y[i] .+ w .* y[i+1]
end
function model(tab, r0, lv)                                             # interpolation in log v
    L = log.(VS); (lv < L[1] || lv > L[end]) && return nothing; i = clamp(searchsortedlast(L, lv), 1, length(L) - 1); w = (lv - L[i]) / (L[i+1] - L[i]); out = Any[]
    for j in 1:6; a, b = at(tab[i][j], r0), at(tab[i+1][j], r0); a === nothing && (a = w > 0.999 ? b : nothing); b === nothing && (b = w < 0.001 ? a : nothing); (a === nothing || b === nothing) && return nothing; push!(out, exp.((1 - w) .* a .+ w .* b)); end; out
end
function chi(m, η; floor=true)
    d = [DATA.excess_mk[i] - η * m[i][2] for i in 1:6]; u = 1 ./ SQLM; Δ = floor ? max(0.0, sum(d .* u ./ SC.m .^ 2) / sum(abs2, u ./ SC.m)) : 0.0
    (sum(abs2((η * m[i][1] - DATA.excess_k[i]) / SC.k[i]) + abs2((d[i] - Δ * u[i]) / SC.m[i]) + abs2((η * m[i][3] - covariance()[i]) / SC.c[i]) for i in 1:6), Δ)
end
function best(tab; ηs=10 .^ (-2.5:0.02:0), r0s=0.97:0.0025:1.15, lvs=range(log(VS[1]), log(VS[end]), 60), maxshare=0.2, kw...)
    B = (Inf,); for r0 in r0s, lv in lvs; m = model(tab, r0, lv); (m === nothing || maximum(getindex.(m, 5)) > maxshare) && continue; for η in ηs; c, Δ = chi(m, η; kw...); c < B[1] && (B = (c, r0, exp(lv), η, Δ, m)); end; end; B
end
if abspath(PROGRAM_FILE) == @__FILE__
    for β in (1.84, 0.49, 3.2)
        isfile(joinpath(ENV["NC_CACHE"], "study", "fit_$(β)_4.5_6.jls")) || continue; tab = tables(β)
        for (lab, kw) in (("with a constant noise at −k", (;)), ("without", (; floor=false)), ("probe ≤ 10 % of the fluid", (; maxshare=0.1)))
            B = best(tab; kw...); c, r0, v, η, Δ, m = B; @printf("\nβ %.2f, %s: χ² %.0f, first point at %.3f, S/η %.2f, η %.3f → interaction × %.3f, constant noise %.1e mW\n", β, lab, c, r0, v, η, v * η, Δ)
            for (n, f) in (("e_k", i -> η * m[i][1]), ("  measured", i -> DATA.excess_k[i]), ("e_-k", i -> η * m[i][2] + Δ / SQLM[i]), ("  measured", i -> DATA.excess_mk[i]), ("cov", i -> η * m[i][3]), ("  measured", i -> covariance()[i]), ("I_k/I_-k", i -> 1 / m[i][4]), ("probe share", i -> m[i][5]), ("classical bound", i -> sqrt(η * m[i][1] * (η * m[i][2] + Δ / SQLM[i]))))
                println("   ", rpad(n, 16), join([@sprintf("%8.2f", f(i)) for i in 1:6])); end
        end
    end
end
