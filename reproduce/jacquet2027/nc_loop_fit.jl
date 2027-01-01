# Fit of the measured loop by the flat spot with the detuning free. Unknown: units of the pump (a) and of the output (c), background proportional to the pump (b).
include("nc_loop.jl")
const PL, IL, PH, IH = first.(LOOP_LOW), last.(LOOP_LOW), first.(LOOP_HIGH), last.(LOOP_HIGH)
const PJU = 2.56; const PJD = 2.19                                      # powers of the turning points in the figure
itp(x, y, t) = (i = clamp(searchsortedlast(x, t), 1, length(x) - 1); y[i] + (y[i+1] - y[i]) * (t - x[i]) / (x[i+1] - x[i]))
"""Best scales for a loop `l`. The turning point is imposed within `sd` (relative); `up=true` also the upward one. Errors: 7 % on each branch plus 0.1."""
function fitloop(l; background=true, up=false, sd=0.03)
    best = (Inf,)
    for a in l.Pdown / PJD .* (0.8:0.01:1.1)
        hi = [itp(l.Ps, l.dn, a * P) for P in PH]; lo = [itp(l.Ps, l.up, a * P) for P in PL]
        (a * minimum(PH) < l.Pdown * 0.99 || a * maximum(PL) > l.Pup * 1.01) && continue
        σ = 0.07 .* [IH; IL] .+ 0.1; A = [[hi; lo] (background ? [PH; PL] : zeros(length(σ)))] ./ σ; y = [IH; IL] ./ σ
        q = background ? A \ y : [A[:, 1] \ y; 0.0]; q[2] < 0 && (q = [A[:, 1] \ y; 0.0])
        c = sum(abs2, y - A * q) + abs2((a * PJD / l.Pdown - 1) / sd) + (up ? abs2((a * PJU / l.Pup - 1) / sd) : 0.0)
        c < best[1] && (best = (c, a, q...))
    end
    best
end
if abspath(PROGRAM_FILE) == @__FILE__
    cases = [(δG, γf, kind, w) for (kind, w) in ((:flat, 50.0), (:gauss, 60.0)) for γf in (1.0, 0.8) for δG in (18, 20, 22, 24, 26, 28, 31, 35, 39)]; ls = Vector{Any}(undef, length(cases))
    Threads.@threads :dynamic for i in eachindex(cases)
        (δG, γf, kind, w) = cases[i]; δ = 2π * δG * 1e-3; Pu = turning(; β=1.84, δ, γ=γf * γ0)[2] / turning(; β=1.84)[2]
        ls[i] = loop(; δ, γ=γf * γ0, kind, w, Pmin=0.3Pu, Pmax=8.0Pu)
    end
    println("N = ", length(PL) + length(PH), " points. δ (GHz), γ/γ0, pump | turning points: lower/higher branch | χ² (with background) first-point P/Pdown, background share of the low branch | χ² no background | χ² with the lower turning point imposed")
    for (c, l) in zip(cases, ls)
        f, g, h = fitloop(l), fitloop(l; background=false), fitloop(l; up=true)
        @printf("%d %.1f %-6s| %.2f (steps ×%.1f ×%.1f) | %.0f  %.3f  %.2f | %.0f | %.0f\n", c[1:3]..., l.Pup / l.Pdown, exp(l.sup), exp(l.sdn), f[1], f[1] < Inf ? f[2] * PJD / l.Pdown : NaN, f[1] < Inf ? f[4] * 1.75 / 0.71 : NaN, g[1], h[1])
    end
end
