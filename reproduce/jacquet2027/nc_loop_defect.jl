# Early switching of the flat spot: local rise of the polariton energy (smaller detuning) at the centre, or local excess of pump.
# Also the pump power, in units of that of the turning point, at which the fluid has the measured gap (16.5 GHz).
include("nc_loop.jl")
"""Power of the lower turning point: first power where the light exceeds the geometric mean of the two branches of `ref`."""
function upjump(ref; kw...)
    n = ramp(ref.Ps; kw...); i = findfirst(i -> n[i] > sqrt(ref.up[i] * ref.dn[i]) && ref.Ps[i] > ref.Pdown, eachindex(n)); i === nothing ? NaN : sqrt(ref.Ps[i] * ref.Ps[max(i - 1, 1)])
end
if abspath(PROGRAM_FILE) == @__FILE__
    for δG in (35, 26)
        δ = 2π * δG * 1e-3; Pu = turning(; β=1.84, δ)[2] / turning(; β=1.84)[2]; ref = loop(; δ, Pmin=0.9Pu, Pmax=3.0Pu)
        @printf("\nδ = %d GHz: down %.3f, up/down %.2f (measured 1.17)\n  gap of 16.5 GHz:", δG, ref.Pdown / Pu, ref.Pup / ref.Pdown)
        for β in (0.49, 1.84, 3.2)
            gap(x) = (B = x * δG / (1 + β); A = (x - 1) * δG + B; sqrt(max(A^2 - B^2, 0))); x = 1.0; while gap(x) < 16.5; x += 1e-3; end
            @printf("  β %.2f: x = %.2f, P/Pdown = %.2f, I_k/I_-k = %.1f;", β, x, pump_power(x; β, δ) / turning(; β, δ)[2] / (ref.Pdown / Pu), (B = x * δG / (1 + β); A = (x - 1) * δG + B + εkin(KP) / 2π * 1e3; ((A + sqrt(A^2 - B^2))^2 + (γ0 / 4π * 1e3)^2) / B^2))
        end
        as, Vs = (2.0, 4.0, 8.0, 12.0), (3.0, 6.0, 9.0, 12.0, 16.0); R = zeros(length(Vs), length(as)); H = zeros(3, length(as)); js = [(i, j) for i in eachindex(Vs) for j in eachindex(as)]
        Threads.@threads :dynamic for (i, j) in js; R[i, j] = upjump(ref; δ, V=r -> 2π * Vs[i] * 1e-3 * exp(-(r / as[j])^2)) / ref.Pdown; end
        println("\n  up/down against the height (GHz, rows) and radius ", as, " µm of the defect"); for i in eachindex(Vs); println("   ", lpad(Vs[i], 5), "  ", join([@sprintf("%5.2f", x) for x in R[i, :]], " ")); end
    end
end
