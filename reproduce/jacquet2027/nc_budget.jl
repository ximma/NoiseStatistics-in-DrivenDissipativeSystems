# Light budget of the detection: share of the light that leaves the cavity through each mirror, from the layers given in chapter 2 of the thesis (quarter-wave stacks at 836 nm,
# n = 2.95 and 3.48, spacer 3.54; front mirror of 40 layers towards vacuum, output mirror of 53 layers towards the GaAs substrate), and from the reflectivities that it quotes.
using Printf
function reflectivity(layers, nin, nout)
    M = [1.0+0im 0; 0 1]; for n in layers; M = M * [0 im/n; im*n 0]; end
    B, C = M * [1, nout]; abs2((nin * B - C) / (nin * B + C))
end
stack(N) = [isodd(i) ? 2.95 : 3.48 for i in 1:N]
share(Rin, Rout) = (1 - Rout) / (2 - Rin - Rout); finesse(Rin, Rout) = (q = sqrt(Rin * Rout); π * sqrt(q) / (1 - q))
Rin, Rout = reflectivity(stack(40), 3.54, 1.0), reflectivity(stack(53), 3.54, 3.54)
for (lab, a, b) in (("layers", Rin, Rout), ("text of the thesis", 0.9985, 0.9995), ("table of the thesis", 0.9985, 0.9992), ("finesse 2850", 0.9985, 1 - (2π / 2850 - 0.0015)))
    s = share(a, b); @printf("%-20s R_in %.4f R_out %.4f finesse %.0f | output mirror %.2f | with photodiodes 0.79: %.2f\n", lab, a, b, finesse(a, b), s, 0.786s)
end
