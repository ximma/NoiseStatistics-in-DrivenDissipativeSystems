# Tables of nc_wedge_run.jl: position of the turning point, displacement of the fluid, noise of the intensities and entanglement against the slope of the wedge.
include("nc_field_table.jl")
wpathfile(d, k, u, w) = (f = joinpath(u < 0.1 ? cachedir("wedge") : joinpath(ENV["NC_CACHE"], "wedge"), "$(d)_$(k)_$(u)_$w.jls"); isfile(f) ? deserialize(f) : Any[])
λmin(N) = eigmin(Symmetric(N)); dB(x) = x > -1 ? 10log10(1 + x) : NaN
if abspath(PROGRAM_FILE) == @__FILE__
    for k in (0.2, 0.5), d in (:along, :against, :across)
        println("\n== no probe, k = $k, $d: r | lowest quadrature noise dB, E_N (all), E_N (front), n_k, n_−k, centre of the fluid (µm), light")
        for w in (0.0, 0.04, 0.1, 0.2, 0.4); T = wpathfile(w == 0 && d === :against ? :along : d, k, 0.01, w); isempty(T) && continue; println("w = $w µeV/µm, last state at $(round(T[end].r, digits=3))")
            for q in T; @printf("   %.3f %6.2f %.3f %.3f  %.3f %.3f  (%.1f, %.1f)  ω %.2f GHz\n", q.r, sq(q.σ), en(q.σ), en(q.σ, FRONT * QE; D=DLO), q.n..., q.center..., q.ω isa Number ? q.ω : NaN); end; end
    end
    for k in (0.2, 0.5), d in (:along, :against, :across)
        println("\n== probe 16 µW, k = $k, $d: r | e_k, e_−k, cov at 1.5 MHz, lowest noise (all the light) dB, same at 1 GHz, ratio of the beams, E_N")
        for w in (0.0, 0.04, 0.1, 0.2, 0.4); T = wpathfile(w == 0 && d === :against ? :along : d, k, 16.0, w); isempty(T) && continue; println("w = $w, last state at $(round(T[end].r, digits=3))")
            for q in T; N = q.N[1]; @printf("   %.3f  %6.2f %6.2f %6.2f  λ %6.3f (%5.2f dB)  1 GHz %5.2f dB  i21 %.3f  E_N %.2f\n", q.r, N[1, 1], N[2, 2], N[1, 2], λmin(N), dB(λmin(N)), dB(λmin(q.N[2])), q.i21, en(q.σ)); end; end
    end
end
