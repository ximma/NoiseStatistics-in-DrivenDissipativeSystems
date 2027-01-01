# Homodyne detection of the two beams: lowest noise of a combination of their quadratures and logarithmic negativity, from the covariance matrices of nc_field_run.jl, with the
# detected fractions of nc_best.jl and the electronic noise of the PDB450A for local oscillators of 1 mW.
include("nc_best.jl")
const DLO = NEPS.low^2 * QE / (2PHOTON * 1e-3)                        # electronic noise over the shot noise of 1 mW
field(name) = (f = joinpath(cachedir("field"), name * ".jls"); isfile(f) ? deserialize(f) : Any[])
sq(σ, η=1.0; D=0.0) = 10log10(beam_squeezing(lossy(σ, η; D))); en(σ, η=1.0; D=0.0) = beam_negativity(lossy(σ, η; D) ./ (1 + D))
KS0() = [0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.05]
if abspath(PROGRAM_FILE) == @__FILE__
    @printf("electronic noise with 1 mW: %.3f of the shot noise\n", DLO); det = (("all the light", 1.0, 0.0), ("front mirror", FRONT * QE, DLO), ("output mirror", OUT * QE, DLO))
    for side in ("vac", "low"), β in (1.84, 0.49, 3.2)
        V = Dict(k => field("$(side)_$(β)_$k") for k in KS0()); ks = sort([k for (k, v) in V if !isempty(v)]); isempty(ks) && continue; rs = sort(unique(round(q.r, digits=3) for k in ks for q in V[k]))
        get1(k, r) = (i = findfirst(q -> abs(q.r - r) < 6e-4, V[k]); i === nothing ? nothing : V[k][i])
        for (lab, η, D) in det
            println("\n$side β $β, $lab (η = $(round(η, digits=2))): lowest noise (dB) / E_N (bits)"); println("   r   ", join([@sprintf("   k=%.2f   ", k) for k in ks]))
            for r in rs; println(@sprintf("%.3f ", r), join([(q = get1(k, r); q === nothing ? "      -    " : @sprintf("%5.2f/%4.2f ", sq(q.σ, η; D), en(q.σ, η; D))) for k in ks], " ")); end
        end
        println("\nphotons per mode: n(k) / n(−k) / |m|"); for r in rs; println(@sprintf("%.3f ", r), join([(q = get1(k, r); q === nothing ? "        -      " : @sprintf("%4.2f/%4.2f/%4.2f ", q.n..., q.m)) for k in ks], " ")); end
        for k in ks, q in V[k]; isempty(q.others) || q.r in (2.0, 1.2, 1.0, 1.02) || continue; isempty(q.others) && continue; println("  k $k r $(q.r) 4 K $(round(en(q.σ), digits=3)) ", join(["$(o.v) $(round(en(o.σ), digits=3))" for o in q.others], "; ")); end
    end
    for k in (0.2, 0.5), u in (1.6, 16.0, 48.0); T = field("probe_1.84_$(k)_$u"); isempty(T) && continue; println("\nprobe k $k u $u: r, lowest noise, E_N (all the light), E_N (front)"); for q in T; @printf("  %.3f %6.2f %.2f %.2f\n", q.r, sq(q.σ), en(q.σ), en(q.σ, FRONT * QE; D=DLO)); end; end
end
