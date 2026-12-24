# Global structural identifiability certificate for the reduced SLIR model.
# Run:  julia structural_id.jl     (first run downloads packages; minutes)
using Pkg
for p in ("StructuralIdentifiability",)
    try @eval using StructuralIdentifiability catch; Pkg.add(p); @eval using StructuralIdentifiability end
end

# Full 8-parameter model, lambda = 0, observed output y = a + p*eps*L (the
# continuous-time observation whose weekly integrals we fit).
ode = @ODEmodel(
    S'(t) = -beta * S(t) * I(t) / N,
    L'(t) = beta * S(t) * I(t) / N - eps * L(t),
    I'(t) = eps * L(t) - gam * I(t),
    y(t) = a + p * eps * L(t)
)
println("== modelo completo de 8 (con N conocida) ==")
println(assess_identifiability(ode))
println("\n== combinaciones identificables (solo parametros) ==")
println(find_identifiable_functions(ode))
println("\n== combinaciones identificables (parametros + estados iniciales) ==")
println(find_identifiable_functions(ode, with_states = true))
