using CuNESSie
using LinearAlgebra
using NESSie
using NESSie.BEM: BEM, LocalBEMResult, NonlocalBEMResult
using NESSie.Format: readoff, readpqr

# CuNESSie results are compared against the CPU implementations of NESSie

function _testmodel(::Type{T}) where T
    model = readoff(pkgdir(NESSie, "data", "born", "na.off"), T)
    model.charges = readpqr(pkgdir(NESSie, "data", "born", "na.pqr"), T)
    model
end

# tolerances for derived quantities (energies and potentials)
_rtol(::Type{Float32}) = 1f-3
_rtol(::Type{Float64}) = 1e-8

# The solution vectors themselves only agree up to the tolerances of the iterative solvers
# (GMRES stops at a relative residual of about √eps), which depends on the NESSie version.
_soltol(::Type{Float32}) = 1f-3
_soltol(::Type{Float64}) = 1e-6

# For the Born ion, q (and, in the nonlocal case, w) are close to zero; compare them
# relative to the scale of the molecular potential (and its normal derivative) instead.
# In single precision, q is only determined up to the solver tolerance amplified by the
# conditioning of the (first-kind) single-layer system, in NESSie as well as here.
_atol(T, v) = _soltol(T) * norm(v)
_qtol(T, v) = (T == Float32 ? 1f-2 : _soltol(T)) * norm(v)

# observation points inside (Ω) and outside (Σ) of the ion
_ΞΩ(::Type{T}) where T = [T[0, 0, 0], T[0.5, 0.5, 0.5], T[0, -0.3, 0.2]]
_ΞΣ(::Type{T}) where T = [T[3, 3, 3], T[4, 0, 0], T[0, -2, 1.5]]

@testset "local solver" begin
    for T in [Float32, Float64]
        model = _testmodel(T)
        cpu = BEM.solve(LocalES, model)
        gpu = CuNESSie.solve(LocalES, model)
        rtol = _rtol(T)

        @test gpu isa LocalBEMResult{T}
        @test gpu.umol == cpu.umol
        @test gpu.qmol == cpu.qmol
        @test gpu.u ≈ cpu.u rtol=_soltol(T)
        @test gpu.q ≈ cpu.q atol=_qtol(T, cpu.qmol)

        @test CuNESSie.rfenergy(gpu) ≈ BEM.rfenergy(cpu) rtol=rtol
        @test CuNESSie.φΩ(_ΞΩ(T), gpu) ≈ BEM.φΩ(_ΞΩ(T), cpu) rtol=rtol
        @test CuNESSie.φΣ(_ΞΣ(T), gpu) ≈ BEM.φΣ(_ΞΣ(T), cpu) rtol=rtol

        # post-processors accept CPU results as well
        @test CuNESSie.rfenergy(cpu) ≈ BEM.rfenergy(cpu) rtol=rtol
        @test CuNESSie.φΣ(_ΞΣ(T), cpu) ≈ BEM.φΣ(_ΞΣ(T), cpu) rtol=rtol
    end
end

@testset "nonlocal solver" begin
    for T in [Float32, Float64]
        model = _testmodel(T)
        cpu = BEM.solve(NonlocalES, model)
        gpu = CuNESSie.solve(NonlocalES, model)
        rtol = _rtol(T)

        @test gpu isa NonlocalBEMResult{T}
        @test gpu.umol == cpu.umol
        @test gpu.qmol == cpu.qmol
        @test gpu.u ≈ cpu.u rtol=_soltol(T)
        @test gpu.q ≈ cpu.q atol=_qtol(T, cpu.qmol)
        @test gpu.w ≈ cpu.w atol=_atol(T, cpu.umol)

        @test CuNESSie.rfenergy(gpu) ≈ BEM.rfenergy(cpu) rtol=rtol
        @test CuNESSie.φΩ(_ΞΩ(T), gpu) ≈ BEM.φΩ(_ΞΩ(T), cpu) rtol=rtol
        @test CuNESSie.φΣ(_ΞΣ(T), gpu) ≈ BEM.φΣ(_ΞΣ(T), cpu) rtol=rtol

        # post-processors accept CPU results as well
        @test CuNESSie.rfenergy(cpu) ≈ BEM.rfenergy(cpu) rtol=rtol
        @test CuNESSie.φΣ(_ΞΣ(T), cpu) ≈ BEM.φΣ(_ΞΣ(T), cpu) rtol=rtol
    end
end
