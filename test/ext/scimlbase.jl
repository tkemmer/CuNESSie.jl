using CuNESSie:
    LaplacePotentialMatrix,
    LocalSystemMatrix,
    NonlocalSystemMatrix,
    PositionVector,
    ReYukawaPotentialMatrix,
    TriangleVector

using NESSie
using NESSie.Format: readoff
using SciMLBase: AbstractNoTimeSolution

#=
    Minimal solution type for testing purposes; the extension only relies on the abstract
    type and the `u` field
=#
struct TestSolution{T} <: AbstractNoTimeSolution{T, 1}
    u::Vector{T}
end

@testset "CuNESSieSciMLBaseExt" begin
    @test !isnothing(Base.get_extension(CuNESSie, :CuNESSieSciMLBaseExt))

    for T in [Float32, Float64]
        model = readoff(pkgdir(NESSie, "data", "born", "na.off"), T)

        Ξ   = PositionVector([e.center for e in model.elements])
        elm = TriangleVector(model.elements)
        yuk = NESSie.yukawa(model.params)
        K   = LaplacePotentialMatrix{DoubleLayer}(Ξ, elm)

        for A in [
            LaplacePotentialMatrix{SingleLayer}(Ξ, elm),
            K,
            ReYukawaPotentialMatrix{SingleLayer}(Ξ, elm, yuk),
            ReYukawaPotentialMatrix{DoubleLayer}(Ξ, elm, yuk),
            LocalSystemMatrix(K, model.params),
            NonlocalSystemMatrix(model)
        ]
            x   = collect(T, LinRange(-1, 1, size(A, 2)))
            res = A * TestSolution(x)
            @test res isa Vector{T}
            @test res == A * x
        end
    end
end
