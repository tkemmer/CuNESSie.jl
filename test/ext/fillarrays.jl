using CuNESSie:
    LaplacePotentialMatrix,
    LocalSystemMatrix,
    NonlocalSystemMatrix,
    PositionVector,
    ReYukawaPotentialMatrix,
    TriangleVector

using FillArrays: AbstractZeros, Zeros
using NESSie
using NESSie.Format: readoff

@testset "CuNESSieFillArraysExt" begin
    @test !isnothing(Base.get_extension(CuNESSie, :CuNESSieFillArraysExt))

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
            y = A * Zeros{T}(size(A, 2))
            @test y isa AbstractZeros{T, 1}
            @test length(y) == size(A, 1)
            @test y == A * zeros(T, size(A, 2))
            @test_throws DimensionMismatch A * Zeros{T}(size(A, 2) + 1)
        end
    end
end
