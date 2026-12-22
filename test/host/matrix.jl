using CuNESSie:
    LaplacePotentialMatrix,
    LocalSystemMatrix,
    NonlocalSystemMatrix,
    PositionVector,
    ReYukawaPotentialMatrix,
    TriangleVector

using CUDA
using LinearAlgebra
using NESSie
using NESSie.Format: readoff

function _testmodel(::Type{T}) where T
    readoff(pkgdir(NESSie, "data", "born", "na.off"), T)
end

# returns the i-th column of A, computed through A * eᵢ
function _column(A::AbstractMatrix{T}, i::Int) where T
    e = zeros(T, size(A, 2))
    e[i] = one(T)
    A * e
end

function _matrices(model::Model{T}) where T
    Ξ   = PositionVector([e.center for e in model.elements])
    elm = TriangleVector(model.elements)
    yuk = NESSie.yukawa(model.params)
    K   = LaplacePotentialMatrix{DoubleLayer}(Ξ, elm)
    [
        LaplacePotentialMatrix{SingleLayer}(Ξ, elm),
        K,
        ReYukawaPotentialMatrix{SingleLayer}(Ξ, elm, yuk),
        ReYukawaPotentialMatrix{DoubleLayer}(Ξ, elm, yuk),
        LocalSystemMatrix(K, model.params),
        NonlocalSystemMatrix(model)
    ]
end

@testset "diag(A) agrees with A * eᵢ" begin
    for T in [Float32, Float64]
        for A in _matrices(_testmodel(T))
            n = size(A, 1)
            D = diag(A)
            @test D isa Vector{T}
            @test length(D) == n
            # cover every block of the 3n × 3n nonlocal system matrix
            for i in unique([1, 2, n ÷ 3, n ÷ 3 + 1, 2n ÷ 3 + 1, n - 1, n])
                @test D[i] ≈ _column(A, i)[i] atol=10eps(T) rtol=10eps(T)
            end
            @test_throws ErrorException diag(A, 1)
        end
    end
end

@testset "matrix-vector products" begin
    for T in [Float32, Float64]
        for A in _matrices(_testmodel(T))
            x = rand(T, size(A, 2))
            y = A * x
            @test y isa Vector{T}
            @test length(y) == size(A, 1)

            # linearity
            @test A * (2 .* x) ≈ 2 .* y
            @test A * zeros(T, size(A, 2)) == zeros(T, size(A, 1))

            # mul! matches *
            Y = similar(y)
            @test mul!(Y, A, x) === Y
            @test Y == y

            # views (as used by iterative solvers) match plain vectors
            X = [x x]
            @test A * view(X, :, 2) == y
        end
    end
end

@testset "potential matrices on the device" begin
    for T in [Float32, Float64]
        for A in _matrices(_testmodel(T))[1:4]
            x = rand(T, size(A, 2))
            y = A * CuArray(x)
            @test y isa CuArray{T, 1}
            @test Array(y) == A * x
        end
    end
end
