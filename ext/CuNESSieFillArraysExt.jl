module CuNESSieFillArraysExt

using NESSie:
    DoubleLayer,
    SingleLayer
using CuNESSie:
    LaplacePotentialMatrix,
    LocalSystemMatrix,
    NonlocalSystemMatrix,
    ReYukawaPotentialMatrix
using FillArrays: AbstractZeros, Zeros

# Multiplications with zero vectors would otherwise be ambiguous between our `Base.:*`
# methods and FillArrays' `*(::AbstractMatrix{T}, ::AbstractZeros{T, 1})`

@inline function _mul_zeros(A::AbstractMatrix{T}, x::AbstractZeros{T, 1}) where T
    size(A, 2) == length(x) || throw(DimensionMismatch(
        "matrix A has dimensions $(size(A)), vector x has length $(length(x))"
    ))
    Zeros{T}(size(A, 1))
end

function Base.:*(
    A::LaplacePotentialMatrix{T, DoubleLayer},
    x::AbstractZeros{T, 1}
) where T
    _mul_zeros(A, x)
end

function Base.:*(
    A::LaplacePotentialMatrix{T, SingleLayer},
    x::AbstractZeros{T, 1}
) where T
    _mul_zeros(A, x)
end

function Base.:*(
    A::LocalSystemMatrix{T},
    x::AbstractZeros{T, 1}
) where T
    _mul_zeros(A, x)
end

function Base.:*(
    A::NonlocalSystemMatrix{T},
    x::AbstractZeros{T, 1}
) where T
    _mul_zeros(A, x)
end

function Base.:*(
    A::ReYukawaPotentialMatrix{T, DoubleLayer},
    x::AbstractZeros{T, 1}
) where T
    _mul_zeros(A, x)
end

function Base.:*(
    A::ReYukawaPotentialMatrix{T, SingleLayer},
    x::AbstractZeros{T, 1}
) where T
    _mul_zeros(A, x)
end

end # module
