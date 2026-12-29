// Raw words cross region boundaries. FP bit patterns must survive a guard
// and int32 results occupy the low half even when negative.
#pragma once
#include <cuda_runtime.h>
#include <type_traits>

using u64 = unsigned long long;
using u32 = unsigned int;
using i32 = int;
using f32 = float;
using f64 = double;

__device__ __forceinline__ u64 bits(bool x) { return x; }
__device__ __forceinline__ u64 bits(i32 x) { return u32(x); }
__device__ __forceinline__ u64 bits(u32 x) { return x; }
__device__ __forceinline__ u64 bits(u64 x) { return x; }
__device__ __forceinline__ u64 bits(f32 x) { return __float_as_uint(x); }
__device__ __forceinline__ u64 bits(f64 x) { return __double_as_longlong(x); }
__device__ __forceinline__ f32 as_f32(u64 x) { return __uint_as_float(u32(x)); }
__device__ __forceinline__ f64 as_f64(u64 x) { return __longlong_as_double(x); }

// JAX's signed division primitive truncates toward zero. The floor adjustment
// for // is a separate part of the lowered program.
template<class T>
__device__ __forceinline__ T quotient(T x, T y) {
    if constexpr (std::is_integral_v<T>) {
        if (!y) return T(-1);
        if constexpr (std::is_signed_v<T>) {
            if (y == -1) return T(0u - u32(x));
        }
    }
    return x / y;
}

template<class T>
__device__ __forceinline__ T remainder_int(T x, T y) {
    if (!y) return x;
    if constexpr (std::is_signed_v<T>) {
        if (y == -1) return 0;
    }
    return x % y;
}

// Both signs and widths are fixed by the IR. Avoid C++'s undefined cases
// for oversized shifts and left shifts of negative signed values.
template<class T>
__device__ __forceinline__ T shift_left(T x, T y) {
    using U = std::make_unsigned_t<T>;
    return U(y) < sizeof(T) * 8 ? T(U(x) << U(y)) : 0;
}
template<class T>
__device__ __forceinline__ T shift_right(T x, T y) {
    constexpr int width = sizeof(T) * 8;
    if (u64(y) < width) return x >> int(y);
    if constexpr (std::is_signed_v<T>) return x >> (width - 1);
    return 0;
}
