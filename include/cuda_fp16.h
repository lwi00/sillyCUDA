// sillyCUDA: host-side half types. On the GPU sillycc maps them to Metal's
// half/half2 (same layout: IEEE binary16, half2 = two of them).
#pragma once
typedef _Float16 half;
typedef _Float16 __half;
struct half2 {
    _Float16 x, y;
    half2() = default;
    half2(_Float16 a, _Float16 b) : x(a), y(b) {}
};
typedef half2 __half2;
inline half __float2half(float f) { return (half)f; }
inline half __float2half_rn(float f) { return (half)f; }
inline float __half2float(half h) { return (float)h; }
inline half2 __float2half2_rn(float f) { return half2((half)f, (half)f); }
inline half2 __floats2half2_rn(float a, float b) { return half2((half)a, (half)b); }
inline half2 __halves2half2(half a, half b) { return half2(a, b); }
inline float __low2float(half2 h) { return (float)h.x; }
inline float __high2float(half2 h) { return (float)h.y; }
