// sillyCUDA: CUDA's built-in vector types for host code, with CUDA's sizes and
// alignments (which match Metal's, except the 3-component ones: see sillycc).
#pragma once

#define SILLY_VEC(T, N, A)                                                           \
    struct __attribute__((aligned(A))) N##1 { T x; };                                \
    struct __attribute__((aligned(2 * A))) N##2 { T x, y; };                         \
    struct N##3 { T x, y, z; };                                                      \
    struct __attribute__((aligned(4 * A > 16 ? 16 : 4 * A))) N##4 { T x, y, z, w; }; \
    inline N##1 make_##N##1(T x) { return {x}; }                                     \
    inline N##2 make_##N##2(T x, T y) { return {x, y}; }                             \
    inline N##3 make_##N##3(T x, T y, T z) { return {x, y, z}; }                     \
    inline N##4 make_##N##4(T x, T y, T z, T w) { return {x, y, z, w}; }

SILLY_VEC(signed char, char, 1)
SILLY_VEC(unsigned char, uchar, 1)
SILLY_VEC(short, short, 2)
SILLY_VEC(unsigned short, ushort, 2)
SILLY_VEC(int, int, 4)
SILLY_VEC(unsigned int, uint, 4)
SILLY_VEC(long long, longlong, 8)
SILLY_VEC(unsigned long long, ulonglong, 8)
SILLY_VEC(float, float, 4)
SILLY_VEC(double, double, 8)
#undef SILLY_VEC
