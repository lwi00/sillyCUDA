// sillyCUDA device library: CUDA device APIs on top of MSL. sillycc pastes
// this after its macro prelude into every kernel's Metal source.

#define __CUDA_ARCH__ 800  // matches the compute capability the runtime reports
#define __device__
#define __host__

// ---- clock ----
// ponytail: Metal shaders have no cycle counter; timing code runs but measures 0.
typedef ulong clock_t;
inline clock_t clock() { return 0; }
inline long clock64() { return 0; }

// ---- fp16: MSL has half/half2 natively ----
#define __half half
#define __half2 half2
#define __float2half(x) half(x)
#define __float2half_rn(x) half(x)
#define __half2float(x) float(x)
#define __float2half2_rn(x) half2(half(x))
#define __floats2half2_rn(a, b) half2(half(a), half(b))
#define __halves2half2(a, b) half2(a, b)
#define __low2float(h) float((h).x)
#define __high2float(h) float((h).y)
#define __low2half(h) ((h).x)
#define __high2half(h) ((h).y)
#define __hadd(a, b) ((a) + (b))
#define __hsub(a, b) ((a) - (b))
#define __hmul(a, b) ((a) * (b))
#define __hdiv(a, b) ((a) / (b))
#define __hfma(a, b, c) fma(a, b, c)
#define __hadd2(a, b) ((a) + (b))
#define __hsub2(a, b) ((a) - (b))
#define __hmul2(a, b) ((a) * (b))
#define __h2div(a, b) ((a) / (b))
#define __hfma2(a, b, c) fma(a, b, c)
#define __hneg2(a) (-(a))

// ---- printf / assert ----
// Records go to a buffer the runtime binds to every kernel; the host prints
// them at the next synchronization, like CUDA. Layout (uints): [0] assert
// flag, [1] next free word, [2...] records of {format id, nargs, 3 words/arg}.
#define __SILLY_PRINTF_WORDS (1u << 20)
struct __silly_val { uint tag, lo, hi; };
inline __silly_val __silly_enc(int v) { return {1, (uint)v, 0}; }
inline __silly_val __silly_enc(uint v) { return {2, v, 0}; }
inline __silly_val __silly_enc(long v) { return {3, (uint)v, (uint)((ulong)v >> 32)}; }
inline __silly_val __silly_enc(ulong v) { return {4, (uint)v, (uint)(v >> 32)}; }
inline __silly_val __silly_enc(float v) { return {5, as_type<uint>(v), 0}; }
inline __silly_val __silly_enc(half v) { return __silly_enc((float)v); }
inline __silly_val __silly_enc(bool v) { return __silly_enc((int)v); }
inline __silly_val __silly_enc(char v) { return __silly_enc((int)v); }
inline __silly_val __silly_enc(uchar v) { return __silly_enc((uint)v); }
inline __silly_val __silly_enc(short v) { return __silly_enc((int)v); }
inline __silly_val __silly_enc(ushort v) { return __silly_enc((uint)v); }
template <typename T> inline __silly_val __silly_enc(device T* p) { return __silly_enc((ulong)p); }
template <typename T> inline __silly_val __silly_enc(threadgroup T* p) { return __silly_enc((ulong)p); }
template <typename T> inline __silly_val __silly_enc(constant T* p) { return {6, 0, 0}; }  // %s: not copied
template <typename T> inline __silly_val __silly_enc(thread T* p) { return __silly_enc((ulong)p); }

inline void __silly_put(device uint* d) {}
template <typename T, typename... R> inline void __silly_put(device uint* d, T v, R... rest) {
    __silly_val e = __silly_enc(v);
    d[0] = e.tag;
    d[1] = e.lo;
    d[2] = e.hi;
    __silly_put(d + 3, rest...);
}
template <typename... A> inline int __silly_printf(device atomic_uint* st, uint id, A... args) {
    uint n = 2 + 3 * sizeof...(A);
    uint at = atomic_fetch_add_explicit(&st[1], n, memory_order_relaxed);
    if (at + n > __SILLY_PRINTF_WORDS) return -1;  // buffer full: dropped, like CUDA
    device uint* d = (device uint*)st + 2 + at;
    d[0] = id;
    d[1] = sizeof...(A);
    __silly_put(d + 2, args...);
    return 0;
}
template <typename... A> inline void __silly_assert(device atomic_uint* st, uint id, A... args) {
    __silly_printf(st, id, args...);
    atomic_store_explicit(&st[0], 1u, memory_order_relaxed);
}

// ---- cuda::atomic_ref / cuda::std::atomic_ref (device memory) ----
namespace cuda {
enum thread_scope { thread_scope_system, thread_scope_device, thread_scope_block, thread_scope_thread };
// ponytail: orders are accepted and ignored; everything is relaxed, like Metal's atomics.
template <typename T, thread_scope S = thread_scope_system> struct atomic_ref {
    device _atomic<T>* p;
    atomic_ref(device T& r) : p((device _atomic<T>*)&r) {}
    T load(int = 0) const { return atomic_load_explicit(p, memory_order_relaxed); }
    void store(T v, int = 0) const { atomic_store_explicit(p, v, memory_order_relaxed); }
    T exchange(T v, int = 0) const { return atomic_exchange_explicit(p, v, memory_order_relaxed); }
    T fetch_add(T v, int = 0) const { return atomic_fetch_add_explicit(p, v, memory_order_relaxed); }
    T fetch_sub(T v, int = 0) const { return atomic_fetch_sub_explicit(p, v, memory_order_relaxed); }
    T fetch_and(T v, int = 0) const { return atomic_fetch_and_explicit(p, v, memory_order_relaxed); }
    T fetch_or(T v, int = 0) const { return atomic_fetch_or_explicit(p, v, memory_order_relaxed); }
    T fetch_xor(T v, int = 0) const { return atomic_fetch_xor_explicit(p, v, memory_order_relaxed); }
    T fetch_min(T v, int = 0) const { return atomic_fetch_min_explicit(p, v, memory_order_relaxed); }
    T fetch_max(T v, int = 0) const { return atomic_fetch_max_explicit(p, v, memory_order_relaxed); }
    bool compare_exchange_weak(thread T& e, T d, int = 0, int = 0) const {
        return atomic_compare_exchange_weak_explicit(p, &e, d, memory_order_relaxed, memory_order_relaxed);
    }
    bool compare_exchange_strong(thread T& e, T d, int = 0, int = 0) const {
        T want = e;
        while (!atomic_compare_exchange_weak_explicit(p, &e, d, memory_order_relaxed, memory_order_relaxed))
            if (e != want) return false;
        return true;
    }
    T operator++(int) const { return fetch_add(1); }
    T operator--(int) const { return fetch_sub(1); }
    T operator+=(T v) const { return fetch_add(v) + v; }
    T operator-=(T v) const { return fetch_sub(v) - v; }
    operator T() const { return load(); }
};
namespace std {
template <typename T> using atomic_ref = cuda::atomic_ref<T>;
enum memory_order { memory_order_relaxed, memory_order_consume, memory_order_acquire, memory_order_release,
                    memory_order_acq_rel, memory_order_seq_cst };
}  // namespace std
}  // namespace cuda

// ---- cooperative groups (block and tiles; no grid-wide sync on Metal) ----
namespace cooperative_groups {
struct thread_group {
    uint rank_, size_;
    bool simd_;  // fits in one SIMD-group: a SIMD barrier is enough
    uint3 tidx_, bidx_, bdim_;
    uint thread_rank() const { return rank_; }
    uint size() const { return size_; }
    uint num_threads() const { return size_; }
    void sync() const {
        if (simd_) simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        else threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    uint3 thread_index() const { return tidx_; }
    uint3 group_index() const { return bidx_; }
    uint3 group_dim() const { return bdim_; }
    uint3 dim_threads() const { return bdim_; }
};
typedef thread_group thread_block;

inline thread_block this_thread_block(uint3 threadIdx, uint3 blockIdx, uint3 blockDim, uint3 gridDim,
                                      device atomic_uint* __silly_status) {
    uint r = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    return {r, blockDim.x * blockDim.y * blockDim.z, false, threadIdx, blockIdx, blockDim};
}

// Tiles of N threads in rank order; N <= 32 lives inside one SIMD-group.
template <uint N> struct thread_block_tile {
    uint rank_, meta_rank_, meta_size_;
    thread_group parent_;
    operator thread_group() const {
        return {rank_, N, N <= 32, parent_.tidx_, parent_.bidx_, parent_.bdim_};
    }
    uint thread_rank() const { return rank_; }
    uint size() const { return N; }
    uint num_threads() const { return N; }
    uint meta_group_rank() const { return meta_rank_; }
    uint meta_group_size() const { return meta_size_; }
    void sync() const { ((thread_group) * this).sync(); }
    ushort lane(uint r) const { return (ushort)((parent_.rank_ & 31u & ~(N - 1)) + (r & (N - 1))); }
    template <typename T> T shfl(T v, int src) const { return simd_shuffle(v, lane((uint)src)); }
    template <typename T> T shfl_down(T v, uint d) const {
        return simd_shuffle(v, rank_ + d < N ? lane(rank_ + d) : lane(rank_));
    }
    template <typename T> T shfl_up(T v, uint d) const {
        return simd_shuffle(v, rank_ >= d ? lane(rank_ - d) : lane(rank_));
    }
    template <typename T> T shfl_xor(T v, uint m) const { return simd_shuffle(v, lane(rank_ ^ m)); }
    uint ballot(bool p) const {
        uint all = (uint)(ulong)simd_ballot(p);
        return N == 32 ? all : (all >> (parent_.rank_ & 31u & ~(N - 1))) & ((1u << N) - 1);
    }
    bool any(bool p) const { return ballot(p) != 0; }
    bool all(bool p) const { return ballot(p) == (N == 32 ? ~0u : (1u << N) - 1); }
};

template <uint N> inline thread_block_tile<N> tiled_partition(thread_group g) {
    return {g.rank_ % N, g.rank_ / N, (g.size_ + N - 1) / N, g};
}
inline thread_group tiled_partition(thread_group g, uint n) {
    return {g.rank_ % n, n, n <= 32, g.tidx_, g.bidx_, g.bdim_};
}
inline void sync(thread_group g) { g.sync(); }
template <uint N> inline void sync(thread_block_tile<N> t) { t.sync(); }
template <typename T, typename Op> inline T reduce(thread_block_tile<32> t, T v, Op op) {
    for (uint o = 16; o > 0; o /= 2) v = op(v, t.shfl_xor(v, o));
    return v;
}
template <typename T> struct plus { T operator()(T a, T b) const { return a + b; } };
template <typename T> struct less { T operator()(T a, T b) const { return a < b ? a : b; } };
template <typename T> struct greater { T operator()(T a, T b) const { return a > b ? a : b; } };
}  // namespace cooperative_groups

// ---- cub::BlockReduce (result valid in thread 0, like CUB) ----
namespace cub {
struct Sum { template <typename T> T operator()(T a, T b) const { return a + b; } };
struct Max { template <typename T> T operator()(T a, T b) const { return a > b ? a : b; } };
struct Min { template <typename T> T operator()(T a, T b) const { return a < b ? a : b; } };
template <typename T, int BLOCK_X, int ALGORITHM = 0, int BLOCK_Y = 1, int BLOCK_Z = 1> struct BlockReduce {
    static constant constexpr uint THREADS = BLOCK_X * BLOCK_Y * BLOCK_Z;
    static constant constexpr uint WARPS = (THREADS + 31) / 32;
    struct TempStorage { T partial[WARPS]; };
    threadgroup TempStorage& s;
    uint tid;
    BlockReduce(threadgroup TempStorage& st, uint3 threadIdx, uint3 blockDim)
        : s(st), tid(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) {}
    template <typename Op> T warp(T v, Op op, uint valid) const {
        uint lane = tid & 31u;
        for (ushort o = 16; o > 0; o /= 2) {
            T other = simd_shuffle_down(v, o);
            if (lane + o < 32 && (tid - lane) + lane + o < valid) v = op(v, other);
        }
        return v;
    }
    template <typename Op> T Reduce(T v, Op op, uint valid = THREADS) {
        v = warp(v, op, valid);
        if ((tid & 31u) == 0) s.partial[tid / 32] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32) {
            uint warps = (valid + 31) / 32;
            T w = tid < warps ? s.partial[tid] : v;
            for (ushort o = 16; o > 0; o /= 2) {
                T other = simd_shuffle_down(w, o);
                if (tid + o < warps) w = op(w, other);
            }
            v = w;
        }
        return v;
    }
    template <typename Op, int K> T Reduce(thread T (&items)[K], Op op) {
        T v = items[0];
        for (int k = 1; k < K; k++) v = op(v, items[k]);
        return Reduce(v, op);
    }
    T Sum(T v, uint valid = THREADS) { return Reduce(v, cub::Sum(), valid); }
    template <int K> T Sum(thread T (&items)[K]) { return Reduce(items, cub::Sum()); }
};
}  // namespace cub

// ---- textures and surfaces ----
// A cudaTextureObject_t param arrives as a texture, its sampler and this info
// (all at the param's index). CUDA's unnormalized coordinates are in texels;
// Metal samplers here are always normalized, so divide by the size.
struct __silly_texinfo { uint normalized; };
template <typename V> vec<V, 4> __silly_tex1D(texture1d<V> t, sampler s, constant __silly_texinfo& i, float x) {
    return t.sample(s, i.normalized ? x : x / t.get_width());
}
template <typename V> vec<V, 4> __silly_tex1DLayered(texture1d_array<V> t, sampler s, constant __silly_texinfo& i,
                                                     float x, int layer) {
    return t.sample(s, i.normalized ? x : x / t.get_width(), (uint)layer);
}
template <typename V> vec<V, 4> __silly_tex2D(texture2d<V> t, sampler s, constant __silly_texinfo& i, float x, float y) {
    float2 c(x, y);
    if (!i.normalized) c /= float2(t.get_width(), t.get_height());
    return t.sample(s, c);
}
template <typename V> vec<V, 4> __silly_tex2DLod(texture2d<V> t, sampler s, constant __silly_texinfo& i, float x,
                                                 float y, float lod) {
    float2 c(x, y);
    if (!i.normalized) c /= float2(t.get_width(), t.get_height());
    return t.sample(s, c, level(lod));
}
template <typename V> vec<V, 4> __silly_tex2DLayered(texture2d_array<V> t, sampler s, constant __silly_texinfo& i,
                                                     float x, float y, int layer) {
    float2 c(x, y);
    if (!i.normalized) c /= float2(t.get_width(), t.get_height());
    return t.sample(s, c, (uint)layer);
}
template <typename V> vec<V, 4> __silly_tex3D(texture3d<V> t, sampler s, constant __silly_texinfo& i, float x, float y,
                                              float z) {
    float3 c(x, y, z);
    if (!i.normalized) c /= float3(t.get_width(), t.get_height(), t.get_depth());
    return t.sample(s, c);
}
template <typename V> vec<V, 4> __silly_texCubemap(texturecube<V> t, sampler s, constant __silly_texinfo&, float x,
                                                   float y, float z) {
    return t.sample(s, float3(x, y, z));
}
template <typename V> vec<V, 4> __silly_texCubemapLayered(texturecube_array<V> t, sampler s, constant __silly_texinfo&,
                                                          float x, float y, float z, int layer) {
    return t.sample(s, float3(x, y, z), (uint)layer);
}
template <typename V> vec<V, 4> __silly_tex1Dfetch(texture_buffer<V> t, int x) { return t.read((uint)x); }

// Surfaces address x in bytes, like CUDA.
template <typename V, typename T> vec<V, 4> __silly_to4(T v) { return vec<V, 4>(V(v), 0, 0, 0); }
template <typename V, typename E> vec<V, 4> __silly_to4(vec<E, 2> v) { return vec<V, 4>(vec<V, 2>(v), 0, 0); }
template <typename V, typename E> vec<V, 4> __silly_to4(vec<E, 4> v) { return vec<V, 4>(v); }
template <typename V, typename T> void __silly_surf1Dwrite(texture1d<V, access::read_write> t, T v, int x) {
    t.write(__silly_to4<V>(v), (uint)(x / (int)sizeof(T)));
}
template <typename V, typename T> void __silly_surf2Dwrite(texture2d<V, access::read_write> t, T v, int x, int y) {
    t.write(__silly_to4<V>(v), uint2(x / (int)sizeof(T), y));
}
template <typename V, typename T> void __silly_surf3Dwrite(texture3d<V, access::read_write> t, T v, int x, int y, int z) {
    t.write(__silly_to4<V>(v), uint3(x / (int)sizeof(T), y, z));
}
template <typename V, typename T>
void __silly_surf2DLayeredwrite(texture2d_array<V, access::read_write> t, T v, int x, int y, int layer) {
    t.write(__silly_to4<V>(v), uint2(x / (int)sizeof(T), y), (uint)layer);
}
template <typename V> vec<V, 4> __silly_surf1Dread(texture1d<V, access::read_write> t, int x, int size) {
    return t.read((uint)(x / size));
}
template <typename V> vec<V, 4> __silly_surf2Dread(texture2d<V, access::read_write> t, int x, int y, int size) {
    return t.read(uint2(x / size, y));
}
template <typename V> vec<V, 4> __silly_surf3Dread(texture3d<V, access::read_write> t, int x, int y, int z, int size) {
    return t.read(uint3(x / size, y, z));
}
template <typename V>
vec<V, 4> __silly_surf2DLayeredread(texture2d_array<V, access::read_write> t, int x, int y, int layer, int size) {
    return t.read(uint2(x / size, y), (uint)layer);
}

// make_<vector>() constructors, as CUDA's vector_functions.h has them.
#define __SILLY_MAKE(T)                                                                  \
    inline T##2 make_##T##2(T x, T y) { return T##2(x, y); }                             \
    inline T##3 make_##T##3(T x, T y, T z) { return T##3(x, y, z); }                     \
    inline T##4 make_##T##4(T x, T y, T z, T w) { return T##4(x, y, z, w); }
__SILLY_MAKE(char) __SILLY_MAKE(uchar) __SILLY_MAKE(short) __SILLY_MAKE(ushort) __SILLY_MAKE(int)
__SILLY_MAKE(uint) __SILLY_MAKE(float) __SILLY_MAKE(long) __SILLY_MAKE(ulong)
#undef __SILLY_MAKE

// 24-bit integer multiplies: low 32 bits of the product of the low 24 bits.
inline int __mul24(int a, int b) { return ((a << 8) >> 8) * ((b << 8) >> 8); }
inline uint __umul24(uint a, uint b) { return (a & 0xffffffu) * (b & 0xffffffu); }

// CUDA's frexp/modf/sincos take pointers; Metal's take references.
inline float frexp(float x, thread int* e) { return metal::frexp(x, *e); }
inline float modf(float x, thread float* i) { return metal::modf(x, *i); }

// Host structs kernels take by value.
struct cudaExtent { size_t width, height, depth; };
struct cudaPos { size_t x, y, z; };
inline cudaExtent make_cudaExtent(size_t w, size_t h, size_t d) { return {w, h, d}; }
inline cudaPos make_cudaPos(size_t x, size_t y, size_t z) { return {x, y, z}; }
