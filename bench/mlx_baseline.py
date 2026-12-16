# Native Apple baseline for bench/bench.cu: the same operations in MLX (Apple's
# Metal array library) on the same GPU.  python3 bench/mlx_baseline.py
import time
import mlx.core as mx


def median_s(f, reps=7):
    mx.eval(f())  # warm-up
    t = []
    for _ in range(reps):
        a = time.perf_counter(); mx.eval(f()); mx.synchronize(); t.append(time.perf_counter() - a)
    return sorted(t)[len(t) // 2]


tiny = mx.zeros(32)
mx.eval(tiny + 1)
a = time.perf_counter()
for _ in range(2000):
    mx.eval(tiny + 1)
print(f"{'tiny op + eval round trip':36s} {(time.perf_counter() - a) / 2000 * 1e6:8.1f} us")

n = 1 << 26
x = mx.arange(n, dtype=mx.float32) % 1000 * 1e-3
mx.eval(x)
gb = n * 4 / 1e9
print(f"{'elementwise x*1, 256 MB (read+write)':36s} {2 * gb / median_s(lambda: x * 1.0):8.1f} GB/s")
print(f"{'reduction sum, 64M floats':36s} {gb / median_s(lambda: mx.sum(x)):8.1f} GB/s")

N = 2048
A, B = mx.random.uniform(-0.5, 0.5, (N, N)), mx.random.uniform(-0.5, 0.5, (N, N))
mx.eval(A, B)
print(f"{'SGEMM 2048 (MLX matmul)':36s} {2 * N**3 / median_s(lambda: A @ B) / 1e9:8.1f} GFLOP/s")
