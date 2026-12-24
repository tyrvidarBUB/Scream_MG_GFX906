// bwcheck.hip — bandwidth checks for the engine-mg gfx906 split pair (24 Dec 2026).
// 1) device->device copy per card: the HBM ceiling each side of the even split streams against
//    (decode reads ~7.89 GB a card per token).
// 2) pinned-host <-> device: the MG_XCHG=host exchange ring's actual path (mapped pinned memory,
//    the pattern engine-mg's k_joinp handshake rides).
// 3) host<->card small-transfer latency: per-layer exchange overhead floor.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#define CK(x) do { hipError_t e = (x); if (e) { std::printf("ERR %s @%d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)

int main() {
    int n = 0; CK(hipGetDeviceCount(&n));
    std::printf("devices: %d\n", n);
    const size_t BIG = 1ull << 30;                     // 1 GiB
    for (int d = 0; d < n && d < 2; ++d) {
        CK(hipSetDevice(d));
        hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, d));
        float* a; float* b; CK(hipMalloc(&a, BIG)); CK(hipMalloc(&b, BIG));
        CK(hipMemset(a, 1, BIG)); hipStream_t st; CK(hipStreamCreate(&st));
        for (int i = 0; i < 2; ++i) CK(hipMemcpyAsync(b, a, BIG, hipMemcpyDeviceToDevice, st));   // warm
        CK(hipStreamSynchronize(st));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 6; ++i) CK(hipMemcpyAsync(b, a, BIG, hipMemcpyDeviceToDevice, st));
        CK(hipStreamSynchronize(st));
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 6;
        std::printf("[%s] DtoD copy: %.0f GB/s effective read+write (%.0f GB/s one-way)\n",
                    p.name, 2 * BIG / s / 1e9, BIG / s / 1e9);

        float* h; CK(hipHostMalloc(&h, BIG, hipHostMallocMapped));
        std::memset(h, 3, 4096);
        CK(hipMemcpyAsync(a, h, BIG, hipMemcpyHostToDevice, st)); CK(hipStreamSynchronize(st));  // warm
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) { CK(hipMemcpyAsync(a, h, BIG, hipMemcpyHostToDevice, st)); CK(hipStreamSynchronize(st)); }
        s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 4;
        std::printf("[%s] pinned HtoD: %.1f GB/s\n", p.name, BIG / s / 1e9);
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) { CK(hipMemcpyAsync(h, a, BIG, hipMemcpyDeviceToHost, st)); CK(hipStreamSynchronize(st)); }
        s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 4;
        std::printf("[%s] pinned DtoH: %.1f GB/s\n", p.name, BIG / s / 1e9);

        // tiny round trip: 12 KB (3072 floats, one exchange slot) copy + sync latency
        CK(hipMemcpyAsync(a, h, 12288, hipMemcpyHostToDevice, st)); CK(hipStreamSynchronize(st));
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2000; ++i) { CK(hipMemcpyAsync(a, h, 12288, hipMemcpyHostToDevice, st)); CK(hipStreamSynchronize(st)); }
        s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[%s] 12 KB HtoD round-trip incl. sync: %.2f us\n", p.name, s / 2000 * 1e6);
        CK(hipHostFree(h)); CK(hipFree(a)); CK(hipFree(b));
    }
    return 0;
}
