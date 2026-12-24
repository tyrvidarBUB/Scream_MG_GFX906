#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#define CK(x) do { hipError_t e = (x); if (e) { std::printf("ERR %s @%d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)
int main() {
    int n = 0; CK(hipGetDeviceCount(&n));
    const size_t SZ = 1ull << 26;   // 64 MiB: big enough to stream, small enough to not saturate PCIe forever
    for (int d = 0; d < n; ++d) {
        CK(hipSetDevice(d));
        hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, d));
        float *a, *b; CK(hipMalloc(&a, SZ)); CK(hipMalloc(&b, SZ));
        CK(hipMemset(a, 1, SZ)); hipStream_t st; CK(hipStreamCreate(&st));
        for (int i = 0; i < 3; ++i) CK(hipMemcpyAsync(b, a, SZ, hipMemcpyDeviceToDevice, st));
        CK(hipStreamSynchronize(st));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) CK(hipMemcpyAsync(b, a, SZ, hipMemcpyDeviceToDevice, st));
        CK(hipStreamSynchronize(st));
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 20;
        std::printf("[%s] DtoD 64MiB: %.0f GB/s r+w (%.0f one-way)\n", p.name, 2.0 * SZ / s / 1e9, 1.0 * SZ / s / 1e9);
        CK(hipFree(a)); CK(hipFree(b));
    }
    return 0;
}
