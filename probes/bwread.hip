#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#define CK(x) do { hipError_t e = (x); if (e) { std::printf("ERR %s @%d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)
__global__ void rd(const float4* __restrict__ a, size_t n4, float* out) {
    float4 s = {0,0,0,0};
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        float4 v = __ldg(a + i);
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    if (s.x == 12345.678f) out[0] = s.x;   // keep loads alive
}
int main() {
    int n = 0; CK(hipGetDeviceCount(&n));
    const size_t BYTES = 1ull << 31;   // 2 GiB stream (>> any L2)
    for (int d = 0; d < n; ++d) {
        CK(hipSetDevice(d));
        hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, d));
        float *a, *o; CK(hipMalloc(&a, BYTES)); CK(hipMalloc(&o, 4));
        CK(hipMemset(a, 1, BYTES));
        hipStream_t st; CK(hipStreamCreate(&st));
        rd<<<1024, 256, 0, st>>>((const float4*) a, BYTES / 16, o); CK(hipStreamSynchronize(st));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) rd<<<1024, 256, 0, st>>>((const float4*) a, BYTES / 16, o);
        CK(hipStreamSynchronize(st));
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 5;
        std::printf("[%s] read stream 2GiB: %.0f GB/s\n", p.name, BYTES / s / 1e9);
        CK(hipFree(a)); CK(hipFree(o));
    }
    return 0;
}
