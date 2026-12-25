// ringbw.hip: the wire the engine's XDMA=0 exchange actually rides — GPU kernels reading and
// writing 64-bit words in mapped pinned host memory. k_join sends+spins+reads at word
// granularity; also try float4-ish (16 B = two words) batching to see the ceiling of a
// restructured exchange. gfx906: no global 128-bit store to sysmem expected, but reads can pair.
// hipcc --offload-arch=gfx906 ringbw.hip -o ringbw
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { hipError_t e_ = (x); if (e_) { printf("ERR %d %s\n", (int)e_, #x); exit(1);} } while (0)

__global__ void wr(unsigned long long* b, size_t n) {  // grid-stride 8 B writes
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += gridDim.x * (size_t)blockDim.x)
        b[i] = 0x1234567800000000ull | (unsigned)i;
}
__global__ void rd(const unsigned long long* b, size_t n, unsigned long long* sink) {
    unsigned long long s = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += gridDim.x * (size_t)blockDim.x)
        s += b[i];
    if (s == 1) *sink = s;
}
__global__ void wr2(unsigned long long* b, size_t n) {  // two words (16 B) per thread iter
    size_t i = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) * 2;
    const size_t st = gridDim.x * (size_t)blockDim.x * 2;
    for (; i + 1 < n; i += st) { b[i] = 0x1ull << 32; b[i + 1] = 0x1ull << 32; }
}
__global__ void wr3(unsigned long long* b, size_t n) {  // 4 words (32 B) per thread iter
    size_t i = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) * 4;
    const size_t st = gridDim.x * (size_t)blockDim.x * 4;
    for (; i + 3 < n; i += st) { b[i] = 2; b[i + 1] = 2; b[i + 2] = 2; b[i + 3] = 2; }
}
int main() {
    const size_t B = 64u << 20, n = B / 8;
    void* hb;
    CK(hipHostMalloc(&hb, B, hipHostMallocMapped));
    unsigned long long* h = (unsigned long long*)hb;
    unsigned long long* d;
    CK(hipHostGetDevicePointer((void**)&d, hb, 0));
    unsigned long long* sink;
    CK(hipMalloc(&sink, 8));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    float ms;
    auto bench = [&](const char* nm, auto launch) {
        launch();
        CK(hipDeviceSynchronize());
        CK(hipEventRecord(e0));
        for (int i = 0; i < 3; ++i) launch();
        CK(hipEventRecord(e1));
        CK(hipDeviceSynchronize());
        CK(hipEventElapsedTime(&ms, e0, e1));
        std::printf("%-12s %7.1f GB/s (%.1f ms/GB written)\n", nm, 3 * (double)B / (ms * 1e-3) / 1e9, ms / 3e3 * 1000 / (B / 1e9));
    };
    bench("write 8B", [&]() { wr<<<640, 1024>>>(d, n); });
    bench("write 16B", [&]() { wr2<<<640, 1024>>>(d, n); });
    bench("write 32B", [&]() { wr3<<<640, 1024>>>(d, n); });
    bench("read 8B", [&]() { rd<<<640, 1024>>>(d, n, sink); });
    // copy engine for reference (H2D and D2H over the same wire, DMA):
    char* db;
    CK(hipMalloc(&db, B));
    CK(hipMemcpyAsync(db, hb, B, hipMemcpyHostToDevice));
    CK(hipDeviceSynchronize());
    CK(hipEventRecord(e0));
    for (int i = 0; i < 3; ++i) CK(hipMemcpyAsync(db, hb, B, hipMemcpyHostToDevice));
    CK(hipEventRecord(e1));
    CK(hipDeviceSynchronize());
    CK(hipEventElapsedTime(&ms, e0, e1));
    std::printf("%-12s %7.1f GB/s\n", "DMA H2D", 3 * (double)B / (ms * 1e-3) / 1e9);
    CK(hipEventRecord(e0));
    for (int i = 0; i < 3; ++i) CK(hipMemcpyAsync(hb, db, B, hipMemcpyDeviceToHost));
    CK(hipEventRecord(e1));
    CK(hipDeviceSynchronize());
    CK(hipEventElapsedTime(&ms, e0, e1));
    std::printf("%-12s %7.1f GB/s\n", "DMA D2H", 3 * (double)B / (ms * 1e-3) / 1e9);
    return 0;
}
