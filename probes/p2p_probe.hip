// p2p_probe.hip: can these two gfx906 cards do PCIe peer-to-peer at all, and at what speed?
// hip peer copy vs engine-style pinned-host ring (write+read across the same wire).
// hipcc --offload-arch=gfx906 p2p_probe.hip -o p2p_probe
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CK(x) do { hipError_t e = (x); if (e) { printf("ERR %d %s\n", (int)e, #x); exit(1);} } while (0)
int main() {
    int nd = 0;
    CK(hipGetDeviceCount(&nd));
    printf("devices: %d\n", nd);
    for (int a = 0; a < nd; ++a)
        for (int b = 0; b < nd; ++b)
            if (a != b) {
                int v = 0;
                CK(hipDeviceCanAccessPeer(&v, a, b));
                printf("canAccessPeer %d->%d: %d\n", a, b, v);
            }
    // host ring bandwidth: pinned buffer, one writer thread + reader loop, both CPUs (memcpy style)
    const size_t B = 40u << 20;
    char* hb;
    CK(hipHostMalloc(&hb, B, hipHostMallocMapped));
    float ms = 0.f;
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (int d = 0; d < 2 && d < nd; ++d) {
        CK(hipSetDevice(d));
        char* db;
        CK(hipMalloc(&db, B));
        CK(hipMemcpyAsync(db, hb, B, hipMemcpyHostToDevice));  // warm
        CK(hipDeviceSynchronize());
        CK(hipEventRecord(e0));
        for (int i = 0; i < 6; ++i) CK(hipMemcpyAsync(db, hb, B, hipMemcpyHostToDevice));
        CK(hipEventRecord(e1));
        CK(hipDeviceSynchronize());
        CK(hipEventElapsedTime(&ms, e0, e1));
        printf("dev%d H2D pinned: %6.1f GB/s\n", d, 6 * (double)B / (ms * 1e-3) / 1e9);
        CK(hipFree(db));
    }
    // peer copy if available: device0 -> device1
    if (nd >= 2) {
        int v = 0;
        CK(hipDeviceCanAccessPeer(&v, 0, 1));
        if (v) {
            char *p0, *p1;
            CK(hipSetDevice(0)); CK(hipDeviceEnablePeerAccess(1, 0)); CK(hipMalloc(&p0, B)); CK(hipMemset(p0, 1, B));
            CK(hipSetDevice(1)); CK(hipMalloc(&p1, B));
            CK(hipSetDevice(0));
            CK(hipEventRecord(e0));
            for (int i = 0; i < 6; ++i) CK(hipMemcpyPeerAsync(p1, 1, p0, 0, B));
            CK(hipEventRecord(e1));
            CK(hipDeviceSynchronize());
            CK(hipEventElapsedTime(&ms, e0, e1));
            printf("peer D2D:    %6.1f GB/s\n", 6 * (double)B / (ms * 1e-3) / 1e9);
        } else
            printf("peer D2D unavailable (canAccessPeer=0)\n");
    }
    // CPU-side ring ping-pong estimate: write+read 40 MB through pinned memory
    char* h2;
    h2 = (char*)malloc(B);
    memset(hb, 7, B);
    volatile size_t s = 0;
    double t;
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    for (int i = 0; i < 20; ++i) { memcpy(h2, hb, B); s += h2[1]; }  // read side
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    t = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
    printf("host ring read: %6.1f GB/s (write once, read %s)\n", 20 * (double)B / t / 1e9, "20x");
    return 0;
}
