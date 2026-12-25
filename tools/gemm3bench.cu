// gemm3bench.cu (24 Dec 2026, gfx906 port work): k_gemm3 (mg_pf3.cuh) template variants on the
// engine's real shapes, 1024/2048 tokens — which knob (decoder SD, fold FS, swizzle XO, unroll
// UR, threads NT) is worth what on THIS ISA. The engine runs <NB,256,16,8,8, FS1, XO1, SD1, 8, 0, PD1>.
// Random Q4_K weights of sane scale (sd sc < 0.0624 so the short decoder applies), f16 tokens.
//   hipcc -x hip --offload-arch=gfx906 -O3 -DMG_PF3_BENCH -I../src ... ; ./gemm3bench [T] [reps]
#include <cstring>
#include <vector>

#include "mg_pf.cuh"

using namespace mg;

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 1024, reps = argc > 2 ? std::atoi(argv[2]) : 7;
    CK(cudaSetDevice(0));
    struct Shape {
        const char* name;
        int M, nb;
    } shapes[] = {{"qkvg", 2 * QC + 2 * HD, NBN}, {"gu", 2 * FFC, NBN}, {"down", N, NBD}};
    uint64_t st = 0x9e3779b97f4a7c15ull;
    auto rnd = [&]() { st = st * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (st >> 33); };
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (auto& s : shapes) {
        const int K = s.nb * QK;
        const size_t qbytes = (size_t) s.M * s.nb * QB;
        std::vector<uint8_t> hq(qbytes);
        for (size_t i = 0; i < qbytes; i += 4) { const uint32_t v = rnd(); std::memcpy(&hq[i], &v, 4); }
        for (size_t b = 0; b < qbytes; b += QB) {           // sane scales: d ~ f16 exp 16, sc 0..63 -> d*sc << 0.0624
            const uint16_t d = 0x1C00 + (rnd() & 0x3FF), dm = 0x1800 + (rnd() & 0x3FF);
            std::memcpy(&hq[b], &d, 2); std::memcpy(&hq[b + 2], &dm, 2);
        }
        std::vector<__half> hx((size_t) T * K);
        for (auto& v : hx) v = __float2half(((int) (rnd() % 2001) - 1000) / 500.f);
        uint8_t* Wq; __half* X; float* Y;
        CK(cudaMalloc(&Wq, qbytes)); CK(cudaMalloc(&X, hx.size() * 2)); CK(cudaMalloc(&Y, (size_t) T * s.M * 4));
        CK(cudaMemcpy(Wq, hq.data(), qbytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(X, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        const dim3 g128(cdiv(s.M, 128), cdiv(T, 128)), g64(cdiv(s.M, 128), cdiv(T, 64));
        const int NB = s.nb;
        auto time = [&](auto launch) {
            launch();
            CK(cudaEventRecord(e0));
            for (int i = 0; i < reps; ++i) launch();
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            return ms / reps;
        };
        const double flop = 2.0 * s.M * (double) K * T;
        // (FS, XO, SD, UR, PD, LO) variants at the engine's tile; NB, NT templated per case
        float t[12]; int i = 0;
#define G3(NT, FS, XO, SD, UR, PD, LO, g) t[i++] = time([&]() { \
            if (NB == NBN) k_gemm3<NBN, NT, 16, 8, 8, FS, XO, SD, UR, 0, PD, LO><<<g, NT>>>(Wq, X, T, Y, s.M, nullptr); \
            else           k_gemm3<NBD, NT, 16, 8, 8, FS, XO, SD, UR, 0, PD, LO><<<g, NT>>>(Wq, X, T, Y, s.M, nullptr); })
        G3(256, 1, 1, 1, 8, 1, 0, g128);    // 0 engine default
        G3(256, 1, 1, 0, 8, 1, 0, g128);    // 1 wide decoder (SD 0)
        G3(256, 0, 1, 1, 8, 1, 0, g128);    // 2 no HADD2.F32 fold
        G3(256, 1, 0, 1, 8, 1, 0, g128);    // 3 classic swizzle (XO 0)
        G3(256, 1, 1, 1, 4, 1, 0, g128);    // 4 half unroll
        G3(256, 1, 1, 1, 8, 0, 0, g128);    // 5 PD 0
        G3(256, 1, 1, 1, 8, 1, 1, g128);    // 6 LO 1
        G3(128, 1, 1, 1, 8, 1, 0, g64);      // 7 NT 128 (BT 64)
        G3(256, 1, 2, 1, 8, 1, 0, g128);    // 8 XO 2 (per-row xor)
        G3(256, 1, 1, 1, 2, 1, 0, g128);    // 9 UR 2
        const char* nm[] = {"engine", "SD0 wide", "FS0", "XO0 swz", "UR4", "PD0", "LO1", "NT128", "XO2", "UR2"};
        std::printf("%-5s M %5d K %5d T %d:\n", s.name, s.M, K, T);
        const double wt = (double) qbytes * (T / 128.0);   // every token tile streams all weights
        for (i = 0; i < 10; ++i)
            std::printf("   %-10s %8.2f ms  %6.2f TF/s  %5.0f GB/s w\n", nm[i], t[i], flop / (t[i] * 1e-3) / 1e12,
                        wt / (t[i] * 1e-3) / 1e9);
    }
    return 0;
}
