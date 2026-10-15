// Per-launch time of a trivial one-dimensional copy kernel at thread counts around 65536
// and 131072, for several workgroup sizes. On gfx1201 with ROCm 7.1 a dispatch whose thread
// count is a multiple of 65536, or (for workgroups of 256 or more threads) a little below
// one, takes over 20 µs instead of about 3 µs; one count above it is back to normal. No
// Julia is involved, so the effect is in the ROCm stack, not in AMDGPU.jl.
//
//   hipcc --offload-arch=gfx1201 -O2 -o dispatch_band dispatch_band.hip && ./dispatch_band
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void cp(float* y, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = x[i] * 2.0f;
}
static float timeit(int nb, int wg, float* y, float* x, hipEvent_t a, hipEvent_t b) {
    cp<<<nb, wg>>>(y, x);
    (void)hipDeviceSynchronize();
    float best = 1e9f;
    for (int r = 0; r < 3; ++r) {
        (void)hipEventRecord(a);
        for (int k = 0; k < 1000; ++k) cp<<<nb, wg>>>(y, x);
        (void)hipEventRecord(b);
        (void)hipEventSynchronize(b);
        float ms; (void)hipEventElapsedTime(&ms, a, b);
        if (ms < best) best = ms;
    }
    return best * 1000.0f / 1000.0f;
}
int main() {
    float *x, *y;
    (void)hipMalloc(&x, 300000 * sizeof(float));
    (void)hipMalloc(&y, 300000 * sizeof(float));
    hipEvent_t a, b;
    (void)hipEventCreate(&a); (void)hipEventCreate(&b);
    int wgs[] = {32, 64, 128, 512, 1024};
    int threads[] = {64512, 64768, 65024, 65536, 66560, 130048, 131072, 132096};
    for (int wg : wgs) {
        for (int t : threads) {
            if (t % wg) continue;
            printf("wg=%4d threads=%6d blocks=%5d  %.2f us\n", wg, t, t / wg, timeit(t / wg, wg, y, x, a, b));
        }
    }
    return 0;
}
