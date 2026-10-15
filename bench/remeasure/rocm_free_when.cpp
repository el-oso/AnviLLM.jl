// Build: hipcc -O2 --offload-arch=gfx1201 -o rocm_free_when rocm_free_when.cpp
// After 1 GiB of written pool memory is freed: upload buffers one at a time and, after
// each, re-read every earlier buffer, to find the step at which earlier ones change.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cstdlib>
#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e)); exit(1); } } while (0)
int main() {
  hipStream_t s; CHECK(hipStreamCreate(&s));
  const size_t B = size_t(256) << 20;
  std::vector<char*> big(4);
  for (auto& p : big) { CHECK(hipMallocAsync((void**)&p, B, s)); CHECK(hipMemsetD32Async((hipDeviceptr_t)p, 0x3fc00000u, B / 4, s)); }
  CHECK(hipStreamSynchronize(s));
  for (auto p : big) CHECK(hipFreeAsync(p, s));
  CHECK(hipStreamSynchronize(s));
  const int N = 20;
  std::vector<std::vector<float>> hosts(N);
  std::vector<float*> devs(N);
  std::vector<int> ok_before(N, 1);
  for (int k = 0; k < N; ++k) {
    hosts[k].assign(300 * (k + 1), float(k + 1) + 0.5f);
    CHECK(hipMallocAsync((void**)&devs[k], hosts[k].size() * 4, s));
    CHECK(hipStreamSynchronize(s));
    // Did the allocation alone change earlier buffers?
    int changed_alloc = 0;
    for (int j = 0; j < k; ++j) { std::vector<float> r(hosts[j].size());
      CHECK(hipMemcpyDtoH(r.data(), (hipDeviceptr_t)devs[j], r.size() * 4)); changed_alloc += (r != hosts[j]); }
    CHECK(hipMemcpyHtoDAsync((hipDeviceptr_t)devs[k], hosts[k].data(), hosts[k].size() * 4, s));
    CHECK(hipStreamSynchronize(s));
    int wrong = 0; std::vector<int> idx;
    for (int j = 0; j <= k; ++j) { std::vector<float> r(hosts[j].size());
      CHECK(hipMemcpyDtoH(r.data(), (hipDeviceptr_t)devs[j], r.size() * 4)); if (r != hosts[j]) { ++wrong; idx.push_back(j + 1); } }
    printf("step %2d: buffer at %p; earlier changed by its allocation: %d; wrong after its upload: %d", k + 1, devs[k], changed_alloc, wrong);
    if (!idx.empty()) { printf(" ["); for (int j : idx) printf(" %d", j); printf(" ]"); }
    printf("\n");
  }
  return 0;
}
