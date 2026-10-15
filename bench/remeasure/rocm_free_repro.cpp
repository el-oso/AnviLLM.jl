// Build: hipcc -O2 --offload-arch=gfx1201 -o rocm_free_repro rocm_free_repro.cpp
// After 1 GiB of pool memory is written and freed with hipFreeAsync, 20 small buffers are
// allocated from the pool and uploaded from pageable host memory; prints the buffers that
// read back wrong ("(0)": all zeros). On ROCm 7.1 with kernel 7.0.0-34 (R9700, gfx1201)
// buffers 1-13 read back as zeros: the first upload over 16 KiB (buffer 14) zeroes them.
// Flags select variants: nofree (keep the 1 GiB), malloc (hipMalloc and hipFree instead of
// the stream-ordered pool), syncall (synchronize after every copy), pinned (upload from
// hipHostMalloc memory), nomemset (write the 1 GiB by copy), nodummy (no 4-byte memset
// first), prefill (memset each buffer to a pattern before its upload), pinnedread (read
// back into pinned memory), hostalloc / devalloc (a 4 KiB hipHostMalloc / hipMalloc and
// free right after the 1 GiB free).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <set>
#include <vector>
#include <cstdlib>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e)); exit(1); } } while (0)

int main(int argc, char** argv) {
  std::set<std::string> f(argv + 1, argv + argc);
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  auto alloc = [&](size_t n) { void* p = nullptr;
    if (f.count("malloc")) CHECK(hipMalloc(&p, n)); else CHECK(hipMallocAsync(&p, n, s));
    return p; };
  auto release = [&](void* p) { if (f.count("malloc")) CHECK(hipFree(p)); else CHECK(hipFreeAsync(p, s)); };

  const size_t B = size_t(256) << 20;
  std::vector<void*> big;
  std::vector<float> src(f.count("nomemset") ? B / 4 : 0, 1.5f);
  for (int i = 0; i < 4; ++i) {
    void* p = alloc(B);
    if (f.count("nomemset")) CHECK(hipMemcpyHtoDAsync((hipDeviceptr_t)p, src.data(), B, s));
    else { float v = 1.5f; uint32_t bits; memcpy(&bits, &v, 4);
           CHECK(hipMemsetD32Async((hipDeviceptr_t)p, bits, B / 4, s)); }
    big.push_back(p);
  }
  CHECK(hipStreamSynchronize(s));
  if (!f.count("nofree")) for (void* p : big) release(p);
  CHECK(hipStreamSynchronize(s));
  if (f.count("hostalloc")) { void* h; CHECK(hipHostMalloc(&h, 4096)); CHECK(hipHostFree(h)); }
  if (f.count("devalloc")) { void* d; CHECK(hipMalloc(&d, 4096)); CHECK(hipFree(d)); }
  if (!f.count("nodummy")) {
    void* dummy = alloc(4);
    CHECK(hipMemsetD32Async((hipDeviceptr_t)dummy, 0, 1, s));
    CHECK(hipStreamSynchronize(s));
  }
  const int N = 20;
  std::vector<float*> hosts(N);
  std::vector<size_t> lens(N);
  std::vector<void*> devs(N);
  for (int k = 0; k < N; ++k) {
    lens[k] = 300 * (k + 1);
    if (f.count("pinned")) CHECK(hipHostMalloc((void**)&hosts[k], lens[k] * 4));
    else hosts[k] = (float*)malloc(lens[k] * 4);
    for (size_t i = 0; i < lens[k]; ++i) hosts[k][i] = float(k + 1) + 0.5f;
    devs[k] = alloc(lens[k] * 4);
    if (f.count("prefill")) { CHECK(hipMemsetD32Async((hipDeviceptr_t)devs[k], 0x42424242u, lens[k], s)); CHECK(hipStreamSynchronize(s)); }
    CHECK(hipMemcpyHtoDAsync((hipDeviceptr_t)devs[k], hosts[k], lens[k] * 4, s));
    if (f.count("syncall")) CHECK(hipStreamSynchronize(s));
  }
  CHECK(hipStreamSynchronize(s));
  std::string flags;
  for (auto& x : f) flags += x + " ";
  printf("[%s] wrong:", flags.c_str());
  int nwrong = 0;
  for (int k = 0; k < N; ++k) {
    float* back = nullptr;
    if (f.count("pinnedread")) CHECK(hipHostMalloc((void**)&back, lens[k] * 4)); else back = (float*)malloc(lens[k] * 4);
    CHECK(hipMemcpyDtoH(back, (hipDeviceptr_t)devs[k], lens[k] * 4));
    bool ok = true, zero = true, pat = true; float pv; { uint32_t b = 0x42424242u; memcpy(&pv, &b, 4); }
    for (size_t i = 0; i < lens[k]; ++i) { ok &= back[i] == hosts[k][i]; zero &= back[i] == 0.0f; pat &= back[i] == pv; }
    if (!ok) { printf(" %d%s", k + 1, zero ? "(0)" : pat ? "(pattern)" : "(?)"); ++nwrong; }
  }
  printf("%s\n", nwrong ? "" : " none");
  return 0;
}
