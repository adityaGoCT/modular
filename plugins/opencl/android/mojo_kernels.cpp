//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

// Runs Mojo kernels, compiled to SPIR-V by Modular's OpenCL compiler plugin for
// the `adreno850` target, through Modular's OpenCL driver plugin
// (M_driver_* API, the same calls MAX's HAL makes), and checks each result on
// the CPU.
//
//   MODULAR_DRIVER_PLUGINS=opencl@<path>/libOpenCLDriverPlugin.so \
//     ./mojo_kernels <dir with vadd.spv/.name, block_sum.*, matmul_tiled.*>
#include "HAL/M_driver_api.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define M_DRIVER_HAL_SYMBOL(group, name) static M_driver_##name##_func_ptr_t name = nullptr;
#include "HAL/M_driver_hal_symbols.inc"
#undef M_DRIVER_HAL_SYMBOL

static M_driver_driver_t driver;
static M_driver_context_t ctx;
static M_driver_queue_t queue;

#define CHECK(expr)                                                                                   \
  do {                                                                                                \
    M_driver_status_t s_ = (expr);                                                                    \
    if (s_ != M_DRIVER_STATUS_SUCCESS) {                                                              \
      char m_[512] = "";                                                                              \
      status_message(driver, s_, m_, sizeof m_);                                                      \
      std::fprintf(stderr, "%s:%d: %s -> %d (%s)\n", __FILE__, __LINE__, #expr, (int)s_, m_);         \
      std::exit(1);                                                                                   \
    }                                                                                                 \
  } while (0)

static std::string readFile(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); std::exit(1); }
  return std::string(std::istreambuf_iterator<char>(f), {});
}

struct Kernel {
  M_driver_runtime_bundle_t bundle = nullptr;
  M_driver_function_t function = nullptr;
};

static Kernel load(const std::string &dir, const char *kernel) {
  static std::vector<std::string> keep;  // the bundle may reference its bytes
  keep.push_back(readFile(dir + "/" + kernel + ".spv"));
  std::string name = readFile(dir + "/" + kernel + ".name");
  Kernel k;
  M_driver_static_bundle staticBundle{{keep.back().data(), keep.back().size()}, "object", 6};
  CHECK(bundle_load(ctx, &staticBundle, nullptr, &k.bundle));
  CHECK(function_load(ctx, k.bundle, name.c_str(), name.size(), &k.function));
  std::printf("loaded %-13s entry point %s\n", kernel, name.c_str());
  return k;
}

struct Buffer {
  M_driver_memory_t memory = nullptr;
  void *address = nullptr;
  uint64_t bytes = 0;
};

static Buffer alloc(uint64_t bytes) {
  Buffer b;
  b.bytes = bytes;
  CHECK(memory_alloc_sync(ctx, bytes, &b.memory));
  uint64_t address = 0;
  CHECK(memory_property(b.memory, M_DRIVER_MEMORY_PROPERTY_ADDRESS, &address));
  b.address = reinterpret_cast<void *>(address);
  return b;
}

static void upload(const Buffer &b, const void *src) {
  M_driver_memory_view all{b.memory, 0, b.bytes};
  CHECK(copy_to_device_sync(ctx, &all, src));
}

static void download(void *dst, const Buffer &b) {
  M_driver_memory_view all{b.memory, 0, b.bytes};
  CHECK(copy_from_device_sync(ctx, dst, &all));
}

static void launch(const Kernel &k, uint32_t gx, uint32_t gy, uint32_t bx, uint32_t by,
                   std::vector<void *> args, std::vector<uint64_t> sizes) {
  M_driver_queue_execute_config_t config{};
  config.mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU;
  config.config.gpu.grid = {gx, gy, 1};
  config.config.gpu.block = {bx, by, 1};
  CHECK(queue_execute(queue, k.function, &config, args.data(), sizes.data(), (uint32_t)args.size()));
}

int main(int argc, char **argv) {
  std::string dir = argc > 1 ? argv[1] : ".";
  const char *spec = std::getenv("MODULAR_DRIVER_PLUGINS");
  if (!spec || !std::strchr(spec, '@')) { std::fprintf(stderr, "set MODULAR_DRIVER_PLUGINS=opencl@<so>\n"); return 1; }
  void *so = dlopen(std::strchr(spec, '@') + 1, RTLD_NOW);
  if (!so) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
#define M_DRIVER_HAL_SYMBOL(group, name) \
  name = reinterpret_cast<M_driver_##name##_func_ptr_t>(dlsym(so, "M_driver_" #name));
#include "HAL/M_driver_hal_symbols.inc"
#undef M_DRIVER_HAL_SYMBOL

  M_driver_version version{M_DRIVER_INTERFACE_VERSION_MAJOR, M_DRIVER_INTERFACE_VERSION_MINOR,
                           M_DRIVER_INTERFACE_VERSION_PATCH};
  CHECK(create(&version, &driver));
  int64_t count = 0;
  CHECK(device_count(driver, &count));
  M_driver_device_t device;
  CHECK(device_get(driver, 0, &device));
  char devName[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = "", arch[M_DRIVER_DEVICE_PROPERTY_MAX_LEN] = "";
  CHECK(device_property(device, M_DRIVER_DEVICE_PROPERTY_NAME, devName));
  CHECK(device_property(device, M_DRIVER_DEVICE_PROPERTY_ARCH, arch));
  std::printf("devices %lld, device 0: %s, arch %s\n", (long long)count, devName, arch);
  CHECK(context_create(device, &ctx));
  CHECK(queue_create(ctx, &queue));
  int failures = 0;

  // vadd: c = a + b over 1,000,003 floats.
  {
    Kernel k = load(dir, "vadd");
    const int64_t n = 1000003;
    std::vector<float> a(n), b(n), c(n, -1.0f);
    for (int64_t i = 0; i < n; i++) { a[i] = 0.5f * i; b[i] = 3.0f - i; }
    Buffer A = alloc(n * 4), B = alloc(n * 4), C = alloc(n * 4);
    upload(A, a.data()); upload(B, b.data()); upload(C, c.data());
    launch(k, (n + 255) / 256, 1, 256, 1, {&A.address, &B.address, &C.address, (void *)&n}, {8, 8, 8, 8});
    CHECK(queue_synchronize(queue));
    download(c.data(), C);
    int64_t bad = 0;
    for (int64_t i = 0; i < n; i++) bad += c[i] != a[i] + b[i];
    std::printf("vadd          %lld elements, %lld wrong -> %s\n", (long long)n, (long long)bad, bad ? "FAIL" : "PASS");
    failures += bad != 0;
  }

  // block_sum: one partial sum per 256-element block, through local memory and barriers.
  {
    Kernel k = load(dir, "block_sum");
    const int64_t blocks = 4096, n = blocks * 256;
    std::vector<float> in(n), sums(blocks, -1.0f);
    for (int64_t i = 0; i < n; i++) in[i] = (float)((i * 7) % 13) - 6.0f;
    Buffer I = alloc(n * 4), S = alloc(blocks * 4);
    upload(I, in.data()); upload(S, sums.data());
    launch(k, blocks, 1, 256, 1, {&I.address, &S.address, (void *)&n}, {8, 8, 8});
    CHECK(queue_synchronize(queue));
    download(sums.data(), S);
    int64_t bad = 0;
    for (int64_t g = 0; g < blocks; g++) {
      double ref = 0;
      for (int t = 0; t < 256; t++) ref += in[g * 256 + t];
      bad += std::fabs(sums[g] - ref) > 1e-3;
    }
    std::printf("block_sum     %lld blocks of 256, %lld wrong -> %s\n", (long long)blocks, (long long)bad, bad ? "FAIL" : "PASS");
    failures += bad != 0;
  }

  // matmul_tiled: 1024 x 1024 x 1024 fp32, 16 x 16 tiles in local memory.
  {
    Kernel k = load(dir, "matmul_tiled");
    const int64_t n = 1024;
    std::vector<float> a(n * n), b(n * n), c(n * n, 0.0f);
    for (int64_t i = 0; i < n * n; i++) { a[i] = (float)((i * 13) % 17) / 16.0f - 0.5f; b[i] = (float)((i * 7) % 11) / 10.0f - 0.5f; }
    Buffer A = alloc(n * n * 4), B = alloc(n * n * 4), C = alloc(n * n * 4);
    upload(A, a.data()); upload(B, b.data());
    std::vector<void *> args = {&A.address, &B.address, &C.address, (void *)&n};
    launch(k, n / 16, n / 16, 16, 16, args, {8, 8, 8, 8});  // warm-up and pipeline build
    CHECK(queue_synchronize(queue));
    const int reps = 10;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) launch(k, n / 16, n / 16, 16, 16, args, {8, 8, 8, 8});
    CHECK(queue_synchronize(queue));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    download(c.data(), C);
    double maxErr = 0;
    for (int64_t i = 0; i < n; i += 7)
      for (int64_t j = 0; j < n; j += 5) {
        double ref = 0;
        for (int64_t p = 0; p < n; p++) ref += (double)a[i * n + p] * b[p * n + j];
        maxErr = std::fmax(maxErr, std::fabs(c[i * n + j] - ref));
      }
    bool ok = maxErr < 1e-2;
    std::printf("matmul_tiled  1024^3 fp32: %.2f ms (%.0f GFLOP/s), max error %.2e on a sampled grid -> %s\n", ms,
                2.0 * n * n * n / ms / 1e6, maxErr, ok ? "PASS" : "FAIL");
    failures += !ok;
  }

  CHECK(queue_destroy(ctx, queue));
  CHECK(context_destroy(ctx));
  CHECK(destroy(driver));
  std::printf("%s\n", failures ? "SOME KERNELS FAILED" : "ALL PASS");
  return failures != 0;
}
