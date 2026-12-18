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

#include "Usm.h"

#include <algorithm>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
/// What the SVM table tracks across calls. Created on first use and never
/// destroyed, so no global constructor or destructor runs.
struct SvmRegistry {
  std::mutex mutex;
  std::unordered_map<cl_context, std::vector<cl_command_queue>> queues;
  /// Every live `clSVMAlloc` pointer. `clSVMFree` reports nothing and leaves
  /// any other pointer undefined, so the free refuses one that is not here,
  /// as the USM runtimes do.
  std::unordered_set<void *> pointers;
};

SvmRegistry &registry() {
  static SvmRegistry *instance = new SvmRegistry;
  return *instance;
}

void *remember(void *ptr) {
  if (ptr != nullptr) {
    SvmRegistry &r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.pointers.insert(ptr);
  }
  return ptr;
}

void *CL_API_CALL svmHostAlloc(cl_context context,
                               const cl_mem_properties_intel * /*properties*/,
                               size_t size, cl_uint alignment, cl_int *err) {
  // Fine-grain: the HAL writes pinned host memory directly, without a map.
  void *ptr = remember(openCLApi()->clSVMAlloc(
      context, CL_MEM_READ_WRITE | CL_MEM_SVM_FINE_GRAIN_BUFFER, size,
      alignment));
  if (err != nullptr)
    *err = ptr != nullptr ? CL_SUCCESS : CL_MEM_OBJECT_ALLOCATION_FAILURE;
  return ptr;
}

void *CL_API_CALL svmDeviceAlloc(cl_context context, cl_device_id /*device*/,
                                 const cl_mem_properties_intel * /*properties*/,
                                 size_t size, cl_uint alignment, cl_int *err) {
  void *ptr = remember(
      openCLApi()->clSVMAlloc(context, CL_MEM_READ_WRITE, size, alignment));
  if (err != nullptr)
    *err = ptr != nullptr ? CL_SUCCESS : CL_MEM_OBJECT_ALLOCATION_FAILURE;
  return ptr;
}

cl_int CL_API_CALL svmBlockingFree(cl_context context, void *ptr) {
  const OpenCLApi *api = openCLApi();
  std::vector<cl_command_queue> pending;
  {
    SvmRegistry &r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    if (r.pointers.erase(ptr) == 0)
      return CL_INVALID_VALUE;
    auto it = r.queues.find(context);
    if (it != r.queues.end())
      pending = it->second;
  }
  for (cl_command_queue queue : pending)
    if (cl_int err = api->clFinish(queue))
      return err;
  api->clSVMFree(context, ptr);
  return CL_SUCCESS;
}

cl_int CL_API_CALL svmMemcpy(cl_command_queue queue, cl_bool blocking,
                             void *dst, const void *src, size_t size,
                             cl_uint numEvents, const cl_event *waitList,
                             cl_event *event) {
  return openCLApi()->clEnqueueSVMMemcpy(queue, blocking, dst, src, size,
                                         numEvents, waitList, event);
}

cl_int CL_API_CALL svmMemFill(cl_command_queue queue, void *dst,
                              const void *pattern, size_t patternSize,
                              size_t size, cl_uint numEvents,
                              const cl_event *waitList, cl_event *event) {
  return openCLApi()->clEnqueueSVMMemFill(queue, dst, pattern, patternSize,
                                          size, numEvents, waitList, event);
}

cl_int CL_API_CALL svmSetKernelArgPointer(cl_kernel kernel, cl_uint index,
                                          const void *value) {
  return openCLApi()->clSetKernelArgSVMPointer(kernel, index, value);
}

/// The SVM-backed table, or nothing when the runtime lacks an SVM entry point
/// or the device reports no coarse-grain buffer SVM.
std::optional<UsmApi> resolveSvm(const OpenCLApi &api, cl_device_id device) {
  if (!api.clSVMAlloc || !api.clSVMFree || !api.clEnqueueSVMMemcpy ||
      !api.clEnqueueSVMMemFill || !api.clSetKernelArgSVMPointer)
    return std::nullopt;
  cl_device_svm_capabilities caps = 0;
  if (api.clGetDeviceInfo(device, CL_DEVICE_SVM_CAPABILITIES, sizeof(caps),
                          &caps, nullptr) != CL_SUCCESS ||
      !(caps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER))
    return std::nullopt;
  UsmApi svm;
  svm.clHostMemAllocINTEL = svmHostAlloc;
  svm.clDeviceMemAllocINTEL = svmDeviceAlloc;
  svm.clMemBlockingFreeINTEL = svmBlockingFree;
  svm.clEnqueueMemcpyINTEL = svmMemcpy;
  svm.clEnqueueMemFillINTEL = svmMemFill;
  svm.clSetKernelArgMemPointerINTEL = svmSetKernelArgPointer;
  return svm;
}
} // namespace

void trackQueue(cl_context context, cl_command_queue queue) {
  SvmRegistry &r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  r.queues[context].push_back(queue);
}

void untrackQueue(cl_context context, cl_command_queue queue) {
  SvmRegistry &r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  auto it = r.queues.find(context);
  if (it == r.queues.end())
    return;
  std::vector<cl_command_queue> &queues = it->second;
  queues.erase(std::remove(queues.begin(), queues.end(), queue), queues.end());
  if (queues.empty())
    r.queues.erase(it);
}

static bool listsUsmExtension(const OpenCLApi &api, cl_device_id device) {
  size_t size = 0;
  if (api.clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, 0, nullptr, &size) !=
          CL_SUCCESS ||
      size == 0)
    return false;
  std::string extensions(size, '\0');
  if (api.clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, size, extensions.data(),
                          nullptr) != CL_SUCCESS)
    return false;
  // A substring match would also accept a longer extension name that merely
  // starts with this one.
  std::istringstream tokens(extensions.c_str());
  std::string token;
  while (tokens >> token)
    if (token == "cl_intel_unified_shared_memory")
      return true;
  return false;
}

std::optional<UsmApi> resolveUsm(const OpenCLApi &api, cl_platform_id platform,
                                 cl_device_id device) {
  if (!listsUsmExtension(api, device))
    return resolveSvm(api, device);

  // A runtime may list the extension yet support only host or shared
  // allocations; device memory is what the HAL allocates.
  cl_device_unified_shared_memory_capabilities_intel caps = 0;
  if (api.clGetDeviceInfo(device, CL_DEVICE_DEVICE_MEM_CAPABILITIES_INTEL,
                          sizeof(caps), &caps, nullptr) != CL_SUCCESS ||
      caps == 0)
    return std::nullopt;

  UsmApi usm;
  auto resolve = [&](const char *name, auto &slot) {
    slot = reinterpret_cast<std::remove_reference_t<decltype(slot)>>(
        api.clGetExtensionFunctionAddressForPlatform(platform, name));
    return slot != nullptr;
  };
#define RESOLVE(name) resolve(#name, usm.name)
  bool resolved =
      RESOLVE(clHostMemAllocINTEL) && RESOLVE(clDeviceMemAllocINTEL) &&
      RESOLVE(clMemBlockingFreeINTEL) && RESOLVE(clEnqueueMemcpyINTEL) &&
      RESOLVE(clEnqueueMemFillINTEL) && RESOLVE(clSetKernelArgMemPointerINTEL);
#undef RESOLVE
  if (!resolved)
    return std::nullopt;
  return usm;
}
