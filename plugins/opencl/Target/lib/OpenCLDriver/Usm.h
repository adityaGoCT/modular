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
//
// The Intel unified shared memory (USM) entry points behind every memory
// handle. The HAL passes a handle's "address" to kernels as a raw pointer,
// and a core `cl_mem` is an opaque object rather than an address, so device
// memory must be USM.
//
// A device that reports OpenCL 2.0 coarse-grain buffer SVM but not Intel USM
// gets the same table backed by SVM: `clSVMAlloc` pointers are raw device
// addresses too, so the rest of the driver is unchanged. Device memory is
// coarse-grain; host (pinned) memory is a fine-grain buffer, which the host can
// touch without a map.
//
//===----------------------------------------------------------------------===//

#ifndef PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_USM_H
#define PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_USM_H

#include "OpenCLApi.h"

#include <CL/cl.h>
#include <CL/cl_ext.h>

#include <optional>

struct UsmApi {
  clHostMemAllocINTEL_fn clHostMemAllocINTEL = nullptr;
  clDeviceMemAllocINTEL_fn clDeviceMemAllocINTEL = nullptr;
  clMemBlockingFreeINTEL_fn clMemBlockingFreeINTEL = nullptr;
  clEnqueueMemcpyINTEL_fn clEnqueueMemcpyINTEL = nullptr;
  clEnqueueMemFillINTEL_fn clEnqueueMemFillINTEL = nullptr;
  /// Binds pointer arguments in `M_driver_queue_execute`. Resolved with the
  /// rest so a device that cannot pass a USM pointer to a kernel never gets
  /// memory it cannot use.
  clSetKernelArgMemPointerINTEL_fn clSetKernelArgMemPointerINTEL = nullptr;
};

/// The USM table for `device`, or nothing when the device does not list
/// `cl_intel_unified_shared_memory`, reports no device-memory capability, or
/// any entry point fails to resolve. The entry points come from
/// `clGetExtensionFunctionAddressForPlatform` because an ICD loader does not
/// export extension functions.
std::optional<UsmApi> resolveUsm(const OpenCLApi &api, cl_platform_id platform,
                                 cl_device_id device);

/// Records the in-order queues of each `cl_context`. `clSVMFree` does not wait
/// for enqueued commands, unlike `clMemBlockingFreeINTEL`, so the SVM free
/// finishes the context's queues first. Called where a queue is created and
/// before it is released.
void trackQueue(cl_context context, cl_command_queue queue);
void untrackQueue(cl_context context, cl_command_queue queue);

#endif // PLUGINS_OPENCL_TARGET_LIB_OPENCLDRIVER_USM_H
