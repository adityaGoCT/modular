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

// Stand-in for Target/lib/Support/Utils.h for a build without LLVM: the OpenCL
// driver uses only copyStatusMessage from it (shim/utils_shim.cpp).
#ifndef PLUGINS_OPENCL_ANDROID_SHIM_UTILS_H
#define PLUGINS_OPENCL_ANDROID_SHIM_UTILS_H

#include "HAL/M_driver_common.h"
#include "StandardStatus.h"

#include <cstdint>

namespace M::Target {
void copyStatusMessage(char *dstMsgBuf, int64_t dstMsgBufSize,
                       const char *srcMsg);
} // namespace M::Target

#endif // PLUGINS_OPENCL_ANDROID_SHIM_UTILS_H
