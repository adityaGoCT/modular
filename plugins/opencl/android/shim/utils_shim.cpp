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

#include "Target/lib/Support/Utils.h"

#include <cstring>

namespace M::Target {
void copyStatusMessage(char *dst, int64_t size, const char *src) {
  if (size <= 0)
    return;
  size_t n = std::strlen(src);
  if (static_cast<int64_t>(n) > size - 1)
    n = static_cast<size_t>(size - 1);
  std::memcpy(dst, src, n);
  dst[n] = '\0';
}
} // namespace M::Target
