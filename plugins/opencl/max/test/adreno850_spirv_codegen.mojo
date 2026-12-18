# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Compiles Mojo kernels to SPIR-V for the Qualcomm Adreno 850, with no device.

Each kernel's SPIR-V binary goes to `$TEST_UNDECLARED_OUTPUTS_DIR/<kernel>.spv`
and its entry-point name to `<kernel>.name`, for a launcher on the phone.
"""

from std.compile import compile_info
from std.memory import unsafe_stack_allocation
from std.os import getenv
from std.testing import TestSuite, assert_equal, assert_true

from max._plugin.opencl.targets import _adreno850_target
from max.gpu import block_dim, block_idx, global_idx, thread_idx
from max.gpu.sync import barrier

comptime _F32Ptr = Pointer[Float32, MutUntrackedOrigin]
comptime _TILE = 16


def _save[
    func_type: TrivialRegisterPassable,
    //,
    func: func_type,
    kernel: StaticString,
]() raises:
    var obj = compile_info[
        func, emission_kind="object", target=_adreno850_target
    ]()
    var asm = compile_info[func, emission_kind="asm", target=_adreno850_target]()
    var bytes = obj.asm.as_bytes()
    assert_true(len(bytes) > 4, "empty SPIR-V object")
    # The SPIR-V magic number 0x07230203, little-endian.
    assert_equal(Int(bytes[0]), 0x03)
    assert_equal(Int(bytes[3]), 0x07)
    assert_true("OpEntryPoint Kernel" in asm.asm, "no kernel entry point")
    var outputs = getenv("TEST_UNDECLARED_OUTPUTS_DIR")
    if outputs:
        with open(String(outputs, "/", kernel, ".spv"), "w") as f:
            f.write_bytes(bytes)
        with open(String(outputs, "/", kernel, ".name"), "w") as f:
            f.write(String(obj.function_name))
        with open(String(outputs, "/", kernel, ".spvasm"), "w") as f:
            f.write(String(asm.asm))


def test_vadd() raises:
    def vadd(a: _F32Ptr, b: _F32Ptr, c: _F32Ptr, n: Int):
        var i = global_idx.x
        if i < n:
            c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[]

    _save[vadd, "vadd"]()


def test_block_sum() raises:
    def block_sum(inp: _F32Ptr, sums: _F32Ptr, n: Int):
        var smem = unsafe_stack_allocation[
            256, Float32, address_space=.shared
        ]()
        var t = thread_idx.x
        smem.unsafe_offset(t)[] = inp.unsafe_offset(global_idx.x)[]
        # `n` is a kernel argument, so the branch is uniform.
        if n > 0:
            barrier()
        var stride = block_dim.x // 2
        while stride > 0:
            if t < stride:
                smem.unsafe_offset(t)[] += smem.unsafe_offset(t + stride)[]
            barrier()
            stride //= 2
        if t == 0:
            sums.unsafe_offset(block_idx.x)[] = smem.unsafe_offset(0)[]

    _save[block_sum, "block_sum"]()


def test_matmul_tiled() raises:
    # C = A B for n x n row-major matrices, n a multiple of 16; one 16 x 16
    # work-group per output tile, both operand tiles staged in local memory.
    def matmul_tiled(a: _F32Ptr, b: _F32Ptr, c: _F32Ptr, n: Int):
        var a_tile = unsafe_stack_allocation[
            _TILE * _TILE, Float32, address_space=.shared
        ]()
        var b_tile = unsafe_stack_allocation[
            _TILE * _TILE, Float32, address_space=.shared
        ]()
        var tx = thread_idx.x
        var ty = thread_idx.y
        var row = block_idx.y * _TILE + ty
        var col = block_idx.x * _TILE + tx
        var acc = Float32(0)
        for t in range(n // _TILE):
            a_tile.unsafe_offset(ty * _TILE + tx)[] = a.unsafe_offset(
                row * n + t * _TILE + tx
            )[]
            b_tile.unsafe_offset(ty * _TILE + tx)[] = b.unsafe_offset(
                (t * _TILE + ty) * n + col
            )[]
            barrier()
            for k in range(_TILE):
                acc += (
                    a_tile.unsafe_offset(ty * _TILE + k)[]
                    * b_tile.unsafe_offset(k * _TILE + tx)[]
                )
            barrier()
        c.unsafe_offset(row * n + col)[] = acc

    _save[matmul_tiled, "matmul_tiled"]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
