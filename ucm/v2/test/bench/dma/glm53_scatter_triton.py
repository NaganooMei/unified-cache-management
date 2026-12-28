# SPDX-License-Identifier: Apache-2.0
# Based on the vLLM-Ascend batch_memcpy_kernel (v0.30.0), with fixed GLM
# tensor count, pre-uploaded pointer tables and a stream per lane.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import traceback

if os.environ.get("TASK_QUEUE_ENABLE") != "0":
    raise RuntimeError("Disable the torch_npu host queue before loading torch")

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def scatter_block(src_table, dst_table, sizes, TILE: tl.constexpr):
    # One program per tensor. Raw byte copies preserve every KV representation.
    tensor = tl.program_id(0)
    src = tl.load(src_table + tensor).to(tl.pointer_type(tl.uint8))
    dst = tl.load(dst_table + tensor).to(tl.pointer_type(tl.uint8))
    length = tl.load(sizes + tensor)
    idx = tl.arange(0, TILE)
    for start in range(0, length, TILE):
        off = idx + start
        valid = off < length
        data = tl.load(src + off, mask=valid, other=0)
        tl.store(dst + off, data, mask=valid)


class Scatter:
    def __init__(self, device, blocks, sizes):
        self.device = f"npu:{device}"
        torch.npu.set_device(device)
        self.streams = [torch.npu.Stream() for _ in range(4)]
        self.handles = [int(s.npu_stream) for s in self.streams]
        if len(set(self.handles)) != 4 or not all(self.handles):
            raise RuntimeError("Expected four distinct NPU streams")
        self.sizes = torch.tensor(sizes, device=self.device, dtype=torch.int32)
        self.count = len(sizes)
        self.blocks = blocks
        print("versions", torch.__version__, torch_npu.__version__, triton.__version__)
        print("device", torch.npu.get_device_name(device), "streams", self.handles)

    def prepare(self, sources, destinations):
        # Called once from native setup. Copy the addresses, never retain a
        # view of the transient C++ vectors. Keep device tables alive to drain.
        try:

            def table(pointers):
                values = pointers[: self.blocks * self.count]
                buf = torch.tensor(values, dtype=torch.int64, device=self.device)
                return buf.view(self.blocks, self.count).unbind()

            self.src = table(sources)
            self.dst = table(destinations)
            self.kernel = scatter_block[(self.count,)]
            torch.npu.synchronize()
            return 0
        except BaseException:
            traceback.print_exc()
            return 1

    def launch(self, block):
        # The C++ driver records 'done' on the same stream immediately after
        # return. Do not enqueue kernel launches on a delayed host task queue.
        try:
            with torch.npu.stream(self.streams[block % 4]):
                self.kernel(self.src[block], self.dst[block], self.sizes, TILE=8192)
            return 0
        except BaseException:
            traceback.print_exc()
            return 1
