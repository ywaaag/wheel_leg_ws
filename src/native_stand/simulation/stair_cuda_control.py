"""Torch device buffers for the pinned Stair C controller ABI."""

import ctypes as C

import torch

from native_stand.artifacts.io import file_sha256
from native_stand.simulation.stair_firmware import Feedback, Input, Readback

RESET, PD, OBSERVE, PUBLISH = range(4)


class StructBatch:
    """Map C words to strided tensor fields without moving a batch to the CPU."""

    def __init__(self, structure, count, device):
        if C.sizeof(structure) % 4:
            raise ValueError("Stair device ABI needs whole words")
        self.words = torch.zeros(
            (count, C.sizeof(structure) // 4), dtype=torch.int32, device=device
        )
        self.fields = {}
        for name, kind in structure._fields_:
            offset = getattr(structure, name).offset
            size = C.sizeof(kind)
            if size % 4 or offset % 4:
                raise ValueError("Stair device ABI field is not word-aligned")
            scalar = kind if not issubclass(kind, C.Array) else kind._type_
            dtype = {C.c_float: torch.float32, C.c_uint32: torch.int32}[scalar]
            data = self.words[:, offset // 4 : (offset + size) // 4].view(dtype)
            self.fields[name] = data if issubclass(kind, C.Array) else data[:, 0]

    def __getitem__(self, name):
        return self.fields[name]


class StairCudaControl:
    def __init__(self, library, sha256, count, device):
        if not 0 < count <= 4096 or file_sha256(library) != sha256:
            raise ValueError("Stair CUDA library identity or environment count differs")
        self.device = torch.device(device)
        if self.device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
            raise ValueError("Stair device firmware is currently compiled for sm89")
        self.count = count
        self.lib = lib = C.CDLL(str(library))
        lib.stair_device_size.argtypes, lib.stair_device_size.restype = [C.c_uint32], C.c_size_t
        lib.stair_device_launch.argtypes = [
            C.c_uint32,
            *([C.c_void_p] * 6),
            C.c_uint32,
            C.c_uint32,
            C.c_void_p,
        ]
        lib.stair_device_launch.restype = C.c_int
        abi = tuple(lib.stair_device_size(i) for i in range(4))
        if (
            abi[1:] != tuple(C.sizeof(t) for t in (Feedback, Input, Readback))
            or abi[0] % 4
            or not abi[0]
        ):
            raise ValueError("Stair device firmware ABI differs")
        self.state = torch.zeros((count, abi[0] // 4), device=device, dtype=torch.int32)
        self.feedback = StructBatch(Feedback, count, device)
        self.frame = StructBatch(Readback, count, device)
        self.input = StructBatch(Input, count, device)
        self.status = self.state.new_zeros(count)
        self.packet = torch.zeros((count, 12), device=device)
        self.reset_args = torch.zeros((count, 7), device=device)

    def _launch(self, op, *, a=None, b=None, out=None, enabled=None, count=None, tick=0):
        operands = (self.state, a, b, out, enabled, self.status)
        with torch.cuda.device(self.device):
            code = self.lib.stair_device_launch(
                op,
                *(v.data_ptr() if v is not None else None for v in operands),
                self.count if count is None else count,
                tick & 0xFFFFFFFF,
                torch.cuda.current_stream(self.device).cuda_stream,
            )
        if code:
            raise RuntimeError(f"Stair firmware kernel launch failed: {code}")

    def reset(self, ids, *, tick, height, adopted):
        rows = ids.to(dtype=torch.int32).contiguous()
        args = self.reset_args[: len(rows)]
        args[:, 0].copy_(torch.as_tensor(height, device=self.device))
        args[:, 1:].copy_(adopted)
        self._launch(RESET, a=rows, b=args, count=len(rows), tick=tick)
        # Output snapshots cannot survive reset, even if a row remains inactive.
        for batch in (self.feedback, self.frame, self.input):
            batch.words[ids] = 0
        self.status[ids] = 0

    def pd(self, enabled):
        self._launch(PD, a=self.feedback.words, out=self.frame.words, enabled=enabled)
        return self.frame

    def observe(self, enabled, *, aged=None):
        self._launch(
            OBSERVE, a=None if aged is None else aged.words, out=self.input.words, enabled=enabled
        )
        return self.input

    def publish(self, enabled, *, tick, mean, stair_physical):
        self.packet[:, :6].copy_(mean)
        self.packet[:, 6:].copy_(stair_physical)
        self._launch(PUBLISH, a=self.input.words, b=self.packet, enabled=enabled, tick=tick)
