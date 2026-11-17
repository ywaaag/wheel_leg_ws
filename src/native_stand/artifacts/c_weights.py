"""FP32 affine-layer serialization into a read-only X-CUBE-AI C template copy."""

import re
from pathlib import Path


def weight_blob(actor, dimensions):
    import numpy as np
    import torch

    layers = [m for m in actor.modules() if isinstance(m, torch.nn.Linear)]
    expected = list(zip(dimensions[:-1], dimensions[1:], strict=True))
    if [(m.in_features, m.out_features) for m in layers] != expected:
        raise ValueError("C weight affine dimensions differ")
    arrays = [p.detach().cpu().numpy().astype("<f4") for m in layers for p in (m.weight, m.bias)]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Non-finite C weights")
    return b"".join(a.tobytes() for a in arrays)


def write_template(template, output, blob):
    """Preserve all template text except the existing 256-network weight array."""
    if len(blob) != 198936:
        raise ValueError("Expected 49734 FP32 parameters for Motion256")
    original = Path(template).read_bytes()
    text = original.decode().replace("\r\n", "\n")
    pattern = re.compile(
        r"(const\s+ai_u64\s+s_tjb_network_weights_array_u64\[(\d+)\]\s*=\s*\{)(.*?)(\n\};)", re.S
    )
    match = pattern.search(text)
    if not match or int(match[2]) * 8 != len(blob):
        raise ValueError("C template weight layout differs")
    words = [f"0x{int.from_bytes(blob[i:i+8], 'little'):016x}U" for i in range(0, len(blob), 8)]
    body = "\n" + "\n".join(
        "  " + ", ".join(words[i : i + 8]) + "," for i in range(0, len(words), 8)
    )
    newline = "\r\n" if b"\r\n" in original else "\n"
    Path(output).write_bytes(
        (text[: match.start(3)] + body + text[match.end(3) :]).replace("\n", newline).encode()
    )
    parsed = b"".join(
        int(v, 16).to_bytes(8, "little")
        for v in re.findall(r"0x([0-9a-fA-F]{16})U", pattern.search(Path(output).read_text())[3])
    )
    if parsed != blob:
        raise ValueError("C weight roundtrip differs")
