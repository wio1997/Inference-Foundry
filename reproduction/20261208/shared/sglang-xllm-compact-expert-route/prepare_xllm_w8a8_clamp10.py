"""Apply the 1017 SwiGLU clamp to the isolated xLLM INT8 Decode epilogue."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


REFERENCE = "bace467e6ece34abbbc176c7ec4f554c6d9c1d91a3fc56fd4d9571f8f49e0657"
ORIGINAL = """      // after dequant, the left half does x / (x + exp(-Dequant(x))), the right
      // dose nothing
      if (isLeft) {
        tileOneBlkColumnBroadcastMul(ubTmpMxN, ubTmpMxN, ubTmpMx32B);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubDenominatorMxN, ubTmpMxN, -1.0f, TileShape::COUNT);
"""
GATE_CLAMP = """      // DeepSeek-V4.1-Flash-1017 clamps the dequantized gate above 10.
      // The linear branch uses symmetric bounds before the SwiGLU product.
      if (isLeft) {
        tileOneBlkColumnBroadcastMul(ubTmpMxN, ubTmpMxN, ubTmpMx32B);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(ubTmpMxN, ubTmpMxN, 10.0f, TileShape::COUNT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubDenominatorMxN, ubTmpMxN, -1.0f, TileShape::COUNT);
"""
LINEAR = """        tileOneBlkColumnBroadcastMul(ubD, ubTmpMxN, ubTmpMx32B);
      }
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventUbDVMTE3List[ubListId]);
"""
LINEAR_CLAMP = """        tileOneBlkColumnBroadcastMul(ubD, ubTmpMxN, ubTmpMx32B);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(ubD, ubD, 10.0f, TileShape::COUNT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(ubD, ubD, -10.0f, TileShape::COUNT);
        AscendC::PipeBarrier<PIPE_V>();
      }
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventUbDVMTE3List[ubListId]);
"""


def prepare(raw):
    assert sha256(raw).hexdigest() == REFERENCE
    source = raw.decode()
    assert source.count(ORIGINAL) == source.count(LINEAR) == 1
    assert "std::is_same_v<ElementD, float>" in source
    return source.replace(ORIGINAL, GATE_CLAMP, 1).replace(LINEAR, LINEAR_CLAMP, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    candidate = prepare(args.original.read_bytes())
    args.output.write_text(candidate)
    print(json.dumps({
        "reference_sha256": REFERENCE,
        "candidate_sha256": sha256(candidate.encode()).hexdigest(),
        "scope": "Isolated W8A8 kernel source. Adds elementwise limits after both dequantization scales "
                 "and preserves the vector-to-write dependency. Device build and equivalence unverified.",
    }, indent=2))
