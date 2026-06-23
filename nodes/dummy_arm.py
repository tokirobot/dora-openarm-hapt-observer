"""Dummy arm observation node for pipeline testing (no real hardware).

Emits arm_right_observation or arm_left_observation in the same
struct<pose: list<float32>[7], hand: list<float32>[1], wrench: list<float32>[6]>
format as vr_impedance_node, so the hapt-observer node can be tested.

Usage in dataflow yaml:
  path: python
  args: nodes/dummy_arm.py right    # or left
  inputs:
    tick: ...
  outputs:
    - arm_right_observation         # or arm_left_observation
"""

import argparse
import sys
import time

import dora
import numpy as np
import pyarrow as pa


def _make_struct(arm_side: str) -> pa.StructArray:
    """Fixed home pose struct matching vr_impedance_node output format."""
    # xyz + quat xyzw (identity rotation)
    pose = [0.3, -0.1 if arm_side == "right" else 0.1, 0.4,
            0.0, 0.0, 0.0, 1.0]
    hand   = [0.0]
    wrench = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return pa.StructArray.from_arrays(
        [
            pa.array([pose],   type=pa.list_(pa.float32())),
            pa.array([hand],   type=pa.list_(pa.float32())),
            pa.array([wrench], type=pa.list_(pa.float32())),
        ],
        names=["pose", "hand", "wrench"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm_side", choices=["right", "left"])
    args = parser.parse_args()

    obs_id   = f"arm_{args.arm_side}_observation"
    obs_struct = _make_struct(args.arm_side)

    node = dora.Node()
    for event in node:
        if event["type"] != "INPUT" or event["id"] != "tick":
            continue
        node.send_output(obs_id, obs_struct, {"timestamp": time.time_ns()})


if __name__ == "__main__":
    main()
