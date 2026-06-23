# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Observer node for hapt (Cartesian impedance) inference.

Mirrors dora-openarm-observer but accepts arm observations as
struct<pose: list<float32>[7], hand: list<float32>[1], wrench: list<float32>[6]>
from vr_impedance_node, instead of flat joint-angle arrays.

Observation format (position field):
  right: xyz(3) + quat_xyzw(4) + gripper_rad(1)  = 8D
  left:  xyz(3) + quat_xyzw(4) + gripper_rad(1)  = 8D
  total: 16D float32

Camera inputs: JPEG-encoded uint8 flat arrays, decoded to RGB.
"""

import argparse
import os
import time

import cv2
import dora
import numpy as np
import pyarrow as pa


def _parse_arm_obs(event_value) -> np.ndarray:
    """struct<pose[7], hand[1], ...> → float32[8]: xyz + qxyzw + gripper_rad."""
    pose = np.array(event_value.field("pose")[0].as_py(), dtype=np.float32)  # [7]
    hand = np.array(event_value.field("hand")[0].as_py(), dtype=np.float32)  # [1]
    return np.concatenate([pose, hand])  # [8]


def _add_camera_observation(observation, name, arrays, names, metadata):
    camera = observation[name]
    image = cv2.imdecode(camera["value"].to_numpy(), cv2.IMREAD_UNCHANGED)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    metadata[f"{name}.encoding"] = "rgb8"
    metadata[f"{name}.height"] = image.shape[0]
    metadata[f"{name}.width"] = image.shape[1]
    arrays.append(pa.array([image.ravel()], type=pa.list_(pa.uint8())))
    names.append(name)


def _build_output(observation, metadata):
    """Convert buffered observation to StructArray matching docker_policy_server format.

    Fields:
      position            – float32[16]: right(8) + left(8)
      camera_wrist_right  – uint8 flat RGB
      camera_wrist_left   – uint8 flat RGB
      camera_head         – uint8 flat RGB
    """
    arrays = []
    names = []

    # position: right arm then left arm
    pos_parts = []
    if "arm_right" in observation and observation["arm_right"] is not None:
        pos_parts.append(_parse_arm_obs(observation["arm_right"]["value"]))
    if "arm_left" in observation and observation["arm_left"] is not None:
        pos_parts.append(_parse_arm_obs(observation["arm_left"]["value"]))

    position = np.concatenate(pos_parts).astype(np.float32)  # [16]
    arrays.append(pa.array([position], type=pa.list_(pa.float32())))
    names.append("position")

    for cam_key in ("camera_wrist_right", "camera_wrist_left", "camera_head"):
        if cam_key in observation and observation[cam_key] is not None:
            _add_camera_observation(observation, cam_key, arrays, names, metadata)

    return pa.StructArray.from_arrays(arrays, names)


def main():
    """Collect the last hapt observation and forward to policy server."""
    parser = argparse.ArgumentParser(description="Collect hapt arm+camera observation")
    parser.add_argument(
        "--arms",
        default=os.getenv("ARMS", "right,left"),
        help="Arms to include: 'right,left' (default), 'right', or 'left'",
    )
    args = parser.parse_args()
    arms = args.arms.split(",")

    node = dora.Node()

    observation = {}
    if "right" in arms:
        observation["arm_right"] = None
        observation["camera_wrist_right"] = None
    if "left" in arms:
        observation["arm_left"] = None
        observation["camera_wrist_left"] = None
    observation["camera_head"] = None

    for event in node:
        if event["type"] != "INPUT":
            continue

        event_id = event["id"]

        if event_id == "tick":
            if any(v is None for v in observation.values()):
                continue
            metadata = {"timestamp": time.time_ns()}
            arrow_obs = _build_output(observation, metadata)
            node.send_output("observation", arrow_obs, metadata)

        else:
            observation[event_id] = event


if __name__ == "__main__":
    main()
