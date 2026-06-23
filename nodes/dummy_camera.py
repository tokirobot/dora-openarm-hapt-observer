"""Dummy camera node for pipeline testing (no real hardware).

Outputs a black 600×960 JPEG image as flat uint8 array, matching
the format of opencv-video-capture with ENCODING=jpeg.

Usage in dataflow yaml:
  path: python
  args: nodes/dummy_camera.py
  inputs:
    tick: ...
  outputs:
    - image
"""

import time

import cv2
import dora
import numpy as np
import pyarrow as pa

_HEIGHT = 600
_WIDTH  = 960

# Pre-encode once: 600×960 black JPEG
_BLACK = np.zeros((_HEIGHT, _WIDTH, 3), dtype=np.uint8)
_, _BUF = cv2.imencode(".jpg", _BLACK, [cv2.IMWRITE_JPEG_QUALITY, 90])
_JPEG_ARRAY = pa.array(_BUF.flatten(), type=pa.uint8())


def main():
    node = dora.Node()
    for event in node:
        if event["type"] != "INPUT" or event["id"] != "tick":
            continue
        node.send_output("image", _JPEG_ARRAY, {"timestamp": time.time_ns()})


if __name__ == "__main__":
    main()
