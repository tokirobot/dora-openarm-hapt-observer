# Inference configurations for OpenArm with dora-rs

This repository provides inference configurations for [OpenArm](https://openarm.dev/) with [dora-rs](https://dora-rs.ai/).

---

## Hapt Impedance — Diffusion Policy on real hardware

Uses `vr_impedance_node` (Cartesian impedance, 1200 Hz) and a Diffusion Policy served via Docker.

| File | Purpose |
|---|---|
| `dataflow-hapt-impedance.yaml` | Real robot inference |
| `dataflow-hapt-impedance-check.yaml` | Pipeline check — no robot or cameras needed |

### Pipeline

```
cameras (30 Hz) ──────────────────────────────┐
vr_impedance_node (right/left, inference mode) ┤
                                               ▼
                              dora-openarm-hapt-observer  (10 Hz tick)
                              (position 16D + 3 cameras)
                                               ▼
                         dora-openarm-docker-policy-server
                         (writes obs to /dev/shm, connects via Unix socket)
                                               ▼
                              openarm-diffusion-policy  [Docker, GPU]
                              (loads checkpoint, runs 16-step DDIM inference)
                                               ▼
                         dora-openarm-actions-executor --upsample --cartesian --blend-steps 1
                         (lerp xyz/grip + SLERP quat, 10 Hz → 250 Hz, 1-step blend on chunk switch)
                                               ▼
                              vr_impedance_node ← arm_*_pose_action
                              (absolute Cartesian target, 1200 Hz impedance)
```

**Action format (external):** `xyz(3) + quat_xyzw(4) + gripper_rad(1)` × 2 arms = 16D  
**Policy format (internal):** 16D → 20D (xyz + rot6d + gripper) at inference time  
**Training hz:** 10 Hz, `n_obs_steps=2`, `n_action_steps=8`, `horizon=16`

---

## First-Time Setup

```bash
# 1. Build the C++ impedance node
cd ~/workdir/openarm_fuse_hapt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target vr_impedance_node

# 2. Build the Docker image (~20 GB, takes 10–20 min)
cd ~/workdir/diffusion_policy
docker build -f Dockerfile.inference -t openarm-diffusion-policy:latest .

# 3. Place the checkpoint
mkdir -p /hdd_data/diffusion_ckpt
cp /path/to/latest.ckpt /hdd_data/diffusion_ckpt/latest.ckpt

# 4. Build dora Python nodes
cd ~/workdir.public/dora-openarm-inference
dora build dataflow-hapt-impedance.yaml --uv
```

### Verify with sanity checks

**Step 1 — Model only (no Docker, no Dora)**  
Checks: checkpoint load, rot6d roundtrip, obs buffer shape, policy forward, 16D output.

```bash
cd ~/workdir/diffusion_policy
CKPT_PATH=/hdd_data/diffusion_ckpt/latest.ckpt \
  uv run python check_policy_server.py
# → ✓ All checks passed.
```

Add `DATASET_PATH=/hdd_data/fuse_data_merged` to also run inference on a real dataset sample (step 9, optional).

**Step 2 — Full pipeline (real Docker container, no robot)**  
Checks: Docker startup, Unix socket communication, obs → actions flow end-to-end.  
Uses dummy arm/camera nodes — no real hardware needed.

```bash
cd ~/workdir.public/dora-openarm-inference
dora build dataflow-hapt-impedance-check.yaml --uv
dora run   dataflow-hapt-impedance-check.yaml --uv
# → policy-server: node is ready  (~20 s to load checkpoint)
# → daemon  all nodes are ready, starting dataflow
# Ctrl+C to stop
```

Check GPU is being used while it runs:
```bash
nvidia-smi   # GPU utilization should be nonzero
```

---

## Daily Run

### RT setup (required every boot for 1200 Hz control)

```bash
openarm-can-cli can_configure -d 8000000 --dsp 0.6 --sp 0.75 --rm 10
sudo ~/workdir/openarm_fuse_hapt/setup/setup_realtime.sh
```

### Launch inference

```bash
cd ~/workdir.public/dora-openarm-inference
dora run dataflow-hapt-impedance.yaml --uv
```

The Docker container starts automatically via `dora-openarm-docker-policy-server`.  
Expect ~20–30 s startup time while the 5.6 GB checkpoint loads onto GPU.

**Stop:** `Ctrl+C`


---

## GPU Usage

The Diffusion Policy (370 M parameters, 3 × 600×960 images) runs at 10 Hz observer tick.  
The Docker image uses `NUM_INFERENCE_STEPS=16` (DDIM), which is ~6× faster than the
100-step DDPM used during training. Expect **~30–50 % GPU utilization** on a single GPU.

To change the number of inference steps, edit `ENV NUM_INFERENCE_STEPS=16` in
`~/workdir/diffusion_policy/Dockerfile.inference` and rebuild the image.

---

## Checkpoints

Two trained checkpoints are available under `~/workdir/diffusion_policy/data/outputs/2026.06.21/`:

| Run | Dir | Notes |
|---|---|---|
| base | `22.10.20_train_diffusion_unet_image_openarm_fuse/checkpoints/latest.ckpt` | Standard training |
| resnet+latency | `23.24.47_train_diffusion_unet_image_resnet_pt_rel_w_latancy_openarm_fuse/checkpoints/latest.ckpt` | ResNet pretrained, relative actions, latency compensation |

The check dataflow mounts the **base** run by default. Edit `dataflow-hapt-impedance-check.yaml`
`policy-server.args` to switch checkpoints.

For real-robot inference, mount the chosen checkpoint dir as `/ckpt` in `dataflow-hapt-impedance.yaml`.

---

## TensorRT (Optional)

TensorRT can speed up the ConditionalUnet1D denoiser. It is enabled at runtime via an environment
variable — **no rebuild needed**.

Toggle via the `--env` arg in the dataflow:

```yaml
# in policy-server args:
--env=USE_TENSORRT=0   # default: standard PyTorch
--env=USE_TENSORRT=1   # TensorRT (first inference triggers JIT warmup ~30 s)
```

Or for a one-off manual test:

```bash
docker run --gpus=all --rm \
  --volume=/home/hilab/workdir/diffusion_policy/data/outputs/2026.06.21/22.10.20_train_diffusion_unet_image_openarm_fuse/checkpoints:/ckpt:ro \
  --volume=/home/hilab/workdir/diffusion_policy/policy_server_diffusion.py:/project/policy_server_diffusion.py:ro \
  -e USE_TENSORRT=1 \
  openarm-diffusion-policy:latest /dev/null
```

Note: `torch-tensorrt` is installed into the venv inside the Docker image. If it appears missing,
rebuild the image — the Dockerfile installs `pip` into the venv first (`uv pip install pip`) so that
the subsequent `pip install torch-tensorrt` lands inside the venv rather than the system Python.

---

## Simulation — MuJoCo (LeRobot)

### Local Inference

Set up the local policy server:

```bash
uv venv .venv_server
source .venv_server/bin/activate
uv pip install lerobot==0.3.3 pyarrow
# uv pip install torch torchvision torchaudio --torch-backend=cu128 --upgrade  # for CUDA 12.8
python src/local_policy_server.py /dev/shm/policy-server.socket
```

In another terminal, run the dataflow:

```bash
uv venv .venv -p 3.12
uv pip install dora-rs-cli
source .venv/bin/activate
dora build dataflow-local-inference.yaml --uv
SOCKET=/dev/shm/policy-server.socket dora run dataflow-local-inference.yaml --uv
```

### Docker Inference

Build the Docker image:

```bash
docker build -t openarm-inference-image-lerobot:latest .
```

Run the dataflow:

```bash
dora build dataflow-docker-inference.yaml --uv
dora run dataflow-docker-inference.yaml --uv
```

---

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
