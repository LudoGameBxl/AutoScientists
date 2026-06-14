# HARDWARE.md — Hardware profile & low-VRAM / CPU fallback

The reference paper ran AutoScientists on a large rig (2× H100, 80 GB each — 160 GB total).
The system also runs on a **single consumer GPU** (e.g. RTX 2060 Super, 8 GB) or **CPU-only**.
It just takes longer. This file documents how the system adapts to the local machine.

## How it works

`launch.py` detects the GPUs once at launch (via `nvidia-smi`) and writes a
`HARDWARE.json` into the run directory:

```json
{
  "num_gpus": 1,
  "min_vram_mb": 8192,
  "low_vram": true,
  "gpu_agent_count": 2,
  "analyst_count": 3,
  "gpu_names": ["NVIDIA GeForce RTX 2060 SUPER"],
  "cpu_only": false
}
```

From this it sizes the **agent roster**:

- **GPU-agent identities** = `gpu_agent_count`. These always **serialize per physical GPU**
  at dispatch time (each task profile's `gpu_dispatch` hook enforces this), so the count is
  only how many rotation slots exist — never how many trainings run at once. On a single
  card the GPU is never double-booked, so it is never overloaded.
  - single GPU → **2** rotation slots (was 6 on the 3×2-H100 rig)
  - CPU-only → **2** parallel CPU workers
  - multi-GPU → `2 × num_gpus`
- **`low_vram`** is set when the smallest card has **< 16 GB**. The task profiles pass
  `LOW_VRAM` / `GPU_VRAM_MB` into each GPU agent's prompt, and `ROLE-GPU.md` tells agents to
  keep configs inside VRAM (small batch + gradient accumulation, bf16/fp16 autocast, compact
  / frozen-pretrained models) and to fall back to CPU on CUDA OOM rather than failing.

The task profiles read `HARDWARE.json` in their `bootstrap_extras` hook; the biomlbench
profile also falls back to a live `nvidia-smi` probe if the file is missing (older run dirs).

## Overrides (environment variables)

Set these before running `launch.py` to override auto-detection:

| Variable | Effect |
|---|---|
| `AUTOSCI_FORCE_CPU=1` | Ignore all GPUs; run everything on CPU+RAM. |
| `AUTOSCI_NUM_GPUS=N` | Override the detected physical GPU count. |
| `AUTOSCI_GPU_VRAM_MB=N` | Override detected per-GPU VRAM (smallest card); drives the `low_vram` flag. |
| `AUTOSCI_GPU_AGENTS=N` | Override the number of GPU-agent identities (rotation slots). |
| `AUTOSCI_ANALYSTS=N` | Override the number of analyst agents (default 3). |

## Recommended starting points

- **RTX 2060 Super (8 GB) — the target config.** Defaults are already tuned: 1 GPU, 2 GPU
  agents (serialized), `low_vram=true`. To go even gentler on the machine:
  `AUTOSCI_GPU_AGENTS=1`. Expect cycles to take noticeably longer than on an H100; that is
  expected and fine.
- **No GPU.** Either run on a box without a GPU or set `AUTOSCI_FORCE_CPU=1`. ProteinGym
  works well here (the GP uses precomputed embeddings); biomlbench falls back to classical
  ML; autoresearch nanoGPT runs but is slow — keep configs small.

## What does NOT change

The coordination protocol, message board, team formation, champion promotion, and
meta-improvement loop are all hardware-independent. Only the *number* of GPU agents and the
*size* of the experiments each one runs adapt to the machine.
