# task-autoresearch — nanoGPT `val_bpb` Optimization

Bundled wrapper around [karpathy/autoresearch](https://github.com/karpathy/autoresearch) for the AutoScientists multi-agent loop. The upstream repo is cloned on demand into `repo/` (kept out of this repo's git history via `.gitignore`); the wrapper itself just provides the `LAUNCH.md` profile and the `TASK.md` spec.

## Setup (one-time)

```bash
bash task-autoresearch/download_repo.sh
```

This clones `karpathy/autoresearch` into `task-autoresearch/repo/`. Follow any additional data-prep steps in `repo/README.md` (e.g. dataset downloads) before launching.

## Run

From the repository root:

```bash
claude -p "Read runbook.md and execute. Task: task-autoresearch. Run name: ar_baseline."
```

The orchestrator copies `task-autoresearch/` (including the cloned `repo/`) into the new run directory's `task/`, and GPU agents evolve `task/repo/train.py` over many cycles.

## Stop condition

Stagnation: 0 KEEPs in the last 10 experiments. See `LAUNCH.md` → `## Hook: stagnation_response`.

## Hardware

Hardware-adaptive — `launch.py` auto-detects the local GPUs (`HARDWARE.json` in the run dir) and sizes the agent pool to match. At most one training runs per physical GPU at a time.

- **2× NVIDIA H100 (80 GB)** — the reference rig; two agents train concurrently on `CUDA_VISIBLE_DEVICES=0`/`=1`.
- **Single consumer GPU (e.g. RTX 2060 Super, 8 GB)** — one training at a time on device 0; agents keep nanoGPT configs small (reduced batch/sequence length, gradient accumulation, bf16/fp16) and fall back to CPU on OOM. Cycles take longer, which is expected.
- **CPU-only** — set `AUTOSCI_FORCE_CPU=1` (or run on a box with no GPU). Slow but functional.

See `system/reference/HARDWARE.md` for detection details and the `AUTOSCI_*` overrides.
