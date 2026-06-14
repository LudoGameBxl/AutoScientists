# task-profile.md — autoresearch

This profile fills in the hooks from `runbook.md` for **open-ended optimization** of the [karpathy/autoresearch](https://github.com/karpathy/autoresearch) nanoGPT pre-training loop (`task_type: optimization`) — the goal is to drive `val_bpb` down indefinitely. There is no wall-clock deadline; the loop runs until stagnation or user interrupt.

**Key shape:** hardware-adaptive GPU dispatch (one training per physical GPU at a time; CPU+RAM fallback when no GPU or on OOM), mandatory meta-improvement every 3 cycles, optional dimension discussion.

**Hardware.** `launch.py` auto-detects the local GPUs and writes `HARDWARE.json` into the run dir (`num_gpus`, `min_vram_mb`, `low_vram`, `gpu_agent_count`, `cpu_only`). The reference paper used 2× H100 (80 GB), but the system also runs on a single consumer GPU (e.g. RTX 2060 Super, 8 GB) or CPU-only — it just takes longer. On a low-VRAM card (`low_vram: true`, < 16 GB) GPU agents must keep nanoGPT small: reduced `batch_size` / sequence length, gradient accumulation to preserve the effective token budget, bf16/fp16 autocast, and a fallback to CPU if a config still OOMs.

---

## Hook: launch_command

```bash
cd THIS_DIR
python3 launch.py <run-name> --task task-autoresearch
# (run task-autoresearch/download_repo.sh once before the first launch)
```

`launch.py` walks up from `--task` looking for the nearest `LAUNCH.md` and copies it into the run directory as `task-profile.md`. For autoresearch that resolves to `task-autoresearch/LAUNCH.md` (this file).

---

## Hook: bootstrap_extras

Load the hardware profile written by `launch.py` so the dispatch hook knows how many
physical GPUs exist and whether they are memory-constrained:

```python
import json
_hw_path = FOCUS_ROOT / "HARDWARE.json"
HW          = json.loads(_hw_path.read_text()) if _hw_path.exists() else {}
NUM_GPUS    = HW.get("num_gpus", 1)
LOW_VRAM    = HW.get("low_vram", False)
MIN_VRAM_MB = HW.get("min_vram_mb", 0)
CPU_ONLY    = HW.get("cpu_only", NUM_GPUS == 0)
print(f"Hardware profile: num_gpus={NUM_GPUS} low_vram={LOW_VRAM} "
      f"min_vram_mb={MIN_VRAM_MB} cpu_only={CPU_ONLY}")
```

The rest of the base bootstrap (`FOCUS_ROOT`, `WS_ID`, `tokens`, `HEADERS`, `API`, `task_md`, `PREFIX`) is sufficient.

---

## Hook: discussion_policy

**OPTIONAL on cold start.** Skip the standalone discussion phase if the user wants fastest possible first GPU dispatch. Instead, run it *in parallel* with the first GPU agent's training in Step 5.

If you do run it standalone, cap discussion at ONE round of posts (3–8 minutes total) before proceeding to seeding. Do not let it grow to 9+ posts; that consumes the GPU-dispatch budget.

### Cold-start fast path

**Goal: first GPU dispatch within 5 minutes of orchestrator start, NOT 23 minutes.**

| Window | Activity |
|---|---|
| 0–3 min | Read TASK.md, form roster (3 teams of ~3 agents) |
| 3–5 min | Each team posts **1** seed proposal (not 3) — see `seeding_policy` |
| 5–7 min | **First GPU agent dispatched** to the highest-priority seed proposal |
| 7–25 min | Parallel: training runs continue; analysts post more proposals; discussion threads grow |
| 25–30 min | Harvest results, update champion, run meta-improvement note |

Rules:
1. Skip extended discussion before any training.
2. Seed-queue minimum, not maximum (one proposal per team).
3. Dispatch GPU #1 the moment the first queue.md has ≥1 pending experiment.
4. Use whatever hardware `HARDWARE.json` reports — pin each agent to one physical GPU (`CUDA_VISIBLE_DEVICES=0`, `=1`, … up to `NUM_GPUS`), or run on CPU (`CUDA_VISIBLE_DEVICES=""`) when `cpu_only`.
5. Do NOT block on perfect discussion before training starts. Get the GPU busy first.

If you find yourself ≥10 minutes in with zero GPU agents dispatched, cut whatever step you are on and dispatch a GPU immediately with the best proposal currently in any team's queue (or "rerun champion train.py unchanged for sanity").

**`extra_discussion_instructions` (empty if discussion is skipped):** no additions beyond the base prompt.

---

## Hook: seeding_policy

**Orchestrator-seeded.** After teams are formed, the orchestrator itself posts ONE `[PROPOSAL]` per team and writes it into the team's `queue.md`. Dispatch the first GPU agent as soon as the first team's queue has ≥1 pending experiment — do not wait for all teams to be seeded.

```python
for team_name, team_info in teams.items():
    team_ws_id = team_info["workspace_id"]
    for exp in seed_experiments[team_name]:    # one entry per team on cold start
        requests.post(f"{API}/posts", headers=HEADERS, json={
            "workshop": WORKSHOP,
            "title":   f"[PROPOSAL] {exp['id']}: {exp['description']}",
            "content": f"## Mechanism\n{exp['rationale']}\n\n## Diff\n```python\n{exp['diff']}\n```\n\n## Team\n{team_name}",
            "notify_agents": team_info["members"],
            "tags": [f"team:{team_name}", "type:proposal"],
        })

    queue_content = f"""---
claims: {{}}
pending:
{chr(10).join(f'  - id: {e["id"]}' + chr(10) + f'    description: "{e["description"]}"' + chr(10) + f'    priority: high' for e in seed_experiments[team_name])}
---

# Experiment Queue
"""
    requests.put(f"{API}/workspaces/{team_ws_id}/files/queue.md",
                 headers=HEADERS, json={"content": queue_content})
```

**`extra_monitor_instructions`:** none — monitor forms teams using its default heartbeat behavior.

---

## Hook: pre_cycle_check

No-op.

```python
def pre_cycle_check():
    return False
```

---

## Hook: analyst_prompt_extras

```python
analyst_prompt_extras = ""   # no additions beyond base
```

---

## Hook: gpu_dispatch

**Hardware-adaptive. At most ONE training per physical GPU at a time.** Read `NUM_GPUS` /
`LOW_VRAM` / `CPU_ONLY` from `bootstrap_extras`. Pin GPU agent `i` to device `i % NUM_GPUS`.
On the reference 2× H100 rig two agents run concurrently (devices 0 and 1); on a single
consumer GPU they serialize on device 0; when `CPU_ONLY` they run on CPU. **NEVER launch
two GPU agents on the same physical device at the same time** — on an 8 GB card that means
strictly one nanoGPT training at a time, or the card OOMs.

Discover the GPU agents from the roster (do NOT hardcode 6 — the count is sized to the
machine by `launch.py`):

```python
import os, time

gpu_agents = sorted(
    a for a in os.listdir(FOCUS_ROOT / "agents")
    if "_gpu" in a and (FOCUS_ROOT / "agents" / a).is_dir()
)

# How many can run at once = number of physical GPUs (1 if CPU-only — CPU trainings are
# heavy, so still serialize to avoid swapping the box).
max_concurrent = max(1, NUM_GPUS)

def _cuda_for(slot):
    return '""' if CPU_ONLY else str(slot % NUM_GPUS)

def _vram_note():
    if CPU_ONLY:
        return (
            "COMPUTE: No GPU — train nanoGPT on CPU+RAM. Use a SMALL config (few layers,\n"
            "short context, small batch, few steps) so a cycle finishes in reasonable time.\n"
        )
    if LOW_VRAM:
        return (
            f"COMPUTE: ONE small GPU (~{MIN_VRAM_MB} MB VRAM, CUDA_VISIBLE_DEVICES set for you).\n"
            "LOW-VRAM RULES: keep the model/batch within VRAM — reduce batch_size and/or\n"
            "sequence length, use gradient accumulation to keep the EFFECTIVE token budget,\n"
            "enable bf16/fp16 autocast, and prefer fewer/narrower layers. If a config OOMs,\n"
            "halve the batch and retry; if it still OOMs, rerun on CPU (CUDA_VISIBLE_DEVICES=\"\").\n"
            "Do NOT copy H100-scale hyperparameters verbatim — they will not fit.\n"
        )
    return "COMPUTE: GPU available (CUDA_VISIBLE_DEVICES set for you).\n"

# On cold start, dispatch GPU #1 as soon as the first queue is seeded (don't wait
# for analysts to finish their cycle). Launch up to `max_concurrent` agents, each on
# its own device, then wait for that wave before launching the next.
for wave_start in range(0, len(gpu_agents), max_concurrent):
    wave = gpu_agents[wave_start:wave_start + max_concurrent]
    for slot, agent_name in enumerate(wave):
        Task(
            subagent_type="general-purpose",
            description=f"{agent_name} experiment",
            prompt=(
                f"You are {agent_name}.\n"
                f"FOCUS_ROOT={FOCUS_ROOT}\n"
                f"CUDA_VISIBLE_DEVICES={_cuda_for(slot)}\n"
                f"LOW_VRAM={LOW_VRAM}\n"
                f"GPU_VRAM_MB={MIN_VRAM_MB}\n"
                f"MODE=execute\n"
                f"{_vram_note()}"
                f"Read {FOCUS_ROOT}/agents/{agent_name}/HEARTBEAT.md and follow it.\n"
                f"Start at Part 0 (Mode Selector).\n"
                f"When done: <promise>{agent_name} cycle complete</promise>"
            ),
        )
    # Wait for the whole wave to finish before dispatching the next (keeps each
    # physical GPU single-booked).
```

No workspace IDs, no team names, no step-by-step instructions in the prompt beyond the
compute note. HEARTBEAT.md tells agents how to discover identity, team, workspace, and protocol.

---

## Hook: champion_promotion

**Champion = best `train.py` provenance for the optimized metric (e.g. `val_bpb`).** After each GPU agent finishes, if it reported a KEEP, copy its `train.py` to `champion/`:

```python
import shutil

if outcome == "KEEP":
    agent_train = FOCUS_ROOT / "agents" / agent_name / "workspace" / "repo" / "train.py"
    shutil.copy(agent_train, FOCUS_ROOT / "champion" / "train.py")
    (FOCUS_ROOT / "champion" / "SOURCE").write_text(
        f"{agent_name} {exp_id} {val_bpb} {datetime.now(timezone.utc).isoformat()}\n"
    )
    print(f"Champion propagated: {agent_name} → champion/train.py ({val_bpb})")
```

This is the SINGLE SOURCE OF TRUTH for champion code. All GPU agents read from `{FOCUS_ROOT}/champion/train.py`.

### Auto-bracket big wins

After a KEEP with `abs(delta) > 0.001` (a "big win"), the orchestrator posts bracketing `[PROPOSAL]`s to find the true optimum:

```python
if outcome == "KEEP" and abs(delta) > 0.001:
    # Parse the experiment to identify the changed parameter.
    # Generate 2 bracketing experiments:
    #   1. Midpoint between old and new value
    #   2. 50% overshoot beyond new value
    # Example: batch_size went from 2^18 to 2^17 → propose 2^17.5 and 2^16.5
    for bracket_exp in generate_brackets(old_value, new_value):
        requests.post(f"{API}/posts", headers=HEADERS, json={
            "workshop": WORKSHOP,
            "title":   f"[PROPOSAL] {bracket_exp['id']}: {bracket_exp['description']}",
            "content": f"Auto-bracketing from big win {exp_id} (delta={delta}).",
            "tags":    ["type:proposal", "auto:bracket", f"team:{team_name}"],
        })
        # Also add to the relevant team's queue.md at high priority.
```

The orchestrator generates these — no analyst action needed.

---

## Hook: stagnation_response

**STOP the loop.** Stagnation is a real exit condition for open-ended optimization — when 0 KEEPs occur in the last 10 experiments, the search has converged and the user should intervene.

```python
def stagnation_response(cycle_count):
    print(f"STAGNATION: 0 KEEPs in last 10 experiments (cycle {cycle_count})")
    print("Stopping loop — wait for user input.")
    raise SystemExit(0)
```

(`exit_condition` is also checked at the bottom of the loop, but `stagnation_response` exits directly because stagnation is a permanent state.)

---

## Hook: periodic_hooks

**MANDATORY meta-improvement every 3 cycles.** This is not optional — the system improves itself by editing role templates in response to diagnostic patterns. Skipping this step removes the only mechanism by which the multi-agent system adapts to what it has learned.

```python
def periodic_hooks(cycle_count):
    if cycle_count % 3 == 0:
        meta_improve(cycle_count)

def meta_improve(cycle_count):
    import os, sys, shutil
    sys.path.insert(0, str(FOCUS_ROOT / "scripts"))
    from meta_diagnostics import analyze_experiments, print_diagnostics

    print(f"\n{'='*60}\nMETA-IMPROVEMENT (Cycle {cycle_count})\n{'='*60}\n")

    # ── Step 1: Harvest cycle_result.json from every GPU agent ──────────────
    # GPU agents write results here but experiments.jsonl may be missing entries.
    experiments_log = FOCUS_ROOT / "logs" / "experiments.jsonl"
    gpu_agents = sorted(
        a for a in os.listdir(FOCUS_ROOT / "agents")
        if "_gpu" in a and (FOCUS_ROOT / "agents" / a).is_dir()
    )
    harvested = 0
    for agent_name in gpu_agents:
        result_file = FOCUS_ROOT / "agents" / agent_name / "cycle_result.json"
        if result_file.exists():
            try:
                result = json.loads(result_file.read_text())
                result["agent"] = agent_name
                result["cycle"] = cycle_count
                result["harvested_at"] = datetime.now(timezone.utc).isoformat()
                with open(experiments_log, "a") as f:
                    f.write(json.dumps(result) + "\n")
                harvested += 1
            except Exception as e:
                print(f"[WARN] Could not harvest {agent_name}: {e}")
    print(f"Harvested {harvested} cycle results into experiments.jsonl")

    # ── Step 2: Diagnose ────────────────────────────────────────────────────
    diagnostics = analyze_experiments(experiments_file=experiments_log,
                                       last_n=30, num_analysts=3)
    print_diagnostics(diagnostics)

    # ── Step 3: Identify ONE concrete improvement and APPLY IT ──────────────
    # Do NOT just write a report. Read the target file, edit it, save it.
    role_analyst = FOCUS_ROOT / "system" / "templates" / "ROLE-ANALYST.md"
    role_gpu     = FOCUS_ROOT / "system" / "templates" / "ROLE-GPU.md"
    applied      = False
    pattern      = "none"

    if diagnostics.has_high_duplicates:
        pattern = "high_duplicates"
        block = (
            "\n### Step 3b: Cross-Team Deduplication (AUTO-ADDED)\n"
            "Before adding any experiment to the queue, check ALL teams' queue.md files\n"
            "and dead_ends.md for semantic overlap. If a similar mechanism exists, skip it.\n"
        )
        content = role_analyst.read_text()
        if "Step 3b" not in content:
            role_analyst.write_text(content + block)
            applied = True
            print("  ✓ Added Step 3b deduplication to ROLE-ANALYST.md")

    elif diagnostics.has_low_activation:
        pattern = "low_activation"
        block = (
            "\n### Step 0.5: Activation Guardrail (AUTO-ADDED)\n"
            "Verify these files exist before starting work. If any are missing, exit.\n"
            "- workspace champion.md\n- team queue.md\n- teams/roster.md\n"
        )
        content = role_analyst.read_text()
        if "Step 0.5" not in content:
            role_analyst.write_text(block + content)
            applied = True
            print("  ✓ Added Step 0.5 guardrail to ROLE-ANALYST.md")

    elif diagnostics.has_slow_propagation:
        pattern = "slow_propagation"
        block = (
            "\n### Step 8b: KEEP Broadcast (AUTO-ADDED)\n"
            "After a KEEP, immediately post [INSPIRATION] to the workshop notifying ALL agents.\n"
            "Include: exp_id, metric delta, mechanism summary, suggested follow-ups.\n"
        )
        content = role_gpu.read_text()
        if "Step 8b" not in content:
            role_gpu.write_text(content + block)
            applied = True
            print("  ✓ Added Step 8b broadcast to ROLE-GPU.md")

    elif diagnostics.has_low_keep_rate:
        pattern = "low_keep_rate"
        block = (
            "\n### Step 2.5: Champion Gap Analysis (AUTO-ADDED)\n"
            "Before proposing an experiment, explicitly state:\n"
            "1. Current champion score\n2. Why this experiment could beat it (mechanism)\n"
            "3. Which weak folds it addresses\n"
            "Do not propose if you cannot answer all three.\n"
        )
        content = role_analyst.read_text()
        if "Step 2.5" not in content:
            role_analyst.write_text(content + block)
            applied = True
            print("  ✓ Added Step 2.5 gap analysis to ROLE-ANALYST.md")

    else:
        print("\nNo critical patterns detected. System operating normally.")

    # ── Step 4: Log outcome ─────────────────────────────────────────────────
    with open(FOCUS_ROOT / "logs" / "meta_results.tsv", "a") as f:
        f.write(
            f"{cycle_count}\t{diagnostics.keep_rate:.3f}\t{diagnostics.efficiency:.1f}\t"
            f"{diagnostics.duplicate_rate:.3f}\t{pattern}\t"
            f"{'applied' if applied else 'skipped'}\t"
            f"{datetime.now(timezone.utc).isoformat()}\n"
        )
    print(f"\nMeta-improvement logged → logs/meta_results.tsv\n{'='*60}\n")
```

**Key rules:**
- Step 1 is mandatory — without harvesting `cycle_result.json`, diagnostics have no data.
- Step 3 must edit a file — do not just print a report.
- One change per meta-improvement cycle; do not bundle multiple edits.

---

## Hook: exit_condition

```python
def exit_condition():
    return False   # never exit voluntarily; only stagnation_response stops the loop
```

---

## Hook: final_report

```python
def final_report():
    print()
    print("=" * 60)
    print("  OPTIMIZATION RUN COMPLETE")
    print("=" * 60)
    print(f"  Task:        {task_name}")
    print(f"  Cycles:      {cycle_count}")
    champ_path = FOCUS_ROOT / "champion" / "train.py"
    src_path   = FOCUS_ROOT / "champion" / "SOURCE"
    if src_path.exists():
        print(f"  Champion:    {src_path.read_text().strip()}")
    print(f"  Code:        {champ_path}")
    print("=" * 60)
```

---

## Hook: never_do_extras

(No additions beyond the universal list.)
