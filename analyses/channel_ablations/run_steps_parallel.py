#!/usr/bin/env python3
"""Run the launcher's planned steps with bounded parallelism (issue #4, plan 6b).

The steps are exactly those of ``scripts/23_run_analysis.py`` (``reproduce.plan_steps``)
for the given manifest/settings, executed through the same executor prefixes.
Differences from the serial launcher, scheduling only:

* scoring steps (XGB/PA) run concurrently in ``--cpu-slots`` CPU slots and one
  slot per listed GPU UUID; each slot passes its own private lock directory to
  the supervisor through ``PLAN6B_LOCK_DIR``;
* ``--skip-prefix`` drops planned steps by name prefix (plan 6b drops the HPA
  pool/evaluation/plot steps: HPA is disease_wt-only and not affected by
  reference/variant intensity matching);
* report/table/plot steps run serially after every scoring step succeeded.

Each step's log, ``steps.jsonl`` record and ``completion.json`` follow the
serial launcher's conventions. Completed steps (exit 0 in ``steps.jsonl`` and an
existing output) are skipped on rerun so an interrupted run can be continued.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from prot_loc_benchmark.workflows.reproduce import plan_steps  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--settings", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--executor-config", type=Path, required=True)
    ap.add_argument("--gpu-uuids", nargs="+", required=True, help="'none' runs only the CPU steps (resume later with a GPU)")
    ap.add_argument("--cpu-slots", type=int, default=4)
    ap.add_argument("--gpu-slots-per-device", type=int, default=1,
                    help="concurrent GPU jobs per listed UUID (needs a co-tenant-aware GPU supervisor)")
    ap.add_argument("--lock-root", type=Path, required=True)
    ap.add_argument("--cpu-base", type=int, default=0,
                    help="first CPU index (in the allowed set) for slot 0; slot k gets [base + k*cpus, base + (k+1)*cpus)")
    ap.add_argument("--skip-prefix", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--memory-gib", type=int, default=64)
    ap.add_argument("--seconds", type=int, default=1800)
    a = ap.parse_args()
    data_root, output = a.data_root.resolve(), a.output.resolve()
    steps = plan_steps(a.manifest, a.settings, data_root, output, backend="gpu", gpu_uuid=a.gpu_uuids[0], workers=a.workers)
    steps = [s for s in steps if not any(s["name"].startswith(p) for p in a.skip_prefix)]
    executors = json.loads(a.executor_config.read_text())
    output.mkdir(parents=True, exist_ok=True)
    metadata = [a.manifest, a.settings, a.executor_config, Path(__file__)]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in metadata}
    run_id = uuid.uuid4().hex[:12]
    (output / f"configuration-{run_id}.json").write_text(json.dumps(dict(
        inputs_sha256=hashes, backend="gpu", gpu_uuids=a.gpu_uuids, cpu_slots=a.cpu_slots, workers=a.workers,
        skipped_prefixes=a.skip_prefix, allocation=dict(cpus=a.cpus, memory_gib=a.memory_gib, seconds=a.seconds)), indent=2) + "\n")
    done = set()
    if (output / "steps.jsonl").exists():
        done = {json.loads(line)["stage"] for line in (output / "steps.jsonl").read_text().splitlines()
                if json.loads(line)["exit_status"] == 0}
    write_lock = threading.Lock()
    registry = a.lock_root.parent / "gpu-registry"
    registry.mkdir(parents=True, exist_ok=True)
    failures = []

    def destination(step):
        command = step["command"]
        return Path(command[command.index("--output") + 1]) if "--output" in command else None

    def run(step, slot, gpu, cpu_start=0):
        if step["name"] in done:
            return 0
        out = destination(step) if step["name"].split("-")[0] in ("xgb", "pa") else None
        if out is not None and (out / "evaluation.json").exists():
            print(f"{step['name']} already complete (evaluation.json present)", flush=True)
            return 0
        if out is not None and out.exists():
            out.rename(out.with_name(out.name + f".incomplete-{run_id}"))
        values = dict(job=f"{run_id}-{step['name']}", cpus=a.cpus, memory_gib=a.memory_gib, seconds=a.seconds, gpu_uuid=gpu or "")
        command = [part.format(**values) for part in executors[step["executor"]]] + [
            (gpu if (gpu and part == a.gpu_uuids[0]) else part) for part in step["command"]]
        lock_dir = a.lock_root / slot
        lock_dir.mkdir(parents=True, exist_ok=True)
        log_path = output / (step["name"] + ".log")
        if log_path.exists():
            log_path.rename(log_path.with_suffix(f".log.{run_id}.previous"))
        with log_path.open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PLAN6B_LOCK_DIR": str(lock_dir), "PLAN6B_CPU_START": str(cpu_start),
                                         "PLAN6B_GPU_REGISTRY": str(registry)})
        record = dict(stage=step["name"], slot=slot, command=command, exit_status=result.returncode)
        with write_lock, (output / "steps.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"{step['name']} slot={slot} exit={result.returncode}", flush=True)
        return result.returncode

    def serial(names):
        for step in names:
            if run(step, "serial", None):
                failures.append(step["name"])
                return False
        return True

    scoring = [s for s in steps if s["name"].split("-")[0] in ("xgb", "pa")]
    first = [s for s in steps if s["name"] == "admit-inputs"]
    rest = [s for s in steps if s not in scoring and s not in first]
    if not serial(first):
        return 1
    queues = {"gpu": queue.Queue(), "cpu": queue.Queue()}
    for s in scoring:
        queues[s["executor"]].put(s)

    def worker(kind, slot, gpu, cpu_start):
        while True:
            try:
                step = queues[kind].get_nowait()
            except queue.Empty:
                return
            if run(step, slot, gpu, cpu_start):
                failures.append(step["name"])

    gpus = [] if a.gpu_uuids == ["none"] else a.gpu_uuids
    slots = [("gpu", f"gpu{i}-{g}", g) for g in gpus for i in range(a.gpu_slots_per_device)]
    slots += [("cpu", f"cpu-{i}", None) for i in range(a.cpu_slots)]
    threads = [threading.Thread(target=worker, args=(*slot, a.cpu_base + k * a.cpus)) for k, slot in enumerate(slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if not gpus and not queues["gpu"].empty():
        print(f"CPU-only pass complete; {queues['gpu'].qsize()} GPU steps left for a later pass", flush=True)
        return 1 if failures else 3
    if failures or not serial(rest):
        (output / "failure.json").write_text(json.dumps({"failed": failures}, indent=2) + "\n")
        return 1
    if hashes != {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in metadata}:
        raise ValueError("Configuration/source changed during the run")
    (output / "completion.json").write_text(json.dumps(dict(status="complete", stages=len(steps), inputs_sha256=hashes,
        scope="All requested commands completed; parallel scheduling of the planned steps."), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
