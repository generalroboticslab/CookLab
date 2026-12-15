"""Run the paper queue on its explicitly allowed physical GPUs."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def idle_gpus(devices, applications):
    """Require no compute process, less than 512 MiB, and utilization below 5%."""
    occupied = {line.split(",")[0].strip() for line in applications.splitlines() if line.strip()}
    return [
        int(index)
        for index, uuid, memory, utilization in (line.split(",") for line in devices.splitlines())
        if int(index) in range(8)
        and uuid.strip() not in occupied
        and int(memory) < 512
        and int(utilization) < 5
    ]


def shared_gpus(devices, applications, active, parents, job):
    """Share only our lightweight fits, with at most three workers and 24 GiB allocated."""
    shareable = (
        len(job["command"]) > 4
        and job["command"][3] == "fit"
        and job["command"][4] not in ["spatial", "diffusion"]
    )
    roots = {item["pid"] for item in active.values()}
    eligible = []
    for index, uuid, memory, utilization in (line.split(",") for line in devices.splitlines()):
        gpu = int(index)
        if gpu not in range(8):
            continue
        slots = [item for item in active.values() if item["gpu"] == gpu]
        if len(slots) >= (3 if shareable else 1) or any(not item["shareable"] for item in slots):
            continue
        foreign = False
        for line in applications.splitlines():
            if not line.strip():
                continue
            owner, pid = line.split(",")
            if owner.strip() != uuid.strip():
                continue
            pid = int(pid)
            while pid not in roots and pid in parents and pid > 1:
                pid = parents[pid]
            if pid not in roots:
                foreign = True
        if (
            foreign
            or int(utilization) >= (90 if slots else 5)
            or int(memory) >= (24576 if slots else 512)
        ):
            continue
        eligible.append(gpu)
    return eligible


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    lock = (run / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((run / "plan.json").read_text())
    (run / "logs").mkdir(exist_ok=True)
    (run / "finished").mkdir(exist_ok=True)
    (run / "queue.pid").write_text(str(os.getpid()) + "\n")
    active, failed, heartbeat = {}, {}, 0
    environment = dict(
        os.environ,
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONDONTWRITEBYTECODE="1",
        USE_TF="0",
        USE_FLAX="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    while True:
        allowed_gpus = json.loads((run / "plan.json").read_text())["allowed_physical_gpus"]
        assert allowed_gpus and set(allowed_gpus) <= set(range(8))
        completed = {path.stem for path in (run / "finished").glob("*.json")}
        for name, item in list(active.items()):
            code = item["process"].poll()
            if code is None:
                continue
            item["stream"].close()
            record = dict(name=name, gpu=item["gpu"], returncode=code, finished=time.time())
            if code == 0:
                (run / "finished" / (name + ".json")).write_text(json.dumps(record))
                completed.add(name)
            else:
                failed[name] = record
            print(json.dumps(record), flush=True)
            del active[name]
        pending = [
            job
            for job in plan["jobs"]
            if job["name"] not in completed | set(failed)
            and job["name"] not in {item["name"] for item in active.values()}
        ]
        devices = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        applications = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            text=True,
        )
        parents = {
            int(pid): int(parent)
            for pid, parent in (
                line.split()
                for line in subprocess.check_output(
                    ["ps", "-e", "-o", "pid=,ppid="], text=True
                ).splitlines()
            )
        }
        available = [gpu for gpu in idle_gpus(devices, applications) if gpu in allowed_gpus]
        for gpu in allowed_gpus:
            while True:
                ready = [job for job in pending if set(job["dependencies"]) <= completed]
                if not ready or gpu not in shared_gpus(
                    devices, applications, active, parents, ready[0]
                ):
                    break
                job = ready[0]
                stream = (run / "logs" / (job["name"] + ".log")).open("a")
                process = subprocess.Popen(
                    job["command"],
                    cwd=plan["checkout"],
                    env=dict(environment, CUDA_VISIBLE_DEVICES=str(gpu)),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                active[job["name"]] = dict(
                    name=job["name"],
                    gpu=gpu,
                    pid=process.pid,
                    process=process,
                    stream=stream,
                    shareable=len(job["command"]) > 4
                    and job["command"][3] == "fit"
                    and job["command"][4] not in ["spatial", "diffusion"],
                )
                pending.remove(job)
                print(f"GPU {gpu}: {job['name']} pid={process.pid}", flush=True)
        if time.monotonic() - heartbeat >= 20 or not active and not pending:
            status = dict(
                status=(
                    "running"
                    if active
                    else "waiting_for_gpu" if pending else "failed" if failed else "complete"
                ),
                pid=os.getpid(),
                updated_unix=time.time(),
                allowed_gpus=allowed_gpus,
                draining_gpus=sorted(
                    {item["gpu"] for item in active.values() if item["gpu"] not in allowed_gpus}
                ),
                completed=len(completed),
                total=len(plan["jobs"]),
                pending=len(pending),
                failed=failed,
                active=[
                    dict(gpu=item["gpu"], name=item["name"], pid=item["pid"])
                    for item in active.values()
                ],
                idle_gpus=available,
            )
            if (
                not active
                and pending
                and not any(set(job["dependencies"]) <= completed for job in pending)
            ):
                status["status"] = "blocked_by_failed_dependency"
            (run / "status.tmp").write_text(json.dumps(status, indent=2) + "\n")
            (run / "status.tmp").replace(run / "status.json")
            print(json.dumps(status), flush=True)
            heartbeat = time.monotonic()
        if not active and (not pending or status["status"] == "blocked_by_failed_dependency"):
            break
        time.sleep(5)
    sys.exit(1 if failed else 0)
