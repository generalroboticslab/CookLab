"""Verify physical-GPU exclusion, occupied-card waiting and dependency execution."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paper_queue", root / "tools/paper_queue.py")
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)
devices = "\n".join(f"{gpu}, GPU-{gpu}, 0, 0" for gpu in range(9))
assert queue.idle_gpus(devices, "") == list(range(8))
assert queue.idle_gpus(devices, "GPU-0, 100\nGPU-4, 104") == [1, 2, 3, 5, 6, 7]
assert queue.idle_gpus(devices.replace("2, GPU-2, 0, 0", "2, GPU-2, 513, 0"), "") == [
    0,
    1,
    3,
    4,
    5,
    6,
    7,
]
assert queue.idle_gpus(devices.replace("2, GPU-2, 0, 0", "2, GPU-2, 0, 5"), "") == [
    0,
    1,
    3,
    4,
    5,
    6,
    7,
]
temporary = Path(tempfile.mkdtemp(prefix="cooklab-paper-queue-"))
light = dict(command=["python", "-u", "paper_worker.py", "fit", "primary", "job.json"])
heavy = dict(command=["python", "-u", "paper_worker.py", "fit", "diffusion", "job.json"])
owned = {"first": dict(pid=10, gpu=0, shareable=True)}
parents = {11: 10, 10: 1, 99: 1}
assert 0 in queue.shared_gpus(devices, "GPU-0, 11", owned, parents, light)
assert 0 not in queue.shared_gpus(devices, "GPU-0, 99", owned, parents, light)
assert 0 not in queue.shared_gpus(devices, "GPU-0, 11", owned, parents, heavy)
assert all(gpu < 8 for gpu in queue.shared_gpus(devices, "", {}, {}, light))
full = {str(pid): dict(pid=pid, gpu=0, shareable=True) for pid in [10, 20, 30]}
assert 0 not in queue.shared_gpus(devices, "GPU-0, 11", full, parents, light)
assert 0 not in queue.shared_gpus(
    devices.replace("0, GPU-0, 0, 0", "0, GPU-0, 25000, 30"), "GPU-0, 11", owned, parents, light
)
assert 0 not in queue.shared_gpus(
    devices.replace("0, GPU-0, 0, 0", "0, GPU-0, 1000, 95"), "GPU-0, 11", owned, parents, light
)
binary = temporary / "nvidia-smi"
binary.write_text(
    "#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\n"
    f"p=Path({str(temporary)!r})\n"
    f"devices={devices!r}\n"
    "print(devices if 'query-gpu=' in sys.argv[1] else '\\n'.join("
    "f'GPU-{i}, {100+i}' for i in range(5)) if not (p/'release').exists() else '')\n"
)
binary.chmod(0o755)
jobs = [
    dict(
        name=name,
        dependencies=dependencies,
        command=[
            sys.executable,
            "-c",
            "import os;from pathlib import Path;"
            f"Path({str(temporary / (name + '.gpu'))!r}).write_text(os.environ['CUDA_VISIBLE_DEVICES'])",
        ],
    )
    for name, dependencies in [("first", []), ("second", ["first"])]
]
(temporary / "plan.json").write_text(
    json.dumps(dict(checkout=str(temporary), jobs=jobs, allowed_physical_gpus=list(range(5))))
)
log = (temporary / "test.log").open("w")
process = subprocess.Popen(
    [sys.executable, str(root / "tools/paper_queue.py"), "--run", str(temporary)],
    env=dict(os.environ, PATH=str(temporary) + os.pathsep + os.environ["PATH"]),
    stdout=log,
    stderr=subprocess.STDOUT,
)
time.sleep(2)
status = json.loads((temporary / "status.json").read_text())
assert status["status"] == "waiting_for_gpu", status
assert not (temporary / "first.gpu").exists()
(temporary / "release").touch()
assert process.wait(timeout=30) == 0, (temporary / "test.log").read_text()
log.close()
status = json.loads((temporary / "status.json").read_text())
assert status["status"] == "complete" and status["completed"] == 2, status
assert all(
    int((temporary / (name + ".gpu")).read_text()) in range(5) for name in ["first", "second"]
)
print(
    "PASS: busy cards wait, configured GPUs 0–4 only, idle GPUs 5–7 excluded, prerequisites respected, final status complete"
)
