"""Bridge native full-budget fits, validation locks, tests, and fresh memory teachers."""

import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

action, family, argument = sys.argv[1:]
root = Path(__file__).resolve().parents[1]
run = root.parent
plan = json.loads((run / "plan.json").read_text())
if action == "fit":
    path = Path(argument)
    job = json.loads(path.read_text())
    folder = path.parent.parent
    if job.get("teacher") == "selected_ae":
        lock = json.loads((folder / "ae_lock.json").read_text())
        job["teacher"] = next(row["teacher"] for row in lock["jobs"] if row["seed"] == job["seed"])
        path.write_text(json.dumps(job, indent=2) + "\n")
    command = "train.py" if family == "post_temperature" else "fit.py"
    subprocess.run([sys.executable, "-u", str(folder / command), str(path)], check=True)
elif action == "anchors":
    seed = int(family)
    selected = json.loads(
        (root / f"tasks/surface_memory/history/selected/reset_s{seed}/selection.json").read_text()
    )
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(root / "tools/build_memory_anchors.py"),
            "--checkpoint",
            str(Path(selected["folder"]) / "model.pt"),
            "--seed",
            str(seed),
            "--output",
            str(run / f"anchors_s{seed}"),
        ],
        check=True,
    )
elif action in ["control", "representation"]:
    subprocess.run(
        [sys.executable, "-u", str(root / "tools/paper_controls.py"), action, family, str(run)],
        check=True,
    )
elif action == "select":
    group = plan["groups"][family]
    folder = Path(group["folder"])
    jobs = [json.loads(Path(path).read_text()) for path in group["specs"]]
    images = family in ["spatial", "diffusion"]
    temperature = family == "post_temperature"
    key_fields = [
        key
        for key in jobs[0]
        if key not in ["name", "rate", "lr", "seed", "epochs", "stage", "teacher"]
    ]
    if temperature:
        key_fields += ["seed"]
    selected, review = [], []
    identities = sorted({tuple(job[key] for key in key_fields) for job in jobs})
    for identity in identities:
        candidates = [job for job in jobs if tuple(job[key] for key in key_fields) == identity]
        rates = sorted({job.get("rate", job.get("lr")) for job in candidates})
        ranking = []
        for rate in rates:
            trials = [job for job in candidates if job.get("rate", job.get("lr")) == rate]
            assert sorted(job["seed"] for job in trials) == (
                [identity[-1]] if temperature else [0, 1, 2]
            )
            scores = []
            for job in trials:
                trial = folder / "trials" / job["name"]
                complete = trial / ("result.json" if images else "complete.json")
                assert complete.exists(), complete
                result = json.loads(
                    (complete if images or temperature else trial / "validation.json").read_text()
                )
                score = (
                    result["best_score"]
                    if images
                    else (
                        result["validation_MAE_C"]
                        if temperature
                        else (-result["macro_f1"] if job.get("target") == "food" else result["mae"])
                    )
                )
                scores.append(score)
                review.append(
                    dict(name=job["name"], validation_score=score, rate=rate, seed=job["seed"])
                )
            ranking.append((sum(scores) / len(scores), rate, trials))
        selected.extend(min(ranking, key=lambda row: row[:2])[2])
    for job in selected:
        trial = folder / "trials" / job["name"]
        checkpoint = trial / ("best.pt" if images or temperature else "model.pt")
        job["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if family == "ae":
            job["teacher"] = str(trial / "teacher.pt")
        if not images and not temperature:
            job["stage"] = "test"
    # Image evaluators compare exact training specifications; hashes belong in the lock.
    hashes = {job["name"]: job.pop("checkpoint_sha256") for job in selected} if images else {}
    lock = dict(
        jobs=selected,
        selected=selected,
        checkpoint_sha256=hashes,
        validation_reviews=review,
        test_used_for_selection=False,
        selection="validation per seed" if temperature else "three-seed mean validation",
    )
    lock_path = folder / (
        (family + "_lock.json")
        if family in ["ae", "olfactory"]
        else "dual_selection_lock.json" if family == "paired" else "selection_lock.json"
    )
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    if family == "ae":
        (folder / "ae_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    for job in selected:
        path = folder / "jobs" / (job["name"] + "_test.json")
        path.write_text(json.dumps(job, indent=2) + "\n")
        if temperature:
            continue
        if family == "paired":
            job["study"] = "dual"
            path.write_text(json.dumps(job, indent=2) + "\n")
        command = "evaluate.py" if images or family == "paired" else "fit.py"
        print(f"Locked test {family}: {job['name']}", flush=True)
        subprocess.run([sys.executable, "-u", str(folder / command), str(path)], check=True)
        if family == "primary":
            trial = folder / "trials" / job["name"]
            (trial / "test_verified.json").write_text(
                json.dumps(
                    dict(
                        prediction_sha256=hashlib.sha256(
                            (trial / "test_predictions.csv").read_bytes()
                        ).hexdigest()
                    )
                )
            )
    if family == "primary":
        (folder / "verification.json").write_text(
            json.dumps(
                dict(
                    status="passed",
                    models=len(selected),
                    validation_only_selection=True,
                    frozen_checkpoint_hashes_verified=True,
                )
            )
        )
    if family == "paired":
        for target, seed in itertools.product(["food", "visible", "hidden"], range(3)):
            job = dict(
                name=f"prediction_average_{target}_s{seed}",
                target=target,
                seed=seed,
                method="prediction_average",
                study="dual",
            )
            path = folder / "jobs" / (job["name"] + ".json")
            path.write_text(json.dumps(job))
            subprocess.run(
                [sys.executable, "-u", str(folder / "evaluate.py"), str(path)], check=True
            )
    if temperature:
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(root / "tools/paper_controls.py"),
                "temperature",
                family,
                str(run),
            ],
            check=True,
        )
    print(f"Completed {family}: {len(jobs)} fits, {len(selected)} locked tests", flush=True)
else:
    raise ValueError(action)
