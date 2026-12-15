"""Post-flip whole-pan surface temperature from causal, frozen multimodal features."""

import copy
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
(ROOT / "trials").mkdir(exist_ok=True)
torch.set_num_threads(2)


def train_job(spec):
    """Fit one declared regression head, stopping on validation MAE without test access."""
    torch.manual_seed(spec["seed"])
    torch.cuda.manual_seed_all(spec["seed"])
    torch.use_deterministic_algorithms(True)
    data = torch.load(ROOT / "dataset.pt", map_location="cuda", weights_only=False)
    columns = {
        "V": ["rgb"],
        "AO": ["audio", "gas"],
        "VAO": ["rgb", "audio", "gas"],
        "VAOT": ["rgb", "audio", "gas", "thermal"],
    }[spec["input"]]
    x = torch.cat([data[k] for k in columns], 1)
    y = data["target"]
    weight = data["weight"]
    frame = pd.DataFrame(data["records"])
    masks = {
        s: torch.tensor(frame.split.eq(s).to_numpy(), device="cuda")
        for s in ["train", "validation", "test"]
    }
    model = nn.Sequential(
        nn.Linear(x.shape[1], 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01)
    best = float("inf")
    stale = 0
    history = []
    folder = ROOT / "trials" / spec["name"]
    folder.mkdir(exist_ok=True)
    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        prediction = model(x[masks["train"]]).flatten()
        loss = ((prediction - y[masks["train"]]).square() * weight[masks["train"]]).sum() / weight[
            masks["train"]
        ].sum()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        model.eval()
        torch.set_grad_enabled(False)
        prediction = model(x[masks["validation"]]).flatten()
        score = (
            float(
                ((prediction - y[masks["validation"]]).abs() * weight[masks["validation"]]).sum()
                / weight[masks["validation"]].sum()
            )
            * data["target_scale"]
        )
        torch.set_grad_enabled(True)
        history.append(dict(epoch=epoch, training_loss=float(loss), validation_MAE_C=score))
        if score < best - 1e-6:
            best = score
            stale = 0
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        else:
            stale += 1
        if epoch % 10 == 0:
            print(spec["name"], "epoch", epoch, "validation MAE C", round(score, 4), flush=True)
        if stale >= 20:
            break
    torch.save(
        dict(
            spec=spec,
            state=best_state,
            input_dim=x.shape[1],
            validation_MAE_C=best,
            best_epoch=best_epoch,
            dataset_sha256=hashlib.sha256((ROOT / "dataset.pt").read_bytes()).hexdigest(),
        ),
        folder / "best.pt",
    )
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    (folder / "complete.json").write_text(
        json.dumps(
            dict(
                spec=spec,
                validation_MAE_C=best,
                epochs=len(history),
                checkpoint_sha256=hashlib.sha256((folder / "best.pt").read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )
    print("FIT COMPLETE", spec["name"], flush=True)


if __name__ == "__main__":
    train_job(json.loads(Path(sys.argv[1]).read_text()))
