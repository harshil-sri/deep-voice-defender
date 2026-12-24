"""Fine-tune the detector. Selection uses only the `select` store (ASVspoof 5 dev:
attacks and speakers that are not in training); test stores are never opened here.

  python -m detector.train --data STORE --bench STORE --corpora asv19,asv5 --out runs/main
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from detector.audio import SR, augment, fit_length
from detector.metrics import eer
from detector.model import Detector, load, save
from detector.store import Store


class TrainSet(Dataset):
    def __init__(self, stores, seconds, use_aug, seed):
        self.stores, self.n, self.use_aug, self.seed = stores, int(seconds * SR), use_aug, seed
        self.index = [(s, i) for s, st in enumerate(stores) for i in range(len(st))]
        # each (corpus, class) cell gets equal mass, so neither corpus nor class dominates
        cell = np.concatenate([st.labels + 2 * s for s, st in enumerate(stores)])
        self.weights = 1.0 / np.bincount(cell)[cell]
        self.epoch = 0

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        s, i = self.index[k]
        rng = np.random.default_rng([self.seed, k, int(torch.randint(2 ** 31, (1,)))])
        x = fit_length(self.stores[s].wave(i), self.n, rng)
        if self.use_aug:
            x = augment(x, rng)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), float(self.stores[s].labels[i])


class EvalSet(Dataset):
    def __init__(self, store, seconds=4.0):
        self.store, self.n = store, int(seconds * SR)

    def __len__(self):
        return len(self.store)

    def __getitem__(self, i):
        return torch.from_numpy(np.ascontiguousarray(fit_length(self.store.wave(i), self.n)))


@torch.no_grad()
def score_store(model, store, device, batch=64, workers=2):
    model.eval()
    out = []
    for x in DataLoader(EvalSet(store), batch, num_workers=workers):
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).numpy()


def selection_metric(scores, store):
    """Mean EER over the fixed conditions, so a model cannot win on clean audio alone."""
    cond = np.array([r["condition"] for r in store.rows])
    per = {c: eer(scores[(cond == c) & (store.labels == 1)], scores[(cond == c) & (store.labels == 0)])[0]
           for c in sorted(set(cond))}
    return float(np.mean(list(per.values()))), per


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="store folder(s), comma separated")
    p.add_argument("--bench", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--corpora", default="asv19,asv5")
    p.add_argument("--no_aug", action="store_true")
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lr_head", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=600)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hours", type=float, default=7.0)
    p.add_argument("--init", help="checkpoint to continue from instead of plain XLS-R")
    p.add_argument("--extra_select", default="", help="more selection stores (path/name, comma separated); "
                   "the best step minimises the mean EER over all of them")
    p.add_argument("--tiny", action="store_true", help="random tiny encoder, for smoke tests")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"

    roots = a.data.split(",")
    stores = [Store(next(r for r in roots if os.path.exists(f"{r}/train_{c}.csv")), f"train_{c}")
              for c in a.corpora.split(",")]
    data = TrainSet(stores, a.seconds, not a.no_aug, a.seed)
    select = Store(a.bench, "select")
    extra = [Store(*q.rsplit("/", 1)) for q in a.extra_select.split(",") if q]
    sampler = WeightedRandomSampler(torch.as_tensor(data.weights), a.steps * a.batch, replacement=True,
                                    generator=torch.Generator().manual_seed(a.seed))
    loader = DataLoader(data, a.batch, sampler=sampler, num_workers=a.workers, drop_last=True, pin_memory=cuda,
                        persistent_workers=a.workers > 0)

    if a.init:
        model, _ = load(a.init, device)
    elif a.tiny:
        from transformers import Wav2Vec2Config
        cfg = Wav2Vec2Config(conv_dim=(16,) * 7, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                             do_stable_layer_norm=True, feat_extract_norm="layer", layerdrop=0.0,
                             apply_spec_augment=False).to_dict()
        model = Detector(2, config=cfg, pretrained=False)
    else:
        model = Detector(a.layers)
    model.to(device)
    opt = torch.optim.AdamW(model.param_groups(a.lr, a.lr_head))

    def lr_at(step):  # linear warm-up, then cosine down to 5%
        if step < a.warmup:
            return (step + 1) / a.warmup
        t = (step - a.warmup) / max(1, a.steps - a.warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler(enabled=cuda)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history, best, run_loss, t0 = [], 1.0, [], time.time()
    print(json.dumps(vars(a)), "params(M)", round(sum(q.numel() for q in model.parameters()) / 1e6, 1),
          "train clips", len(data), flush=True)

    model.train()
    for step, (x, y) in enumerate(loader, 1):
        x, y = x.to(device, non_blocking=True), y.float().to(device, non_blocking=True)
        with torch.autocast(device.type, torch.float16, enabled=cuda):
            logit = model(x)
        loss = loss_fn(logit.float(), y * 0.95 + 0.025)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss.append(loss.item())
        if step in (20, 100) or step % 250 == 0:
            print(f"step {step} loss {np.mean(run_loss[-250:]):.4f} "
                  f"{step * a.batch / (time.time() - t0):.1f} clips/s", flush=True)
        out_of_time = time.time() - t0 > a.hours * 3600
        if step % a.eval_every == 0 or step == a.steps or out_of_time:
            scores = score_store(model, select, device)
            mean, per = selection_metric(scores, select)
            more = {st.name: selection_metric(score_store(model, st, device), st)[0] for st in extra}
            history.append({"step": step, "loss": float(np.mean(run_loss[-a.eval_every:])), "select_eer": mean, **per,
                            **more})
            mean = float(np.mean([mean, *more.values()]))
            flag = ""
            if mean < best or len(history) == 1:
                best, flag = mean, " *best"
                save(model, f"{a.out}/best.pt", step=step, select_eer=mean)
                np.save(f"{a.out}/select_scores.npy", scores)
            with open(f"{a.out}/history.json", "w") as f:
                json.dump({"args": vars(a), "best": best, "history": history}, f, indent=1)
            print(f"== step {step} select EER {mean * 100:.2f}% "
                  + " ".join(f"{k}={v * 100:.2f}" for k, v in {**per, **more}.items()) + flag, flush=True)
            model.train()
            if out_of_time:
                print("time budget reached", flush=True)
                break
    print("TRAIN DONE", a.out, f"best {best * 100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
