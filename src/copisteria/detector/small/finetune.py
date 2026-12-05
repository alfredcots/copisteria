"""Fine-tune a released v7 detector on an export (copisteria.detector.small.export): the model and its class list as
they are, every class trained (the whole 270-class head, so the classes the page shows are learned against each
other), from the checkpoint's EMA weights at a low learning rate.

  python -m copisteria.detector.small.export index.jsonl DATA data/export --taxonomy models/yolo_v7_taxonomy.json \\
      --min-count 0
  python -m copisteria.detector.small.finetune --weights models/small/v7_obj-recall_best.pt --data data/export \\
      --out runs/det-trem [--steps 4000] [--lr 1e-4] [--batch 4] [--crop 1024] [--device cuda|mps|cpu]

Export with ``--min-count 0``: a fine-tuning set is small, and bucketing its rare classes into their family's ``_x``
would teach the model to call a real note_32nd note_x.

What keeps a fine-tune from undoing the released model: the BatchNorm statistics stay frozen (small batches, and
pages from one renderer, would pull them off the scans the model was tuned for), the learning rate is low and warms
up, weights decay toward the released ones (L2-SP, ``--anchor``), and an EMA of the weights is what is saved and
scored. The checkpoint has the released ones' format ({"ema", "arch", "classes", "params", "epoch", "res"}), so the
reader takes it as it is: COPISTERIA_DETECTOR=<checkpoint>.

Validation decodes every val page whole and matches the detections (confidence 0.3 and up) to the labels at IoU 0.5
within a class: recall and precision per class, and over every class but the ones ``--focus`` names, so a gain on
the focus classes can be weighed against what it costs the rest.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch

from . import models as M
from .data import CropDataset, PageDataset, collate, load_meta, render_targets


def _device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():     # Apple silicon
        return "mps"
    return "cpu"


def _freeze_bn(model):
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


@torch.no_grad()
def evaluate(model, root, rows, classes, device, conf=0.3, iou=0.5, focus=("bTrem", "fTrem"), limit=None):
    """Per class: true positives, labels, detections (one-to-one within a class, best IoU first)."""
    model.eval()
    ds = PageDataset(root, rows[:limit] if limit else rows)
    tp, n_gt, n_det = Counter(), Counter(), Counter()
    for k in range(len(ds)):
        s = ds[k]
        out = model(s["img"][None].to(device))
        d = M.decode(model, out, thresh=conf)[0]
        dets = [(int(c), b) for c, b, sc in zip(d["cls"].tolist(), d["boxes"].tolist(), d["scores"].tolist()) if sc >= conf]
        gts = [(int(b[0]), b[1:5]) for b in s["boxes"].tolist()]
        for c, _ in gts:
            n_gt[classes[c]] += 1
        for c, _ in dets:
            n_det[classes[c]] += 1
        pairs = sorted(((_iou(db, gb), i, j) for i, (dc, db) in enumerate(dets) for j, (gc, gb) in enumerate(gts)
                        if dc == gc), reverse=True)
        used_d, used_g = set(), set()
        for v, i, j in pairs:
            if v < iou:
                break
            if i in used_d or j in used_g:
                continue
            used_d.add(i); used_g.add(j); tp[classes[dets[i][0]]] += 1
    rest = [c for c in n_gt if c not in focus]
    summ = {
        "focus": {c: {"R": tp[c] / max(1, n_gt[c]), "P": tp[c] / max(1, n_det[c]), "n": n_gt[c]} for c in focus},
        "rest_R": sum(tp[c] for c in rest) / max(1, sum(n_gt[c] for c in rest)),
        "rest_P": sum(tp[c] for c in rest) / max(1, sum(n_det[c] for c in n_det if c not in focus)),
        "per_class": {c: {"R": round(tp[c] / max(1, n_gt[c]), 4), "P": round(tp[c] / max(1, n_det[c]), 4), "n": n_gt[c]}
                      for c in sorted(set(n_gt) | set(n_det))},
    }
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="the released checkpoint to start from")
    ap.add_argument("--data", required=True, help="an export dir (meta/train.jsonl, meta/val.jsonl, images/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=1024)
    ap.add_argument("--anchor", type=float, default=1e-3, help="L2 pull toward the released weights (L2-SP)")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-limit", type=int, default=None, help="val pages scored (all by default)")
    ap.add_argument("--device", default=_device(), help="cuda, mps (Apple silicon) or cpu; the first there is")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch's default)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--focus", default="bTrem,fTrem", help="classes reported apart in validation")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    print("device:", dev, flush=True)

    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    classes = ck["classes"]
    model = M.build(ck["arch"], classes)
    model.load_state_dict(ck["ema"])
    model.to(dev)
    anchor = {k: v.detach().clone().to(dev) for k, v in model.named_parameters()}
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    attr_cls_mask = torch.tensor([c.partition("_")[0] in M.ATTR_CLASS_PREFIXES for c in classes], device=dev)

    data = Path(a.data)
    tax = json.loads((data / "taxonomy.json").read_text())["classes"]
    if tax != classes:
        raise SystemExit("the export's class list is not the checkpoint's: export with --taxonomy models/yolo_v7_taxonomy.json")
    train_rows, val_rows = load_meta(data / "meta" / "train.jsonl"), load_meta(data / "meta" / "val.jsonl")
    ds = CropDataset(data, train_rows, crop=a.crop, seed=a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate,
                                     drop_last=True, persistent_workers=a.workers > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    focus = tuple(c for c in a.focus.split(",") if c)
    log = (out / "log.jsonl").open("a")

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        return a.lr * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.steps - a.warmup)))

    def save(name, res, step):
        torch.save({"ema": ema.state_dict(), "arch": ck["arch"], "classes": classes, "params": ck.get("params"),
                    "epoch": step, "res": res, "base": str(a.weights)}, out / name)

    base = evaluate(model, data, val_rows, classes, dev, focus=focus, limit=a.val_limit)
    print("before:", json.dumps({k: v for k, v in base.items() if k != "per_class"}), flush=True)
    log.write(json.dumps({"step": 0, "val": base}) + "\n"); log.flush()
    step, t0, best = 0, time.time(), None
    while step < a.steps:
        for batch in dl:
            if step >= a.steps:
                break
            model.train(); _freeze_bn(model)
            x = batch["img"].to(dev)
            H, W = x.shape[-2:]
            out_ = model(x)
            t = render_targets(batch["boxes"], H, W, model.stride, len(classes), dev)
            loss, parts, _ = M.compute_loss(model, out_, t, attr_cls_mask)
            if a.anchor:
                loss = loss + a.anchor * sum(((p - anchor[n]) ** 2).sum() for n, p in model.named_parameters()
                                             if p.requires_grad)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            step += 1
            if step % 10 == 0:
                rec = {"step": step, "loss": round(float(loss), 4), "lr": lr_at(step), **{k: round(v, 4) for k, v in parts.items()},
                       "s_per_step": round((time.time() - t0) / step, 2)}
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(rec, flush=True)
            if step % a.val_every == 0 or step == a.steps:
                res = evaluate(ema, data, val_rows, classes, dev, focus=focus, limit=a.val_limit)
                log.write(json.dumps({"step": step, "val": res}) + "\n"); log.flush()
                print("val:", json.dumps({k: v for k, v in res.items() if k != "per_class"}), flush=True)
                save("last.pt", res, step)
                f1 = sum(2 * v["R"] * v["P"] / max(1e-9, v["R"] + v["P"]) for v in res["focus"].values())
                score = f1 / max(1, len(focus)) - max(0.0, base["rest_R"] - res["rest_R"]) * 10
                if best is None or score > best:
                    best = score
                    save("best.pt", res, step)


if __name__ == "__main__":
    main()
