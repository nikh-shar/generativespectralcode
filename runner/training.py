# Train with coefficient error, latent KL and triangle log-area loss.

import math
import numpy as np
import torch
import data as io
import runtime as ops
from settings import check, report_bands
from model import BandVAE, band_mse
from geometry import TriangleAreaLoss

LOSS_NAMES = ("total", "coeff_mse", "weighted_kl", "log_area")


class Objective:
    def __init__(self, cfg, mesh, data):
        device = mesh.phi.device
        self.weights = torch.tensor(
            cfg["loss"]["report_weights"], dtype=torch.float32, device=device
        )
        self.betas = torch.tensor([cfg["loss"]["beta"]], dtype=torch.float32, device=device)
        self.area_weight = cfg["loss"]["area_weight"]
        self.area = TriangleAreaLoss(mesh.phi, mesh.faces, data["mean"], data["scale"], device)

    def weighted(self, errors):
        return (errors * self.weights).sum(-1) / self.weights.sum()

    def training_terms(self, y, x, kls, face_ids):
        # Report area loss before weighting; only the total includes its multiplier.
        rec = self.weighted(band_mse(y, x)).mean()
        kl = (kls * self.betas).sum(1).mean()
        area = self.area(y, x, face_ids)
        return torch.stack((rec + kl + self.area_weight * area, rec, kl, area))


@torch.inference_mode()
def validate_epoch(model, data, cfg, obj, face_ids):
    t, x_all = cfg["training"], data["x"]
    device = x_all.device
    # Reuse the same noise sequence when comparing validation scores across epochs.
    rng = ops.generator(device, t["seed"] + 10002)
    model.eval()
    ids = data["indices"]["validation"]
    bands = report_bands(x_all.shape[1])
    det = torch.zeros(len(bands), device=device, dtype=torch.float64)
    sampled = torch.zeros_like(det)
    kl = obj.betas.new_zeros(1, dtype=torch.float64)
    area = det.new_zeros(())
    for group in ops.batches(ids, t["batch_size"]):
        x = x_all[group]
        pred, _, _ = model(x, sample=False)
        det += band_mse(pred, x).double().sum(0)
        for _ in range(t["validation_mc"]):
            y, kls, _ = model(x, generator=rng)
            sampled += band_mse(y, x).double().sum(0)
            kl += kls.double().sum(0)
            area += obj.area(y, x, face_ids).double() * len(group)
    n = len(ids) * t["validation_mc"]
    det, sampled, kl, area = det / len(ids), sampled / n, kl / n, area / n
    rec = float(obj.weighted(sampled))
    weighted_kl = float((kl * obj.betas).sum())
    result = dict(
        det_weighted=float(obj.weighted(det)),
        mc_weighted=rec,
        val_weighted_kl=weighted_kl,
        val_log_area=float(area),
        regularized_score=rec + weighted_kl,
    )
    for (lo, hi), a, b in zip(bands, det.tolist(), sampled.tolist()):
        result[f"det_mse_{lo+1}_{hi}"] = a
        result[f"mc_mse_{lo+1}_{hi}"] = b
    result["kl_stage_1"] = float(kl[0])
    check(all(math.isfinite(v) for v in result.values()), "Nonfinite validation score.")
    return result


def train(run, data, cfg, mesh):
    t = cfg["training"]
    seed, device = t["seed"], data["x"].device
    ops.deterministic(seed)
    root = run / "vae"
    root.mkdir(exist_ok=False)
    model = BandVAE(cfg["architecture"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t["epochs"], eta_min=t["min_lr"]
    )
    start, history, best = 1, [], {}
    obj = Objective(cfg, mesh, data)
    face_count = len(mesh.faces)
    validation_faces = torch.randperm(
        face_count, device=device, generator=ops.generator(device, seed + 8311)
    )[: t["validation_faces"]]
    for epoch in range(start, t["epochs"] + 1):
        torch.cuda.manual_seed(seed + 700000 + epoch)
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        perm = np.random.default_rng(seed + epoch).permutation(data["indices"]["train"])
        # Separate streams keep posterior noise and face sampling independent.
        posterior_rng = ops.generator(device, seed + 100000 + epoch)
        face_rng = ops.generator(device, seed + 200000 + epoch)
        totals = torch.zeros(len(LOSS_NAMES), dtype=torch.float64, device=device)
        for ids in ops.batches(perm, t["batch_size"]):
            x = data["x"][ids]
            face_ids = torch.randperm(face_count, device=device, generator=face_rng)[
                : t["train_faces"]
            ]
            optimizer.zero_grad(set_to_none=True)
            z, kls = model.encode(x, generator=posterior_rng)
            y = model.decode(z)
            terms = obj.training_terms(y, x, kls, face_ids)
            ops.ensure_finite(terms, "CNN objective")
            terms[0].backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), t["grad_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            totals += len(ids) * terms.detach().double()
        metrics = validate_epoch(model, data, cfg, obj, validation_faces)
        # Rank checkpoints by coefficient error and KL; area loss is still trained.
        score = metrics["regularized_score"]
        row = dict(epoch=epoch, learning_rate=lr, **metrics)
        row.update({f"train_{key}": v for key, v in zip(LOSS_NAMES, (totals / len(perm)).tolist())})
        scheduler.step()
        done = epoch == t["epochs"]
        history.append(row)
        state = ops.cpu_state(model)
        saves = []
        if score < best.get("score", math.inf):
            best = dict(epoch=epoch, score=score)
            saves.append("best.pt")
        if done:
            saves.append("final.pt")
        if epoch in t["periodic_epochs"]:
            saves.append(f"epoch_{epoch:03d}.pt")
        for filename in saves:
            io.save_pt(root / filename, dict(model=state, epoch=epoch, score=score, settings=cfg))
        io.save_csv(root / "history.csv", history)
        print(
            f"Epoch {epoch}/{t['epochs']}  validation score {score:.5f}  best epoch {best['epoch']}",
            flush=True,
        )


def load_selected(run, cfg, device, epoch):
    saved = io.load_pt(run / "vae" / f"epoch_{epoch:03d}.pt")
    model = BandVAE(cfg["architecture"]).to(device)
    model.load_state_dict(saved["model"])
    model.eval().requires_grad_(False)
    return model
