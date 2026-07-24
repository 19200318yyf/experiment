"""TinyCFL 损失（递进 V0→Full）。"""
from __future__ import annotations

import torch
import torch.nn.functional as F

GAMMA1 = 0.6
GAMMA2 = 0.4
RHO = 1.5


def segregation_loss(z_com: torch.Tensor, z_ex: torch.Tensor) -> torch.Tensor:
    zc = F.normalize(z_com, dim=-1)
    ze = F.normalize(z_ex, dim=-1)
    m = zc.T @ ze / max(z_com.size(0), 1)
    return (m ** 2).sum()


def dispersion_loss(weight: torch.Tensor, rho: float = RHO) -> torch.Tensor:
    w = F.normalize(weight, dim=0)
    n = w.size(1)
    loss = weight.new_zeros(())
    for i in range(n):
        for j in range(n):
            if i != j:
                loss = loss + F.relu(rho - (1.0 - (w[:, i] * w[:, j]).sum()))
    return loss


def modality_am_loss(mod_logits: torch.Tensor, modality_labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(mod_logits, modality_labels)


def mil_loss(w_com: torch.Tensor, w_ex: torch.Tensor) -> torch.Tensor:
    wc = F.normalize(w_com, dim=1)
    we = F.normalize(w_ex, dim=1)
    sim_c = torch.softmax(wc @ wc.T, dim=-1)
    sim_e = torch.softmax(we @ we.T, dim=-1)
    return F.kl_div(sim_e.log().clamp(min=-20), sim_c, reduction="batchmean")


def compute_tinycfl_losses(out, y, modality_id, c_com, c_ex_mod, d_diff, variant, device):
    mod_labels = torch.full((y.size(0),), modality_id, dtype=torch.long, device=device)
    loss_ex = F.cross_entropy(out["logits_ex"], y)
    loss_com = F.cross_entropy(out["logits_com"], y)
    parts = {
        "loss_ex": loss_ex,
        "loss_com": loss_com,
        "loss_seg": out["z_com"].new_zeros(()),
        "loss_am_ex": out["z_com"].new_zeros(()),
        "loss_am_com": out["z_com"].new_zeros(()),
        "loss_dp": out["z_com"].new_zeros(()),
        "loss_mil": out["z_com"].new_zeros(()),
    }
    total = loss_ex + loss_com
    if variant in ("v1", "v2", "full"):
        parts["loss_seg"] = segregation_loss(out["z_com"], out["z_ex"])
        total = total + GAMMA1 * parts["loss_seg"]
    if variant in ("v2", "full"):
        parts["loss_am_ex"] = modality_am_loss(out["logits_mod_ex"], mod_labels)
        parts["loss_am_com"] = modality_am_loss(out["logits_mod_com"], mod_labels)
        parts["loss_dp"] = dispersion_loss(d_diff.net[-1].weight)
        total = total + GAMMA2 * (parts["loss_am_ex"] - parts["loss_am_com"]) + parts["loss_dp"]
    if variant == "full":
        parts["loss_mil"] = mil_loss(c_com.class_weights(), c_ex_mod.class_weights())
        total = total + parts["loss_mil"]
    parts["loss_total"] = total
    return parts


def losses_to_float(parts: dict) -> dict[str, float]:
    return {k: float(v.detach().cpu().item()) for k, v in parts.items()}


def empty_loss_dict() -> dict[str, float]:
    return {k: 0.0 for k in [
        "loss_ex", "loss_com", "loss_seg", "loss_am_ex", "loss_am_com", "loss_dp", "loss_mil", "loss_total",
    ]}
