#!/usr/bin/env python3
"""Minimal reconstructed C2 TTA helpers (missing tta_adapt_case / v2 on disk).

Arm IN_affine: optimize InstanceNorm *.weight/*.bias only.
C2: lr=1e-4, steps=100, lam_cons=0.5, ent_full + mse_aug strong.
"""
from __future__ import annotations

# Paper mapping: Stage I - Sec. 3.3.1 restricted InstanceNorm TTA helpers used by case_worker.py. Upstream file: code/stage1/tta_lib.py.
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, zoom


def freeze_for_arm(network, arm: str) -> List[torch.nn.Parameter]:
    """Enable grads on InstanceNorm affine for C2 IN_affine. Clone out of InferenceMode."""
    network.train()
    for mod in network.modules():
        for attr in ("weight", "bias"):
            w = getattr(mod, attr, None)
            if isinstance(w, torch.nn.Parameter):
                setattr(mod, attr, torch.nn.Parameter(w.detach().clone()))
    for p in network.parameters():
        p.requires_grad_(False)
    trainable: List[torch.nn.Parameter] = []
    if arm != "IN_affine":
        raise ValueError(f"unsupported arm {arm}")
    for name, mod in network.named_modules():
        if isinstance(mod, (torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d)):
            if getattr(mod, "affine", False) or (getattr(mod, "weight", None) is not None):
                if getattr(mod, "weight", None) is not None:
                    mod.weight.requires_grad_(True)
                    trainable.append(mod.weight)
                if getattr(mod, "bias", None) is not None:
                    mod.bias.requires_grad_(True)
                    trainable.append(mod.bias)
    if not trainable:
        raise RuntimeError("no InstanceNorm affine params found")
    return trainable

def entropy_loss_v2(p: torch.Tensor, mode: str = "ent_full") -> torch.Tensor:
    # p: B,C,...
    eps = 1e-8
    ent = -(p.clamp_min(eps) * (p.clamp_min(eps)).log()).sum(dim=1)
    if mode == "ent_full":
        return ent.mean()
    raise ValueError(mode)


def volume_gate_v2(pred, direct, vol_lo=0.50, vol_hi=1.50, iou_min=0.30):
    p = np.asarray(pred).astype(bool)
    d = np.asarray(direct).astype(bool)
    pv, dv = int(p.sum()), int(d.sum())
    if dv == 0:
        return False, 0.0, 0.0
    ratio = pv / max(dv, 1)
    inter = int(np.logical_and(p, d).sum())
    union = int(np.logical_or(p, d).sum())
    iou = inter / max(union, 1)
    ok = (vol_lo <= ratio <= vol_hi) and (iou >= iou_min) and (pv > 0)
    return bool(ok), float(ratio), float(iou)


def load_predictor(model_folder: Path, device: torch.device):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=True,
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_folder),
        use_folds=(0,),
        checkpoint_name="checkpoint_final.pth",
    )
    return predictor


def predict_simple(predictor, image_path: Path, out_path: Path) -> np.ndarray:
    import SimpleITK as sitk
    import tempfile
    import shutil

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="nnpred_"))
    try:
        # nnUNet expects folder of cases ending _0000.nii.gz
        case_dir = tmp / "in"
        case_dir.mkdir()
        src = Path(image_path)
        # ensure name ends with _0000.nii.gz
        dst = case_dir / (src.name if src.name.endswith("_0000.nii.gz") else "case_0000.nii.gz")
        if src.resolve() != dst.resolve():
            shutil.copy(src, dst)
        out_dir = tmp / "out"
        out_dir.mkdir()
        predictor.predict_from_files(
            [[str(dst)]],
            str(out_dir),
            save_probabilities=False,
            overwrite=True,
            num_processes_preprocessing=1,
            num_processes_segmentation_export=1,
        )
        # find output
        outs = list(out_dir.glob("*.nii.gz"))
        if not outs:
            raise RuntimeError(f"no pred written under {out_dir}")
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(outs[0])))
        sitk.WriteImage(sitk.ReadImage(str(outs[0])), str(out_path))
        return np.asarray(arr)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def preprocess_case(predictor, image_path: Path):
    """Return data_cdhw torch tensor on CPU (C,D,H,W) + properties + seg."""
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

    img, props = SimpleITKIO().read_images([str(image_path)])
    res = predictor.configuration_manager.preprocessor_class(verbose=False).run_case_npy(
        img,
        None,
        props,
        predictor.plans_manager,
        predictor.configuration_manager,
        predictor.dataset_json,
    )
    # nnU-Net versions differ: 2-tuple (data, seg) or 3-tuple (data, seg, props)
    if isinstance(res, (list, tuple)):
        if len(res) >= 2:
            data, seg = res[0], res[1]
        else:
            data, seg = res[0], None
    else:
        data, seg = res, None
    data_t = torch.from_numpy(np.asarray(data, dtype=np.float32))
    return data_t, props, seg


def roi_from_direct_mask(mask_zyx: np.ndarray, target_dhw: Tuple[int, int, int], dilate: int = 12):
    m = np.asarray(mask_zyx > 0, dtype=np.float32)
    if m.ndim == 4:
        m = m[0]
    td, th, tw = [int(x) for x in target_dhw]
    zooms = (td / m.shape[0], th / m.shape[1], tw / m.shape[2])
    m2 = zoom(m, zooms, order=0) > 0.5
    if dilate > 0:
        m2 = binary_dilation(m2, iterations=int(dilate))
    if m2.sum() < 32:
        m2[...] = True
    return m2.astype(np.uint8)


def pad_cdhw_to_patch(data_cdhw: torch.Tensor, roi: np.ndarray, patch_size):
    pd, ph, pw = [int(x) for x in patch_size]
    c, d, h, w = data_cdhw.shape
    nd, nh, nw = max(d, pd), max(h, ph), max(w, pw)
    roi_b = np.asarray(roi > 0, dtype=np.uint8)
    if (nd, nh, nw) == (d, h, w):
        return data_cdhw, roi_b, False
    out = data_cdhw.new_zeros((c, nd, nh, nw))
    out[:, :d, :h, :w] = data_cdhw
    roi2 = np.zeros((nd, nh, nw), dtype=np.uint8)
    roi2[: min(nd, roi_b.shape[0]), : min(nh, roi_b.shape[1]), : min(nw, roi_b.shape[2])] = roi_b[
        : min(nd, roi_b.shape[0]), : min(nh, roi_b.shape[1]), : min(nw, roi_b.shape[2])
    ]
    if roi2.sum() < 32:
        roi2[:d, :h, :w] = 1
    return out, roi2, True


def weak_augment_nd(x, rng, strength="strong"):
    # x: B,C,...
    out = x
    if strength == "weak":
        scale = 1.0 + float(rng.uniform(-0.05, 0.05))
        out = out * scale
        sig = float(rng.uniform(0.0, 0.05))
        if sig > 0:
            out = out + sig * torch.randn_like(out)
        return out
    gamma = float(rng.uniform(0.8, 1.2))
    amin = out
    for dim in range(2, out.ndim):
        amin = amin.amin(dim=dim, keepdim=True)
    base = out - amin + 1e-3
    out = base.pow(gamma) + amin - 1e-3
    scale = 1.0 + float(rng.uniform(-0.15, 0.15))
    out = out * scale
    out = out + float(rng.uniform(-0.1, 0.1))
    out = out + float(rng.uniform(0.05, 0.15)) * torch.randn_like(out)
    return out


def sample_patches_3d(data_cdhw, roi, patch_size, n, rng):
    c, d, h, w = data_cdhw.shape
    pd, ph, pw = [int(x) for x in patch_size]
    pd, ph, pw = min(pd, d), min(ph, h), min(pw, w)
    coords = np.argwhere(roi > 0)
    patches = []
    for _ in range(n):
        if coords.size == 0:
            z = int(rng.integers(0, max(d - pd, 0) + 1))
            y = int(rng.integers(0, max(h - ph, 0) + 1))
            x = int(rng.integers(0, max(w - pw, 0) + 1))
        else:
            zc, yc, xc = coords[rng.integers(0, len(coords))]
            z = int(np.clip(zc - pd // 2, 0, d - pd))
            y = int(np.clip(yc - ph // 2, 0, h - ph))
            x = int(np.clip(xc - pw // 2, 0, w - pw))
        patches.append(data_cdhw[:, z : z + pd, y : y + ph, x : x + pw].contiguous())
    return torch.stack(patches, dim=0)


def sample_patches_2d(data_cdhw, roi, patch_hw, n, rng):
    c, d, h, w = data_cdhw.shape
    ph, pw = [int(x) for x in patch_hw[-2:]]
    if h < ph or w < pw:
        nh, nw = max(h, ph), max(w, pw)
        out = data_cdhw.new_zeros((c, d, nh, nw))
        out[:, :, :h, :w] = data_cdhw
        data_cdhw = out
        roi2 = np.zeros((d, nh, nw), dtype=np.uint8)
        roi2[:, : min(h, roi.shape[1]), : min(w, roi.shape[2])] = roi[:, : min(h, roi.shape[1]), : min(w, roi.shape[2])]
        roi = roi2
        c, d, h, w = data_cdhw.shape
    coords = np.argwhere(np.asarray(roi) > 0)
    patches = []
    for _ in range(n):
        if coords.size == 0:
            z = int(rng.integers(0, d))
            y = int(rng.integers(0, h - ph + 1))
            x = int(rng.integers(0, w - pw + 1))
        else:
            zc, yc, xc = coords[rng.integers(0, len(coords))]
            z = int(zc)
            y = int(np.clip(yc - ph // 2, 0, h - ph))
            x = int(np.clip(xc - pw // 2, 0, w - pw))
        patches.append(data_cdhw[:, z, y : y + ph, x : x + pw].contiguous())
    return torch.stack(patches, dim=0)

def adapt_v2(
    network,
    data_cdhw,
    roi,
    *,
    arm,
    lr,
    steps,
    lam_cons,
    loss_mode="ent_full",
    cons_mode="mse_aug",
    aug_strength="strong",
    device,
    seed,
    patch_size,
):
    trainable = freeze_for_arm(network, arm)
    opt = torch.optim.Adam(trainable, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)

    def fwd(net, x):
        lo = net(x)
        return lo[0] if isinstance(lo, (list, tuple)) else lo

    network.train()
    for m in network.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)):
            m.eval()
    history = []
    for t in range(steps):
        x = sample_patches_3d(data_cdhw, roi, patch_size, 2, rng).to(device)
        logits = fwd(network, x)
        p = torch.softmax(logits, dim=1)
        l_ent = entropy_loss_v2(p, mode=loss_mode)
        if cons_mode != "mse_aug":
            raise ValueError(cons_mode)
        x_aug = weak_augment_nd(x, rng, strength=aug_strength)
        p_aug = torch.softmax(fwd(network, x_aug), dim=1)
        l_cons = F.mse_loss(p, p_aug)
        loss = l_ent + lam_cons * l_cons
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append(
            {
                "step": t + 1,
                "loss": float(loss.detach().cpu()),
                "ent": float(l_ent.detach().cpu()),
                "cons": float(l_cons.detach().cpu()),
            }
        )
    network.eval()
    return {"history": history, "n_trainable": len(trainable)}


def adapt_v2_2d(network, data_cdhw, roi, *, arm, lr, steps, lam_cons, device, seed, patch_hw):
    # Escape InferenceMode left by nnUNet predict
    with torch.inference_mode(False), torch.set_grad_enabled(True):
        trainable = freeze_for_arm(network, arm)
        opt = torch.optim.Adam(trainable, lr=lr, weight_decay=0.0)
        rng = np.random.default_rng(seed)

        def fwd(net, x):
            lo = net(x)
            return lo[0] if isinstance(lo, (list, tuple)) else lo

        network.train()
        for m in network.modules():
            if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)):
                m.eval()
        history = []
        for tstep in range(steps):
            x = sample_patches_2d(data_cdhw, roi, patch_hw, 8, rng).to(device)
            # ensure exact patch HW
            ph, pw = [int(v) for v in patch_hw[-2:]]
            if x.shape[-2] != ph or x.shape[-1] != pw:
                x = torch.nn.functional.pad(x, (0, max(0, pw - x.shape[-1]), 0, max(0, ph - x.shape[-2])))[:, :, :ph, :pw]
            logits = fwd(network, x)
            p = torch.softmax(logits, dim=1)
            l_ent = entropy_loss_v2(p, mode="ent_full")
            x_aug = weak_augment_nd(x, rng, strength="strong")
            p_aug = torch.softmax(fwd(network, x_aug), dim=1)
            l_cons = F.mse_loss(p, p_aug)
            loss = l_ent + lam_cons * l_cons
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append(
                {
                    "step": tstep + 1,
                    "loss": float(loss.detach().cpu()),
                    "ent": float(l_ent.detach().cpu()),
                    "cons": float(l_cons.detach().cpu()),
                }
            )
        network.eval()
        return {"history": history, "n_trainable": len(trainable)}

