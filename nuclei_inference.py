import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import relabel_sequential, watershed
from skimage.measure import regionprops
from skimage.color import label2rgb


# Fixed optimal post-processing settings shared across Notebook, Batch Evaluation, and App
FIXED_SETTINGS = {
    "threshold_scale": 1.0,
    "min_size": 30,
    "peak_min_dist": 6,
    "peak_thresh": 0.25,
}

_CACHED_MODEL = None
_CACHED_DEVICE = None


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class NucleiUNet(nn.Module):
    def __init__(self, in_channels=1, base_ch=24):
        super().__init__()
        self.inc = DoubleConv(in_channels, base_ch)
        self.down1 = Down(base_ch, base_ch * 2)
        self.down2 = Down(base_ch * 2, base_ch * 4)
        self.down3 = Down(base_ch * 4, base_ch * 8)
        self.down4 = Down(base_ch * 8, base_ch * 16)
        self.up1 = Up(base_ch * 16, base_ch * 8, base_ch * 8)
        self.up2 = Up(base_ch * 8, base_ch * 4, base_ch * 4)
        self.up3 = Up(base_ch * 4, base_ch * 2, base_ch * 2)
        self.up4 = Up(base_ch * 2, base_ch, base_ch)
        self.outc = nn.Conv2d(base_ch, 2, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


def preprocess_for_unet(image):
    med = ndi.median_filter(np.asarray(image, dtype=np.float32), size=3)
    p_low = float(np.percentile(med, 1.0))
    p_high = float(np.percentile(med, 99.5))
    norm = (med - p_low) / max(p_high - p_low, 1.0)
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def postprocess_unet(fg_prob, dist_pred, sigma=0.0, threshold_scale=1.0, min_size=30, peak_min_dist=6, peak_thresh=0.25):
    work_fg = ndi.gaussian_filter(fg_prob.astype(np.float64), sigma) if sigma > 0 else fg_prob
    thresh = 0.5 * float(threshold_scale)
    fg = work_fg > thresh
    fg = ndi.binary_fill_holes(fg)

    if min_size and min_size > 0:
        cc_pre, _ = ndi.label(fg)
        areas = np.bincount(cc_pre.ravel())
        keep = areas >= int(min_size)
        keep[0] = False
        fg = keep[cc_pre]

    dist_s = ndi.gaussian_filter(dist_pred.astype(np.float64), sigma=1.0)
    coords = peak_local_max(
        dist_s,
        min_distance=int(peak_min_dist),
        threshold_abs=float(peak_thresh),
        labels=fg.astype(np.int32),
    )
    markers = np.zeros(fg.shape, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=1):
        markers[r, c] = idx

    cc, n_cc = ndi.label(fg)
    if n_cc > 0:
        has_marker = np.bincount(cc[markers > 0], minlength=n_cc + 1) > 0
        next_id = int(markers.max()) + 1
        for comp_id in range(1, n_cc + 1):
            if not has_marker[comp_id]:
                comp_mask = (cc == comp_id)
                r, c = np.unravel_index(np.argmax(dist_s * comp_mask), dist_s.shape)
                markers[r, c] = next_id
                next_id += 1

    labels = watershed(-dist_s, markers, mask=fg)
    if min_size and min_size > 0:
        areas = np.bincount(labels.ravel())
        keep = areas >= int(min_size)
        keep[0] = False
        labels = np.where(keep[labels], labels, 0)
    labels = relabel_sequential(labels)[0]
    return labels.astype(np.uint16)


def load_model(weights_path="unet_nuclei.pt", device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device)
    base_ch = ckpt.get("base_ch", 24)
    model = NucleiUNet(in_channels=1, base_ch=base_ch).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, device


def predict_raw_maps(model, device, raw_image):
    norm_img = preprocess_for_unet(raw_image)
    h, w = norm_img.shape
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    top, left = pad_h // 2, pad_w // 2
    bottom, right = pad_h - top, pad_w - left

    padded = np.pad(norm_img, ((top, bottom), (left, right)), mode="reflect")
    ten = torch.from_numpy(padded[None, None, ...]).to(device)

    with torch.no_grad():
        out = model(ten)
        fg_prob = torch.sigmoid(out[0, 0]).cpu().numpy()[top : top + h, left : left + w]
        dist_pred = torch.sigmoid(out[0, 1]).cpu().numpy()[top : top + h, left : left + w]

    return norm_img, fg_prob, dist_pred


def run_inference(model, device, raw_image, threshold_scale=1.0, min_size=30, peak_min_dist=6, peak_thresh=0.25):
    norm_img, fg_prob, dist_pred = predict_raw_maps(model, device, raw_image)
    pred_mask = postprocess_unet(
        fg_prob,
        dist_pred,
        threshold_scale=threshold_scale,
        min_size=min_size,
        peak_min_dist=peak_min_dist,
        peak_thresh=peak_thresh,
    )
    overlay_img = label2rgb(pred_mask, image=norm_img, bg_label=0, alpha=0.3)

    cells_info = []
    for prop in regionprops(pred_mask):
        y, x = prop.centroid
        cells_info.append(
            {
                "ID": int(prop.label),
                "Center_X": round(float(x), 1),
                "Center_Y": round(float(y), 1),
                "Area_px": int(prop.area),
            }
        )

    return {
        "norm_image": norm_img,
        "fg_prob": fg_prob,
        "dist_pred": dist_pred,
        "pred_mask": pred_mask,
        "overlay_image": overlay_img,
        "count": len(cells_info),
        "cells_info": cells_info,
    }


def _get_default_model():
    """Load and cache the trained NucleiUNet weights once per Python session."""
    global _CACHED_MODEL, _CACHED_DEVICE
    if _CACHED_MODEL is None:
        weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unet_nuclei.pt")
        _CACHED_MODEL, _CACHED_DEVICE = load_model(weights_path=weights_path)
    return _CACHED_MODEL, _CACHED_DEVICE


def predict(image: np.ndarray) -> np.ndarray:
    """
    Official evaluation entrypoint.
    Accepts a 2D grayscale image (e.g., uint16 TIFF with values 0-4095) and returns
    a 2D integer label mask matching the input shape:
      - 0 = background
      - 1, 2, ..., N = unique positive integer ID per detected nucleus.
    """
    img = np.asarray(image)
    if img.ndim == 3:
        img = img[..., 0] if img.shape[-1] <= 4 else img[0]
    if img.ndim != 2:
        raise ValueError(f"Expected a 2D image, got shape {img.shape}")

    model, device = _get_default_model()
    results = run_inference(
        model=model,
        device=device,
        raw_image=img,
        threshold_scale=FIXED_SETTINGS["threshold_scale"],
        min_size=FIXED_SETTINGS["min_size"],
        peak_min_dist=FIXED_SETTINGS["peak_min_dist"],
        peak_thresh=FIXED_SETTINGS["peak_thresh"],
    )
    return np.asarray(results["pred_mask"], dtype=np.int32)