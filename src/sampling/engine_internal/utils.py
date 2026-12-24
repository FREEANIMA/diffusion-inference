from src.core import error_report

# ============================================================================= #
# mask

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

def mask_generation(mask_arr, latent, thr=0.1, dilate=1, soft=False):
    if isinstance(mask_arr, np.ndarray):
        m = torch.from_numpy(mask_arr).float()
    else:
        m = mask_arr.float()

    if m.max() > 1.0:
        m = m / 255.0

    if m.ndim == 2:
        m = m[None, None]
    elif m.ndim == 3:
        m = m[None]

    m = m.to(latent.device, latent.dtype)

    m_lat = F.adaptive_avg_pool2d(m, output_size=latent.shape[-2:])

    if soft:
        # 부드러운 마스크: 경계가 자연스럽게 섞임
        return m_lat.clamp(0.0, 1.0)

    m_bin = (m_lat > thr).float()          # 조금만 걸쳐도 포함
    if dilate > 0:
        k = 2 * dilate + 1
        m_bin = F.max_pool2d(m_bin, k, stride=1, padding=dilate)
    return m_bin

# ============================================================================= #
# img resize

import cv2
import numpy as np

def arr_resize(arr, allowable_size, patch_size, compression_ratio, upscale=False) -> tuple[np.ndarray, int, int]:
    unit = patch_size * compression_ratio
    H, W = arr.shape[:2]
    long_side = max(H, W)

    def round_to_unit(x):
        return max(int(round(x / unit) * unit), unit)

    if long_side > allowable_size or upscale:
        scale = allowable_size / long_side
        if H >= W:
            new_H, new_W = round_to_unit(allowable_size), round_to_unit(W * scale)
        else:
            new_H, new_W = round_to_unit(H * scale), round_to_unit(allowable_size)
    else:
        new_H, new_W = round_to_unit(H), round_to_unit(W)

    if (new_W, new_H) != (W, H):
        interp = cv2.INTER_AREA if new_W * new_H < W * H else cv2.INTER_CUBIC
        arr = cv2.resize(arr, (new_W, new_H), interpolation=interp)

    return np.ascontiguousarray(arr), new_H, new_W

# ============================================================================= #
# img upscale

def upscale_to(img, target=1024):
    H, W = img.shape[:2]
    scale = target / max(H, W)
    if scale <= 1:
        return img
    return cv2.resize(img, (round(W * scale), round(H * scale)), interpolation=cv2.INTER_CUBIC)

# ============================================================================= #
# img -> bytes

def img_to_bytes(img, ext=".png"):
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"encode failed: ext={ext}")
    return buf.tobytes()

# ============================================================================= #
# img merge delicated detail

from PIL import Image, ImageFilter

def merge_img(origin_img: Image.Image, crop_img: Image.Image, box, mask: Image.Image, feather: int = 8) -> Image.Image:
    x, y, w, h = box
    crop_img = crop_img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)

    m = mask.convert("L").crop((x, y, x + w, y + h))   # mask는 원본 크기 마스크
    if feather:
        m = m.filter(ImageFilter.GaussianBlur(feather))

    out = origin_img.convert("RGB").copy()
    out.paste(crop_img, (x, y), m)
    return out


# ============================================================================= #
# save

import os
import json
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

def _get_font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()

def annotate_frame(img: Image.Image, text: str) -> Image.Image:
    """원본 해상도는 유지하고, 위에 주석 띠를 붙인다."""
    img = img.convert("RGB")
    W, H = img.size
    font_size = max(14, W // 40)
    pad = font_size // 2
    band_h = font_size + pad * 2

    canvas = Image.new("RGB", (W, H + band_h), (0, 0, 0))
    canvas.paste(img, (0, band_h))

    draw = ImageDraw.Draw(canvas)
    draw.text((pad, pad), text, fill=(255, 255, 255), font=_get_font(font_size))
    return canvas


def save_video(path, frames, fps=16, sigmas=None):
    root, ext = os.path.splitext(path)
    tmp = f"{root}.tmp{ext}"
    try:
        n = len(frames)
        with imageio.get_writer(tmp, fps=fps, codec="libx264", quality=8) as w:
            for i, f in enumerate(frames):
                if sigmas is not None and i < len(sigmas):
                    f = annotate_frame(f, f"step {i + 1}/{n}  sigma={float(sigmas[i]):.4f}")
                w.append_data(np.asarray(f.convert("RGB")))
        os.replace(tmp, path)

        print(f"video : {path}")
    except Exception as e:
        error_report(e, "save_video")
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def save_img(path, img, format="PNG"):
    root, ext = os.path.splitext(path)
    tmp = f"{root}.tmp{ext}"
    try:
        img.save(tmp, format=format)
        os.replace(tmp, path)

        print(f"img : {path}")
    except Exception as e:
        error_report(e, "save_img")
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def save_json(path, data):
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=True, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

# ============================================================================= #
# attn 확인용

def save_attention_plot(layer_stats_steps, save_path):
    if not layer_stats_steps:
        return

    names = {
        "txt_img": "Text → Image",
        "img_txt": "Image → Text",
        "img_img": "Image → Image",
    }

    layers = sorted(layer_stats_steps[0].keys())
    values = {key: [] for key in names}

    for step_stats in layer_stats_steps:
        for key in names:
            step_values = []

            for layer in layers:
                stats = step_stats.get(layer)
                attn = stats.get("attn") if stats else None

                if attn is None:
                    step_values.append(float("nan"))
                    continue

                value = attn[key].float().mean().item()
                step_values.append(value)

            values[key].append(step_values)

    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    steps = range(len(layer_stats_steps))

    for ax, (key, name) in zip(axes, names.items()):
        data = torch.tensor(values[key], dtype=torch.float32)

        for i, layer in enumerate(layers):
            ax.plot(
                steps,
                data[:, i],
                label=f"Layer {layer}"
            )

        ax.set_title(name)
        ax.set_ylabel("Attention")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=4, fontsize=8)

    axes[-1].set_xlabel("Sampling Step")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def save_attention_json(layer_stats_steps, save_path):
    if not layer_stats_steps:
        return

    data = {
        "steps": []
    }

    for step, step_stats in enumerate(layer_stats_steps):
        step_data = {
            "step": step,
            "layers": {}
        }

        for layer, stats in step_stats.items():
            attn = stats.get("attn") if stats else None

            if attn is None:
                continue

            step_data["layers"][str(layer)] = {
                key: float(value.float().mean().item())
                for key, value in attn.items()
            }

        data["steps"].append(step_data)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# ============================================================================= #
# txt2img_inpput 저장

import json
import dataclasses

def to_jsonable(obj):
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    elif hasattr(obj, "__dict__"):
        obj = vars(obj)
    return obj