import gc
import io
import os
import re
import html
import time
import zlib
import base64
import hashlib
from datetime import datetime, timedelta, timezone
import numpy as np
import cv2
from PIL import Image, ImageChops, ImageEnhance, ImageOps, UnidentifiedImageError

import torch
import torch.nn as nn
from torchvision import models, transforms

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

# Düşük RAM'li ücretsiz sunucularda bellek ve thread şişmesini önle
torch.set_num_threads(1)
cv2.setNumThreads(1)

# Render 512 MB Free planı için üst çözünürlük ve dosya boyutu sınırları
Image.MAX_IMAGE_PIXELS = 40_000_000
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
ELA_MAX_SIDE = 1600
WORK_MAX_SIDE = 1024
MAX_META_SCAN_BYTES = 600_000


def get_peak_ram_mb() -> float:
    """Linux üzerinde sürecin ulaştığı tepe RAM kullanımını MB olarak döner."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return -1.0


app = FastAPI(title="TracaLens API v4.0 (Calibrated AI + Low-RAM Forensics + PDF Inspection)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------
# 1. MODEL YÜKLEME
# ---------------------------------------------------------
def build_ela_effnet():
    """tracalens_model_ela.pth için (classifier.1.1.* yapısı)"""
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(m.classifier[1].in_features, 1),
    )
    return m


def build_ai_effnet():
    """tracalens_model_ai.pth için (classifier.1.* yapısı)"""
    m = models.efficientnet_b0(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(m.classifier[1].in_features, 1),
    )
    return m


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Motor 1: ELA + Manipülasyon / Montaj Modeli (Au=0, Tp=1, quality=90)
ELA_MODEL_PATH = os.path.join(BASE_DIR, "tracalens_model_ela.pth")
ela_model = build_ela_effnet().to(device)
ela_model.load_state_dict(torch.load(ELA_MODEL_PATH, map_location=device))
ela_model.eval()
print(f"✅ ELA modeli yüklendi: tracalens_model_ela.pth (device={device})")

# Motor 2: AI-Generated Modeli
AI_MODEL_PATH = os.path.join(BASE_DIR, "tracalens_model_ai.pth")
ai_model = None
if os.path.exists(AI_MODEL_PATH):
    try:
        ai_model = build_ai_effnet().to(device)
        ai_model.load_state_dict(torch.load(AI_MODEL_PATH, map_location=device))
        ai_model.eval()
        print("✅ AI-Generated modeli yüklendi: tracalens_model_ai.pth")
    except Exception as exc:
        ai_model = None
        print(f"❌ tracalens_model_ai.pth yüklenirken hata oluştu: {exc}")
else:
    print("⚠️ tracalens_model_ai.pth bulunamadı, sadece ELA + FFT Hibrit analiz çalışacak.")

gc.collect()
print(f"ℹ️ Başlangıç tepe RAM: {get_peak_ram_mb():.1f} MB")

img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------
# 2. GÖRSEL ANALİZ YARDIMCI FONKSİYONLARI
# ---------------------------------------------------------
def resize_keep_aspect(image: Image.Image, max_side: int = 1024) -> Image.Image:
    w, h = image.size
    if max(w, h) <= max_side:
        return image
    scale = max_side / max(w, h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def extract_metadata_bytes(raw_bytes: bytes) -> bytes:
    """
    Sıkıştırılmış piksel akışını atlayıp yalnızca gerçek meta veri bloklarını
    (JPEG APP/COM, PNG tEXt/iTXt/zTXt/eXIf/caBX, WebP EXIF/XMP) küçük harfli olarak döner.
    """
    chunks: list[bytes] = []
    total = 0
    n = len(raw_bytes)

    def _push(data: bytes):
        nonlocal total
        if not data or total >= MAX_META_SCAN_BYTES:
            return
        slice_len = min(len(data), MAX_META_SCAN_BYTES - total)
        chunks.append(data[:slice_len])
        total += slice_len

    # JPEG
    if n >= 4 and raw_bytes[:2] == b"\xff\xd8":
        i = 2
        while i + 4 <= n and total < MAX_META_SCAN_BYTES:
            if raw_bytes[i] != 0xFF:
                break
            marker = raw_bytes[i + 1]
            if marker == 0xFF:
                i += 1
                continue
            if marker in (0xD9, 0xDA):
                break
            if marker == 0x01 or (0xD0 <= marker <= 0xD7):
                i += 2
                continue
            seg_len = int.from_bytes(raw_bytes[i + 2 : i + 4], "big")
            if seg_len < 2 or i + 2 + seg_len > n:
                break
            if (0xE0 <= marker <= 0xEF) or marker == 0xFE:
                payload = raw_bytes[i + 4 : i + 2 + seg_len]
                if len(payload) <= 400_000:
                    _push(payload)
            i += 2 + seg_len
        return b"\n".join(chunks).lower()

    # PNG
    if n >= 8 and raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        i = 8
        while i + 8 <= n and total < MAX_META_SCAN_BYTES:
            clen = int.from_bytes(raw_bytes[i : i + 4], "big")
            ctype = raw_bytes[i + 4 : i + 8]
            dstart = i + 8
            dend = dstart + clen
            if dend + 4 > n:
                break
            if ctype in (b"tEXt", b"iTXt", b"eXIf", b"caBX"):
                if clen <= 400_000:
                    _push(raw_bytes[dstart:dend])
            elif ctype == b"zTXt" and clen <= 65_536:
                raw_chunk = raw_bytes[dstart:dend]
                nul = raw_chunk.find(b"\x00")
                if nul != -1 and nul + 2 < len(raw_chunk):
                    _push(raw_chunk[:nul])
                    try:
                        decompressed = zlib.decompress(raw_chunk[nul + 2 :])
                        _push(decompressed[:65_536])
                    except Exception:
                        pass
            if ctype == b"IEND":
                break
            i = dend + 4
        return b"\n".join(chunks).lower()

    # WebP (RIFF)
    if n >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        i = 12
        while i + 8 <= n and total < MAX_META_SCAN_BYTES:
            fourcc = raw_bytes[i : i + 4]
            clen = int.from_bytes(raw_bytes[i + 4 : i + 8], "little")
            dend = i + 8 + clen
            if dend > n:
                break
            if fourcc in (b"EXIF", b"XMP ") and clen <= 400_000:
                _push(raw_bytes[i + 8 : dend])
            i = dend + (clen & 1)
        return b"\n".join(chunks).lower()

    return raw_bytes[:100_000].lower()


def find_suspicious_ela_regions(ela_gray_small: np.ndarray, has_local_hotspot: bool) -> list[dict]:
    """512 px ELA gri haritasından yüksek enerjili şüpheli bölgeleri normalize kutu olarak döner."""
    if not has_local_hotspot:
        return []
    gh, gw = ela_gray_small.shape
    if gh < 16 or gw < 16:
        return []

    blur = cv2.GaussianBlur(ela_gray_small, (11, 11), 0)
    med = float(np.median(blur))
    mad = float(np.median(np.abs(blur - med))) * 1.4826
    std = float(blur.std())
    thr = min(210.0, max(75.0, med + 2.8 * max(std * 0.8, mad, 6.0)))

    mask = (blur >= thr).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_area = float(gh * gw)
    regions = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area_ratio = (bw * bh) / total_area
        if area_ratio < 0.004 or area_ratio > 0.65:
            continue
        patch = blur[y : y + bh, x : x + bw]
        intensity = float(np.clip(np.percentile(patch, 95) / 255.0, 0.0, 1.0))
        regions.append({
            "x": round(x / gw, 4),
            "y": round(y / gh, 4),
            "w": round(bw / gw, 4),
            "h": round(bh / gh, 4),
            "intensity": round(intensity, 3),
            "type": "ela_hotspot",
            "label": "Farklı Sıkıştırma Bölgesi",
        })

    del blur, mask
    regions.sort(key=lambda r: r["intensity"], reverse=True)
    return regions[:5]


def compute_ela_and_spatial(
    image: Image.Image,
    quality: int = 90,
) -> tuple[Image.Image, dict, int, list[dict]]:
    """
    Eğitimdeki (quality=90, max_diff ölçekleme) ELA dönüşümünü yapar,
    tam boyutlu NumPy dizisi açmadan uzamsal metrikleri ve şüpheli bölgeleri çıkarır.
    """
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as resaved_raw:
        resaved = resaved_raw.convert("RGB")
    buf.close()

    raw_diff = ImageChops.difference(image, resaved)
    resaved.close()
    del resaved

    extrema = raw_diff.getextrema()
    max_diff = max([ex[1] for ex in extrema]) or 1
    scale = 255.0 / max_diff

    raw_diff_small = resize_keep_aspect(raw_diff, max_side=512)
    raw_small_arr = np.array(raw_diff_small, dtype=np.uint8)
    if raw_diff_small is not raw_diff:
        raw_diff_small.close()
    del raw_diff_small
    raw_gray = cv2.cvtColor(raw_small_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    raw_mean = float(raw_gray.mean())
    raw_p99 = float(np.percentile(raw_gray, 99))
    del raw_small_arr, raw_gray

    ela_img = ImageEnhance.Brightness(raw_diff).enhance(scale)
    raw_diff.close()
    del raw_diff

    ela_small = resize_keep_aspect(ela_img, max_side=512)
    ela_arr = np.array(ela_small, dtype=np.float32)
    if ela_small is not ela_img:
        ela_small.close()
    del ela_small
    ela_gray = cv2.cvtColor(ela_arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

    ela_mean = float(ela_arr.mean())
    ela_std = float(ela_arr.std())
    ela_p99 = float(np.percentile(ela_gray, 99))

    gh, gw = ela_gray.shape
    bh, bw = max(1, gh // 8), max(1, gw // 8)
    block_means = []
    for r in range(8):
        for c in range(8):
            r0, r1 = r * bh, (r + 1) * bh if r < 7 else gh
            c0, c1 = c * bw, (c + 1) * bw if c < 7 else gw
            patch = ela_gray[r0:r1, c0:c1]
            if patch.size > 0:
                block_means.append(float(patch.mean()))

    block_arr = np.array(block_means, dtype=np.float32)
    block_median = float(np.median(block_arr))
    block_p95 = float(np.percentile(block_arr, 95))
    block_max = float(block_arr.max())
    block_spread = float(block_p95 / (block_median + 1e-3))

    has_local_hotspot = (
        ela_p99 >= 95.0 and block_p95 >= 28.0 and block_spread >= 3.5
    )
    is_uniform_ela = (
        ela_mean < 24.0 and ela_std < 20.0 and not has_local_hotspot
    )

    ela_regions = find_suspicious_ela_regions(ela_gray, has_local_hotspot)
    del ela_arr, ela_gray

    spatial = {
        "ela_mean": ela_mean,
        "ela_std": ela_std,
        "ela_p99": ela_p99,
        "raw_mean": raw_mean,
        "raw_p99": raw_p99,
        "block_median": block_median,
        "block_p95": block_p95,
        "block_max": block_max,
        "block_spread": block_spread,
        "has_local_hotspot": has_local_hotspot,
        "is_uniform_ela": is_uniform_ela,
    }
    return ela_img, spatial, int(max_diff), ela_regions


def detect_copy_move(image: Image.Image) -> tuple[bool, int, list[dict]]:
    """
    Düşük RAM'li ORB eşleşmesi ve yer değiştirme vektörü kümeleme ile
    kopyala-yapıştır (klonlama) izlerini arar.
    """
    small = resize_keep_aspect(image, max_side=512)
    w, h = small.size
    arr = np.array(small)
    if small is not image:
        small.close()
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    del arr

    orb = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8, fastThreshold=20)
    kp, des = orb.detectAndCompute(gray, None)
    del gray

    if des is None or len(kp) < 25:
        return False, 0, []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    k = min(6, len(des))
    raw_matches = bf.knnMatch(des, des, k=k)

    min_spatial = max(28.0, 0.07 * max(w, h))
    pairs = []
    for m_list in raw_matches:
        for m in m_list:
            if m.queryIdx >= m.trainIdx or m.distance > 22:
                continue
            p1 = kp[m.queryIdx].pt
            p2 = kp[m.trainIdx].pt
            dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            if dist < min_spatial:
                continue
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            if dx < 0 or (dx == 0 and dy < 0):
                p1, p2 = p2, p1
                dx, dy = -dx, -dy
            pairs.append((p1, p2, dx, dy))

    del raw_matches, des

    if len(pairs) < 10:
        return False, 0, []

    buckets: dict[tuple[int, int], list[tuple[tuple[float, float], tuple[float, float]]]] = {}
    for p1, p2, dx, dy in pairs:
        key = (int(round(dx / 10.0)), int(round(dy / 10.0)))
        buckets.setdefault(key, []).append((p1, p2))

    best_cluster: list[tuple[tuple[float, float], tuple[float, float]]] = []
    best_key = None
    for (bx, by) in buckets:
        merged = []
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                merged.extend(buckets.get((bx + ox, by + oy), []))
        if len(merged) > len(best_cluster):
            best_cluster = merged
            best_key = (bx, by)

    if len(best_cluster) < 12 or best_key is None:
        return False, len(best_cluster), []

    pts1 = np.array([p[0] for p in best_cluster], dtype=np.float32)
    pts2 = np.array([p[1] for p in best_cluster], dtype=np.float32)
    spread1 = float(max(pts1[:, 0].max() - pts1[:, 0].min(), pts1[:, 1].max() - pts1[:, 1].min()))
    spread2 = float(max(pts2[:, 0].max() - pts2[:, 0].min(), pts2[:, 1].max() - pts2[:, 1].min()))
    if spread1 < 18.0 or spread2 < 18.0:
        return False, len(best_cluster), []

    distinct_strong = 0
    used_keys: set[tuple[int, int]] = set()
    for key in sorted(buckets.keys(), key=lambda k_: len(buckets[k_]), reverse=True):
        if any(abs(key[0] - uk[0]) <= 2 and abs(key[1] - uk[1]) <= 2 for uk in used_keys):
            continue
        if len(buckets[key]) >= 6:
            distinct_strong += 1
            used_keys.add(key)
    if distinct_strong >= 4:
        return False, len(best_cluster), []

    pad = 12.0

    def _box(pts: np.ndarray, label: str) -> dict:
        x0 = max(0.0, float(pts[:, 0].min()) - pad)
        y0 = max(0.0, float(pts[:, 1].min()) - pad)
        x1 = min(float(w), float(pts[:, 0].max()) + pad)
        y1 = min(float(h), float(pts[:, 1].max()) + pad)
        nx = round(x0 / w, 4)
        ny = round(y0 / h, 4)
        nw = round(min(1.0 - nx, max(0.02, (x1 - x0) / w)), 4)
        nh = round(min(1.0 - ny, max(0.02, (y1 - y0) / h)), 4)
        return {
            "x": nx,
            "y": ny,
            "w": nw,
            "h": nh,
            "intensity": round(min(1.0, len(best_cluster) / 25.0), 3),
            "type": "copy_move",
            "label": label,
        }

    return True, int(len(best_cluster)), [
        _box(pts1, "Klon / Benzer Bölge 1"),
        _box(pts2, "Klon / Benzer Bölge 2"),
    ]


def detect_social_media_hint(image: Image.Image, raw_bytes: bytes, filename: str) -> bool:
    name = (filename or "").lower()
    if any(k in name for k in ["whatsapp", "wa0", "insta", "ig_", "fb_img", "telegram"]):
        return True
    exif = image.getexif()
    w, h = image.size
    if len(exif) == 0 and max(w, h) <= 1600 and len(raw_bytes) < 500_000:
        return True
    return False


def detect_screenshot_hint(filename: str, exif_software: str) -> bool:
    name = (filename or "").lower()
    if any(k in name for k in ["screenshot", "ekran", "scr_", "screen_shot", "ekrangoruntusu"]):
        return True
    if "screenshot" in (exif_software or "").lower():
        return True
    return False


def detect_camera_exif(image: Image.Image) -> tuple[bool, str]:
    """Gerçek telefon/kamera EXIF etiketlerini (Make, Model, ExposureTime vb.) kontrol eder."""
    try:
        exif = image.getexif()
    except Exception:
        return False, ""

    if not exif:
        return False, ""

    make_raw = exif.get(271)
    model_raw = exif.get(272)
    make = str(make_raw).strip(" \x00") if make_raw else ""
    model = str(model_raw).strip(" \x00") if model_raw else ""

    ai_keywords = [
        "google ai", "gemini", "imagen", "openai", "chatgpt", "sora",
        "midjourney", "dall-e", "firefly", "stable diffusion", "ai generated",
        "flux", "ideogram", "leonardo", "grok", "meta ai",
    ]
    combined = f"{make} {model}".strip()
    if any(kw in combined.lower() for kw in ai_keywords):
        return False, ""

    camera_param_count = 0
    try:
        sub_ifd = exif.get_ifd(0x8769) or {}
        for tag in (33434, 33437, 34855, 37386):
            if tag in sub_ifd:
                camera_param_count += 1
    except Exception:
        pass

    has_make_or_model = bool(make or model)
    if (has_make_or_model and camera_param_count >= 1) or (make and model) or (camera_param_count >= 2):
        label = combined if combined else "EXIF pozlama/lens verisi"
        return True, label

    return False, ""


# Lightroom bilinçli olarak Photoshop'tan önce kontrol edilir (renk ayarı != montaj)
EDITING_SOFTWARE_SIGNATURES: list[tuple[bytes, str, str]] = [
    (b"adobe photoshop lightroom", "Adobe Lightroom", "color"),
    (b"lightroom", "Adobe Lightroom", "color"),
    (b"adobe photoshop", "Adobe Photoshop", "editor"),
    (b"adobe illustrator", "Adobe Illustrator", "editor"),
    (b"canva", "Canva", "editor"),
    (b"picsart", "PicsArt", "editor"),
    (b"photopea", "Photopea", "editor"),
    (b"gimp", "GIMP", "editor"),
    (b"paint.net", "Paint.NET", "editor"),
    (b"coreldraw", "CorelDRAW", "editor"),
    (b"pixelmator", "Pixelmator", "editor"),
    (b"affinity photo", "Affinity Photo", "editor"),
    (b"pixlr", "Pixlr", "editor"),
    (b"befunky", "BeFunky", "editor"),
    (b"fotor", "Fotor", "editor"),
    (b"phonto", "Phonto", "editor"),
    (b"inshot", "InShot", "editor"),
    (b"microsoft paint", "Microsoft Paint", "editor"),
    (b"paint 3d", "Paint 3D", "editor"),
    (b"faceapp", "FaceApp", "retouch"),
    (b"facetune", "Facetune", "retouch"),
    (b"airbrush", "AirBrush", "retouch"),
    (b"meitu", "Meitu", "retouch"),
    (b"remini", "Remini", "retouch"),
    (b"snapseed", "Snapseed", "retouch"),
    (b"b612", "B612", "retouch"),
    (b"vsco", "VSCO", "color"),
    (b"polarr", "Polarr", "color"),
    (b"afterlight", "Afterlight", "color"),
]


def _match_sig_bytes(token: bytes, haystack: bytes) -> bool:
    if len(token) <= 6 and token.isalpha():
        return re.search(rb"(?<![a-z0-9])" + re.escape(token) + rb"(?![a-z0-9])", haystack) is not None
    return token in haystack


def check_editing_software_signature(
    meta_bytes: bytes,
    image: Image.Image,
) -> tuple[bool, str, str, str]:
    """EXIF Software / ProcessingSoftware ve gerçek meta veri bloklarında düzenleyici izi arar."""
    exif_software_raw = ""
    try:
        exif = image.getexif()
        sw_candidates = [exif.get(305), exif.get(11)]
        cleaned = [str(v).strip(" \x00") for v in sw_candidates if v]
        if cleaned:
            exif_software_raw = " / ".join(cleaned)[:80]
            low_sw = exif_software_raw.lower().encode("utf-8", errors="ignore")
            for sig, label, cat in EDITING_SOFTWARE_SIGNATURES:
                if _match_sig_bytes(sig, low_sw):
                    return True, label, cat, exif_software_raw
            if b"photoshop" in low_sw:
                return True, "Adobe Photoshop", "editor", exif_software_raw
    except Exception:
        pass

    for sig, label, cat in EDITING_SOFTWARE_SIGNATURES:
        if _match_sig_bytes(sig, meta_bytes):
            return True, label, cat, exif_software_raw

    return False, "", "", exif_software_raw


def check_ai_metadata_signature(meta_bytes: bytes, image: Image.Image = None) -> tuple[bool, str]:
    """Gerçek meta veri blokları ve (varsa) EXIF içinde yapay zekâ dijital imzalarını tarar."""
    signatures = {
        b"c2pa": "C2PA Dijital İçerik Kimliği",
        b"synthid": "Google SynthID / Imagen İzleri",
        b"made with google ai": "Google AI Üretimi",
        b"trainedalgorithmicmedia": "IPTC AI-Üretimi Etiketi",
        b"openai": "OpenAI / ChatGPT Üretimi",
        b"chatgpt": "ChatGPT Görsel Üretimi",
        b"sora": "OpenAI Sora Üretimi",
        b"midjourney": "Midjourney",
        b"dall-e": "DALL-E",
        b"dalle": "DALL-E",
        b"stable diffusion": "Stable Diffusion",
        b"automatic1111": "Stable Diffusion (A1111)",
        b"comfyui": "ComfyUI / Diffusion",
        b"firefly": "Adobe Firefly",
        b"flux ai": "Flux AI",
        b"flux.1": "Flux AI",
        b"gemini": "Google Gemini AI Üretimi",
        b"imagen": "Google Imagen AI Üretimi",
        b"ideogram": "Ideogram AI",
        b"leonardo.ai": "Leonardo AI",
        b"grok": "xAI Grok Görsel Üretimi",
        b"meta ai": "Meta AI Üretimi",
        b"imagine with meta": "Meta AI Üretimi",
        b"copilot": "Microsoft Copilot / Designer",
        b"bing image creator": "Bing Image Creator",
    }
    for sig, label in signatures.items():
        if sig in meta_bytes:
            return True, label

    if b"jumb" in meta_bytes and any(tok in meta_bytes for tok in (b"c2pa", b"c2ma", b"c2cl", b"iptc")):
        return True, "JUMBF/C2PA Meta Verisi"

    if image is not None:
        exif_keywords = [
            "google ai", "gemini", "imagen", "openai", "chatgpt", "sora",
            "midjourney", "dall-e", "firefly", "stable diffusion", "ai generated",
            "ideogram", "leonardo", "grok", "meta ai", "copilot",
        ]
        try:
            exif = image.getexif()
            values_to_scan = list(exif.values())
            try:
                sub_ifd = exif.get_ifd(0x8769) or {}
                values_to_scan.extend(sub_ifd.values())
            except Exception:
                pass

            for tag_val in values_to_scan:
                if isinstance(tag_val, (str, bytes)):
                    low = tag_val.decode("utf-8", errors="ignore").lower() if isinstance(tag_val, bytes) else tag_val.lower()
                    for kw in exif_keywords:
                        if kw in low:
                            return True, f"EXIF ({kw})"
        except Exception:
            pass

    return False, ""


def compute_fft_ai_score(image: Image.Image) -> float:
    """
    En-boy oranını bozmadan merkezden 512x512 kırparak FFT, Laplacian ve gürültü ölçer.
    Sosyal medya / Telegram sıkıştırmasından geçmiş görsellerde sıfırda kilitlenmemesi için
    kademeli (sürekli) puanlama kullanır.
    """
    w, h = image.size
    short_side = min(w, h)
    if short_side > 512:
        scale = 512.0 / short_side
        resized = image.resize(
            (max(512, int(w * scale)), max(512, int(h * scale))),
            Image.Resampling.LANCZOS,
        )
    else:
        resized = image.resize((512, 512), Image.Resampling.LANCZOS)

    rw, rh = resized.size
    left = (rw - 512) // 2
    top = (rh - 512) // 2
    cropped = resized.crop((left, top, left + 512, top + 512))
    resized.close()

    img_np = np.array(cropped)
    cropped.close()
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    del img_np

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))

    mh, mw = magnitude.shape
    cy, cx = mh // 2, mw // 2
    y, x = np.ogrid[:mh, :mw]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    low_freq = magnitude[dist < 40].mean()
    high_freq = magnitude[dist > 140].mean()
    ratio = float(high_freq / (low_freq + 1e-6))

    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    noise_std = float(np.std(gray - blur))
    del f, fshift, magnitude, blur, gray

    ratio_score = float(np.clip((0.64 - ratio) / 0.16, 0.0, 1.0)) * 0.35
    lap_score = float(np.clip((260.0 - lap_var) / 180.0, 0.0, 1.0)) * 0.25
    noise_score = float(np.clip((5.2 - noise_std) / 3.0, 0.0, 1.0)) * 0.40

    score = ratio_score + lap_score + noise_score

    print(
        f"[DEBUG FFT] ratio={ratio:.3f} (s={ratio_score:.2f}) | "
        f"lap_var={lap_var:.1f} (s={lap_score:.2f}) | "
        f"noise_std={noise_std:.2f} (s={noise_score:.2f}) | fft_score={score:.2f}"
    )
    return float(np.clip(score, 0.0, 1.0))


def generate_ela_heatmap_base64(ela_pil: Image.Image, max_side: int = 600) -> str:
    ela_vis = resize_keep_aspect(ela_pil, max_side=max_side)
    ela_np = np.array(ela_vis)
    if ela_vis is not ela_pil:
        ela_vis.close()
    del ela_vis
    gray = cv2.cvtColor(ela_np, cv2.COLOR_RGB2GRAY)
    del ela_np
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    _, buffer = cv2.imencode(".jpg", heatmap, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    del gray, heatmap
    return base64.b64encode(buffer).decode("utf-8")


def run_analysis_pipeline(raw_bytes: bytes, filename: str, mode: str = "auto") -> dict:
    """512 MB ücretsiz sunucu sınırına uygun, düşük bellek tüketimli görsel analiz hattı."""
    t0 = time.perf_counter()

    req_mode = (mode or "auto").strip().lower()
    if req_mode not in ("auto", "photo", "document", "screenshot"):
        req_mode = "auto"

    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
    meta_bytes = extract_metadata_bytes(raw_bytes)

    with Image.open(io.BytesIO(raw_bytes)) as orig_img:
        is_social = detect_social_media_hint(orig_img, raw_bytes, filename)
        has_ai_meta, meta_reason = check_ai_metadata_signature(meta_bytes, orig_img)
        has_camera_exif, camera_info = detect_camera_exif(orig_img)
        has_edit_sw, edit_sw_name, edit_sw_cat, raw_exif_sw = check_editing_software_signature(
            meta_bytes, orig_img
        )
        is_screenshot_hint = detect_screenshot_hint(filename, raw_exif_sw)

        orig_w, orig_h = orig_img.size
        orientation = orig_img.getexif().get(274)
        if orientation in (5, 6, 7, 8):
            orig_w, orig_h = orig_h, orig_w

        if orig_img.format == "JPEG":
            orig_img.draft("RGB", (ELA_MAX_SIDE, ELA_MAX_SIDE))

        pil_img = ImageOps.exif_transpose(orig_img)
        if pil_img.mode != "RGB":
            rgb_img = pil_img.convert("RGB")
            if pil_img is not orig_img:
                pil_img.close()
            pil_img = rgb_img
        elif pil_img is orig_img:
            pil_img = orig_img.copy()

    del meta_bytes

    detected_mode = (
        req_mode
        if req_mode != "auto"
        else ("screenshot" if is_screenshot_hint else "photo")
    )

    pil_img.thumbnail((ELA_MAX_SIDE, ELA_MAX_SIDE), Image.Resampling.LANCZOS)

    # --- KATMAN 3A: q=90 ELA + Şüpheli Bölge Koordinatları ---
    main_ela_img, spatial, max_diff, ela_regions = compute_ela_and_spatial(pil_img, quality=90)

    with torch.inference_mode():
        t90 = img_transform(main_ela_img).unsqueeze(0).to(device)
        ela_raw_score = float(torch.sigmoid(ela_model(t90)).item())
        del t90

    heatmap_b64 = generate_ela_heatmap_base64(main_ela_img, max_side=600)
    main_ela_img.close()
    del main_ela_img
    gc.collect()

    # --- KATMAN 2 & 3B: Copy-Move, FFT ve AI Modeli ---
    pil_img.thumbnail((WORK_MAX_SIDE, WORK_MAX_SIDE), Image.Resampling.LANCZOS)
    copy_move_detected, copy_move_matches, copy_move_regions = detect_copy_move(pil_img)
    fft_score = compute_fft_ai_score(pil_img)

    dl_ai_score = 0.0
    ai_logit = 0.0
    if ai_model is not None:
        with torch.inference_mode():
            tensor_rgb = img_transform(pil_img).unsqueeze(0).to(device)
            ai_logit = float(ai_model(tensor_rgb).item())
            dl_ai_score = float(torch.sigmoid(torch.tensor(ai_logit)).item())
            del tensor_rgb

    pil_img.close()
    del pil_img
    gc.collect()

    # --- ELA Kararı (Gerçek kamera yanlış alarmlarını azaltmak için sıkılaştırıldı) ---
    ela_score = ela_raw_score
    low_variance_note = False
    if has_camera_exif and not has_ai_meta and spatial["is_uniform_ela"]:
        ela_score = ela_raw_score * 0.45
        low_variance_note = True

    if detected_mode == "document":
        ela_threshold = 0.86
        is_ela_fake = (ela_score >= ela_threshold) and spatial["has_local_hotspot"]
    elif detected_mode == "screenshot":
        ela_threshold = 0.84
        is_ela_fake = (ela_score >= ela_threshold) and spatial["has_local_hotspot"]
    else:
        ela_threshold = 0.80 if is_social else 0.76
        is_ela_fake = (
            (ela_score >= ela_threshold and spatial["has_local_hotspot"])
            or (ela_score >= 0.88 and not has_camera_exif)
        )

    # --- Birleşik AI Skoru (Kamera EXIF yanlış alarmını azaltmak için kalibre edildi) ---
    if has_ai_meta:
        ai_score = max(0.95, dl_ai_score)
        is_ai_fake = True
    elif ai_model is not None:
        if detected_mode == "document" and dl_ai_score < 0.50:
            ai_score = dl_ai_score
        else:
            if is_social and not has_camera_exif:
                blended = (0.55 * dl_ai_score) + (0.45 * fft_score)
            else:
                blended = (0.68 * dl_ai_score) + (0.32 * fft_score)
            ai_score = max(dl_ai_score, blended) if dl_ai_score >= 0.70 else blended

        if has_camera_exif:
            if dl_ai_score < 0.85:
                ai_score *= 0.55
            ai_threshold = 0.84
        else:
            ai_threshold = 0.62 if is_social else 0.70

        ai_score = float(np.clip(ai_score, 0.0, 1.0))
        is_ai_fake = ai_score >= ai_threshold
    else:
        ai_score = 0.0 if detected_mode == "document" else fft_score * (0.55 if has_camera_exif else 1.0)
        ai_threshold = 0.84 if has_camera_exif else 0.68
        is_ai_fake = ai_score >= ai_threshold

    # --- Genel Karar, Risk Seviyesi ve Gerekçeler ---
    doc_editor_flag = (detected_mode == "document") and has_edit_sw and (edit_sw_cat == "editor")
    is_manipulated = is_ela_fake or is_ai_fake or copy_move_detected or doc_editor_flag

    risk_reasons: list[str] = []
    if has_ai_meta:
        risk_reasons.append(f"Dosya bilgisinde yapay zekâ üretim izi bulundu ({meta_reason}).")
    elif is_ai_fake:
        risk_reasons.append("Görsel dokusunda yapay zekâ üretimi izleri tespit edildi.")
    if is_ela_fake:
        risk_reasons.append("Bazı bölgelerde çevreyle uyumsuz sıkıştırma farkı (olası montaj) bulundu.")
    if copy_move_detected:
        risk_reasons.append(
            f"Görsel içinde kopyalanıp başka yere yapıştırılmış olabilecek benzer bölgeler bulundu ({copy_move_matches} eşleşme)."
        )
    if has_edit_sw:
        if edit_sw_cat == "editor":
            risk_reasons.append(f"Dosya bir tasarım/düzenleme programıyla kaydedilmiş ({edit_sw_name}).")
        elif edit_sw_cat == "retouch":
            risk_reasons.append(f"Dosyada rötuş/düzenleme uygulaması izi bulundu ({edit_sw_name}).")
        else:
            risk_reasons.append(f"Dosyada renk/ton düzenleme aracı izi bulundu ({edit_sw_name}).")

    if is_manipulated:
        risk_level = "high"
    elif has_edit_sw or spatial["has_local_hotspot"] or (ai_score >= 0.45 and not has_camera_exif):
        risk_level = "medium"
    else:
        risk_level = "low"

    if has_ai_meta:
        confidence = 0.96
    elif doc_editor_flag and not (is_ela_fake or is_ai_fake or copy_move_detected):
        confidence = 0.88
    elif is_manipulated:
        confidence = max(
            ela_score if is_ela_fake else 0.0,
            ai_score if is_ai_fake else 0.0,
            0.78 if copy_move_detected else 0.0,
        )
    else:
        fake_risk = (0.55 * ela_score) + (0.45 * ai_score)
        raw_conf = 1.0 - (fake_risk * 0.65)
        max_safe_conf = 0.92 if has_camera_exif else (0.72 if is_social else 0.80)
        confidence = float(np.clip(min(raw_conf, max_safe_conf), 0.50, 0.95))

    if not is_manipulated and risk_level == "low":
        if (not has_camera_exif) and (fft_score >= 0.65 or ai_score >= 0.42):
            risk_level = "medium"
            if "Şüpheli doku/frekans sinyali; kaynak doğrulanmadan güvenmeyin." not in risk_reasons:
                risk_reasons.append("Şüpheli doku/frekans sinyali; kaynak doğrulanmadan güvenmeyin.")

    suspicious_regions = (copy_move_regions + ela_regions)[:6]

    # --- Özet Metni ---
    parts = [f"Görsel ({orig_w}x{orig_h} px, mod: {detected_mode}) Hibrit Analiz ile incelendi."]
    if low_variance_note:
        parts.append(
            f"Montaj skoru: %{ela_score*100:.1f} (ham q90: %{ela_raw_score*100:.1f}, eşik: %{int(ela_threshold*100)})."
        )
    else:
        parts.append(f"Montaj skoru: %{ela_score*100:.1f} (eşik: %{int(ela_threshold*100)}).")
    parts.append(f"AI skoru: %{ai_score*100:.1f} (DL: %{dl_ai_score*100:.1f}, FFT: %{fft_score*100:.1f}).")

    if ai_model is None:
        parts.append("Not: Sunucuda DL AI modeli (tracalens_model_ai.pth) yüklü olmadığı için AI analizi yalnızca frekans (FFT) ve meta veriyle yapıldı.")
    if has_edit_sw:
        parts.append(f"Düzenleme yazılımı izi: {edit_sw_name}.")
    if copy_move_detected:
        parts.append(f"Kopyala-yapıştır (klon) bulgusu: {copy_move_matches} tutarlı eşleşme.")
    if has_ai_meta:
        parts.append(f"Kritik bulgu: Dosyada yapay zekâ dijital imzası tespit edildi ({meta_reason}).")
    elif has_camera_exif:
        parts.append(f"Kamera EXIF verisi doğrulandı ({camera_info}).")

    if low_variance_note:
        parts.append("Not: ELA haritası tekdüze (yerel montaj odağı yok) ve kamera EXIF verisi mevcut olduğu için skor dengelendi.")
    if is_social:
        parts.append("Not: Sosyal medya/yeniden sıkıştırma izi algılandığı için ELA eşiği toleranslı tutuldu ve AI dokusal sinyali güçlendirildi.")
    if detected_mode == "screenshot":
        parts.append("Not: Ekran görüntüleri orijinal kamera verilerini taşımadığı için keskin yazı kenarlarına karşı toleranslı eşik uygulandı.")

    if doc_editor_flag:
        parts.append(f"Uyarı: Belge/dekont modunda {edit_sw_name} düzenleme izi tespit edildi.")
    elif has_ai_meta:
        parts.append("Görselin yapay zekâ tarafından üretilmiş olma ihtimali çok yüksek.")
    elif is_ai_fake and is_ela_fake:
        parts.append("Görselde hem yapay zekâ üretimi hem de manipülasyon izleri tespit edildi.")
    elif is_ai_fake:
        parts.append("Görselde yapay zekâ üretimi izleri tespit edildi.")
    elif copy_move_detected:
        parts.append("Görselde kopyala-yapıştır (klonlama) şüphesi tespit edildi.")
    elif is_ela_fake:
        parts.append("Görselde kes-yapıştır / montaj kaynaklı manipülasyon şüphesi tespit edildi.")
    elif has_edit_sw:
        parts.append(f"Belirgin montaj izi görülmese de {edit_sw_name} ile kaydedilmiş görünüyor; içeriği dikkatle kontrol edin.")
    elif risk_level == "medium":
        parts.append("Kesin manipülasyon bulunmadı ancak şüpheli sinyal var; dikkatli inceleyin.")
    else:
        parts.append("Görsel büyük olasılıkla orijinal görünüyor.")

    elapsed = time.perf_counter() - t0
    peak_ram = get_peak_ram_mb()

    print(
        f"[DEBUG IMG] {filename} | mode={detected_mode} | orig={orig_w}x{orig_h} | "
        f"ai_model_loaded={ai_model is not None} | "
        f"exif_cam={has_camera_exif} ({camera_info or '-'}) | sw={edit_sw_name or '-'} ({edit_sw_cat or '-'}) | "
        f"cm={copy_move_detected} ({copy_move_matches}) | regs={len(suspicious_regions)} | "
        f"social={is_social} | dl_ai={dl_ai_score:.4f} (logit={ai_logit:.2f}) fft={fft_score:.2f} "
        f"ai_final={ai_score:.3f} | ela_q90={ela_raw_score:.3f} ela_final={ela_score:.3f} "
        f"max_diff={max_diff} | hotspot={spatial['has_local_hotspot']} uniform={spatial['is_uniform_ela']} | "
        f"risk={risk_level} | time={elapsed:.2f}s | peak_ram={peak_ram:.1f}MB"
    )

    return {
        "file_type": "image",
        "mode_requested": req_mode,
        "detected_mode": detected_mode,
        "sha256": sha256_hash,
        "is_manipulated": is_manipulated,
        "risk_level": risk_level,
        "risk_reasons": risk_reasons,
        "confidence": round(confidence, 4),
        "ela_score": round(ela_score, 4),
        "ela_raw_score": round(ela_raw_score, 4),
        "ela_q90": round(ela_raw_score, 4),
        "ai_score": round(ai_score, 4),
        "dl_ai_score": round(dl_ai_score, 4),
        "fft_score": round(fft_score, 4),
        "ela_mean": round(spatial["ela_mean"], 2),
        "ela_std": round(spatial["ela_std"], 2),
        "ela_p99": round(spatial["ela_p99"], 2),
        "ela_hotspot_detected": spatial["has_local_hotspot"],
        "copy_move_detected": copy_move_detected,
        "copy_move_matches": copy_move_matches,
        "suspicious_regions": suspicious_regions,
        "editing_software_detected": has_edit_sw,
        "editing_software_name": edit_sw_name,
        "editing_software_category": edit_sw_cat,
        "exif_software": raw_exif_sw,
        "camera_exif_detected": has_camera_exif,
        "metadata_ai_detected": has_ai_meta,
        "metadata_reason": meta_reason,
        "social_media_detected": is_social,
        "summary": " ".join(parts),
        "heatmap_base64": heatmap_b64,
    }


# ---------------------------------------------------------
# 3. PDF İÇ YAPI VE BELGE SAHTECİLİĞİ ANALİZİ (SAF PYTHON)
# ---------------------------------------------------------
PDF_SOFTWARE_SIGNATURES: list[tuple[str, str, str]] = [
    ("adobe acrobat reader", "Adobe Acrobat Reader", "pdf_reader"),
    ("acrobat reader", "Adobe Acrobat Reader", "pdf_reader"),
    ("foxit pdf reader", "Foxit PDF Reader", "pdf_reader"),
    ("foxit reader", "Foxit Reader", "pdf_reader"),
    ("adobe photoshop lightroom", "Adobe Lightroom", "color"),
    ("lightroom", "Adobe Lightroom", "color"),
    ("canva", "Canva", "design_editor"),
    ("adobe photoshop", "Adobe Photoshop", "design_editor"),
    ("photoshop", "Adobe Photoshop", "design_editor"),
    ("adobe illustrator", "Adobe Illustrator", "design_editor"),
    ("adobe indesign", "Adobe InDesign", "design_editor"),
    ("photopea", "Photopea", "design_editor"),
    ("picsart", "PicsArt", "design_editor"),
    ("gimp", "GIMP", "design_editor"),
    ("inkscape", "Inkscape", "design_editor"),
    ("coreldraw", "CorelDRAW", "design_editor"),
    ("figma", "Figma", "design_editor"),
    ("affinity", "Affinity", "design_editor"),
    ("pixlr", "Pixlr", "design_editor"),
    ("fotor", "Fotor", "design_editor"),
    ("ilovepdf", "iLovePDF", "pdf_editor"),
    ("sejda", "Sejda PDF", "pdf_editor"),
    ("smallpdf", "Smallpdf", "pdf_editor"),
    ("pdfescape", "PDFescape", "pdf_editor"),
    ("pdffiller", "pdfFiller", "pdf_editor"),
    ("sodapdf", "Soda PDF", "pdf_editor"),
    ("soda pdf", "Soda PDF", "pdf_editor"),
    ("pdf24", "PDF24", "pdf_editor"),
    ("pdfgear", "PDFgear", "pdf_editor"),
    ("updf", "UPDF", "pdf_editor"),
    ("pdf-xchange", "PDF-XChange", "pdf_editor"),
    ("foxit pdf editor", "Foxit PDF Editor", "pdf_editor"),
    ("foxit phantom", "Foxit PhantomPDF", "pdf_editor"),
    ("nitro", "Nitro PDF", "pdf_editor"),
    ("pdfelement", "PDFelement", "pdf_editor"),
    ("wondershare", "Wondershare PDFelement", "pdf_editor"),
    ("pdfsam", "PDFsam", "pdf_editor"),
    ("adobe acrobat", "Adobe Acrobat", "pdf_editor"),
    ("microsoft word", "Microsoft Word", "office"),
    ("microsoft excel", "Microsoft Excel", "office"),
    ("microsoft® word", "Microsoft Word", "office"),
    ("microsoft® excel", "Microsoft Excel", "office"),
    ("libreoffice", "LibreOffice", "office"),
    ("openoffice", "OpenOffice", "office"),
    ("wps writer", "WPS Office", "office"),
    ("google docs", "Google Docs", "office"),
    ("apple pages", "Apple Pages", "office"),
    ("microsoft: print to pdf", "Microsoft Print to PDF", "print_or_browser"),
    ("print to pdf", "Print to PDF", "print_or_browser"),
    ("quartz pdfcontext", "Apple PDFContext", "print_or_browser"),
    ("skia/pdf", "Skia/PDF (Tarayıcı)", "print_or_browser"),
]


def _classify_pdf_software(text: str) -> tuple[str, str]:
    low = (text or "").lower()
    if not low:
        return "", ""
    for sig, label, cat in PDF_SOFTWARE_SIGNATURES:
        if len(sig) <= 6 and sig.isalpha():
            if re.search(r"(?<![a-z0-9])" + re.escape(sig) + r"(?![a-z0-9])", low):
                return label, cat
        elif sig in low:
            return label, cat
    return "", ""


def _parse_pdf_literal(data: bytes, open_idx: int, max_len: int = 4096) -> bytes:
    n = len(data)
    i = open_idx + 1
    depth = 1
    out = bytearray()
    while i < n and depth > 0 and len(out) < max_len:
        b = data[i]
        if b == 0x5C:
            i += 1
            if i >= n:
                break
            nb = data[i]
            if nb == ord("n"):
                out.append(0x0A)
            elif nb == ord("r"):
                out.append(0x0D)
            elif nb == ord("t"):
                out.append(0x09)
            elif nb == ord("b"):
                out.append(0x08)
            elif nb == ord("f"):
                out.append(0x0C)
            elif nb in (0x0A, 0x0D):
                if nb == 0x0D and i + 1 < n and data[i + 1] == 0x0A:
                    i += 1
            elif 0x30 <= nb <= 0x37:
                oct_digits = bytes([nb])
                j = i + 1
                while j < n and len(oct_digits) < 3 and 0x30 <= data[j] <= 0x37:
                    oct_digits += bytes([data[j]])
                    j += 1
                out.append(int(oct_digits, 8) & 0xFF)
                i = j - 1
            else:
                out.append(nb)
            i += 1
        elif b == 0x28:
            depth += 1
            out.append(b)
            i += 1
        elif b == 0x29:
            depth -= 1
            if depth > 0:
                out.append(b)
            i += 1
        else:
            out.append(b)
            i += 1
    return bytes(out)


def _parse_pdf_hex(data: bytes, open_idx: int, max_len: int = 8192) -> bytes:
    end_idx = data.find(b">", open_idx + 1, min(len(data), open_idx + 1 + max_len))
    if end_idx == -1:
        return b""
    hex_clean = re.sub(rb"\s+", b"", data[open_idx + 1 : end_idx])
    if len(hex_clean) % 2 == 1:
        hex_clean += b"0"
    try:
        return bytes.fromhex(hex_clean.decode("ascii"))
    except Exception:
        return b""


def _decode_pdf_bytes_to_str(raw: bytes) -> str:
    if not raw:
        return ""
    if raw.startswith(b"\xfe\xff"):
        text = raw[2:].decode("utf-16-be", errors="ignore")
    elif raw.startswith(b"\xff\xfe"):
        text = raw[2:].decode("utf-16-le", errors="ignore")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1", errors="ignore")
    text = text.replace("\x00", "").strip()
    return re.sub(r"\s+", " ", text)[:240]


def _extract_pdf_key_values(
    sources: list[bytes],
    obj_offsets: dict[bytes, list[int]],
    raw_bytes: bytes,
    key: bytes,
) -> list[str]:
    pattern = re.compile(rb"/" + re.escape(key) + rb"(?![A-Za-z0-9])")
    found: list[str] = []
    seen: set[str] = set()

    def _add(val: str):
        if val and val not in seen:
            seen.add(val)
            found.append(val)

    for src in sources:
        n = len(src)
        for m in pattern.finditer(src):
            j = m.end()
            while j < n and src[j] in (0x20, 0x09, 0x0D, 0x0A):
                j += 1
            if j >= n:
                continue
            if src[j] == 0x28:
                _add(_decode_pdf_bytes_to_str(_parse_pdf_literal(src, j)))
            elif src[j] == 0x3C and (j + 1 >= n or src[j + 1] != 0x3C):
                _add(_decode_pdf_bytes_to_str(_parse_pdf_hex(src, j)))
            else:
                ref_m = re.match(rb"(\d+)\s+\d+\s+R\b", src[j : j + 24])
                if ref_m:
                    obj_num = ref_m.group(1)
                    for off in obj_offsets.get(obj_num, [])[:3]:
                        k = off
                        rn = len(raw_bytes)
                        while k < rn and raw_bytes[k] in (0x20, 0x09, 0x0D, 0x0A):
                            k += 1
                        if k < rn and raw_bytes[k] == 0x28:
                            _add(_decode_pdf_bytes_to_str(_parse_pdf_literal(raw_bytes, k)))
                        elif k < rn and raw_bytes[k] == 0x3C and (k + 1 >= rn or raw_bytes[k + 1] != 0x3C):
                            _add(_decode_pdf_bytes_to_str(_parse_pdf_hex(raw_bytes, k)))
    return found


def _extract_xmp_values(xmp_text: str, tag: str) -> list[str]:
    vals: list[str] = []
    seen: set[str] = set()
    elem_pat = re.compile(
        r"<" + re.escape(tag) + r"(?:\s[^>]*)?>(.*?)</" + re.escape(tag) + r">",
        re.IGNORECASE | re.DOTALL,
    )
    attr_pat = re.compile(
        r"(?<![A-Za-z0-9_:])" + re.escape(tag) + r'\s*=\s*"([^"]{1,240})"',
        re.IGNORECASE,
    )
    for pat in (elem_pat, attr_pat):
        for m in pat.finditer(xmp_text):
            cleaned = re.sub(r"<[^>]+>", " ", m.group(1))
            cleaned = re.sub(r"\s+", " ", html.unescape(cleaned)).strip()[:240]
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                vals.append(cleaned)
    return vals


def _parse_pdf_date(date_str: str):
    if not date_str:
        return None
    s = date_str.strip()
    m = re.match(
        r"^(?:D:)?(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?\s*([Zz+\-])?(?:(\d{2})'?(\d{2})?'?)?",
        s,
    )
    if not m:
        iso = s.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(iso)
            return dt.astimezone(timezone.utc) if dt.tzinfo else dt
        except Exception:
            return None

    year = int(m.group(1))
    month = int(m.group(2) or 1)
    day = int(m.group(3) or 1)
    hour = int(m.group(4) or 0)
    minute = int(m.group(5) or 0)
    second = int(m.group(6) or 0)
    if not (1970 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31):
        return None
    try:
        dt = datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None

    sign = m.group(7)
    if sign in ("Z", "z"):
        return dt.replace(tzinfo=timezone.utc)
    if sign in ("+", "-"):
        tz_h = int(m.group(8) or 0)
        tz_m = int(m.group(9) or 0)
        if tz_h <= 14 and tz_m <= 59:
            offset = timedelta(hours=tz_h, minutes=tz_m)
            if sign == "-":
                offset = -offset
            return dt.replace(tzinfo=timezone(offset)).astimezone(timezone.utc)
    return dt


def _format_dt_tr(dt) -> str:
    if dt is None:
        return ""
    if dt.tzinfo is not None:
        dt_tr = dt.astimezone(timezone(timedelta(hours=3)))
        return dt_tr.strftime("%d.%m.%Y %H:%M") + " (TSİ)"
    return dt.strftime("%d.%m.%Y %H:%M")


def _decompress_pdf_streams(
    raw_bytes: bytes,
    max_streams: int = 45,
    max_per_stream: int = 200_000,
    max_total: int = 3_000_000,
) -> list[bytes]:
    outputs: list[bytes] = []
    total = 0
    pos = 0
    n = len(raw_bytes)
    checked = 0
    while pos < n and checked < max_streams and total < max_total:
        s_idx = raw_bytes.find(b"stream", pos)
        if s_idx == -1:
            break
        header = raw_bytes[max(0, s_idx - 320) : s_idx]
        last_end = header.rfind(b"endobj")
        if last_end != -1:
            header = header[last_end:]
        if b"FlateDecode" not in header and b"/ObjStm" not in header and b"/Metadata" not in header:
            pos = s_idx + 6
            continue
        if b"/Subtype /Image" in header or b"/Subtype/Image" in header or b"/DCTDecode" in header:
            pos = s_idx + 6
            continue
        after = s_idx + 6
        if after < n and raw_bytes[after : after + 2] == b"\r\n":
            data_start = after + 2
        elif after < n and raw_bytes[after : after + 1] in (b"\n", b"\r"):
            data_start = after + 1
        else:
            pos = after
            continue
        e_idx = raw_bytes.find(b"endstream", data_start)
        if e_idx == -1:
            break
        chunk = raw_bytes[data_start:e_idx].strip(b"\r\n")
        pos = e_idx + 9
        if not chunk or len(chunk) > 600_000:
            continue
        checked += 1
        try:
            dobj = zlib.decompressobj()
            dec = dobj.decompress(chunk, max_per_stream)
            if dec:
                outputs.append(dec)
                total += len(dec)
        except Exception:
            continue
    return outputs


def _extract_embedded_jpegs(raw_bytes: bytes, max_count: int = 5) -> list[bytes]:
    jpegs: list[bytes] = []
    pos = 0
    n = len(raw_bytes)
    while pos < n and len(jpegs) < max_count:
        s_idx = raw_bytes.find(b"stream", pos)
        if s_idx == -1:
            break
        after = s_idx + 6
        if after < n and raw_bytes[after : after + 2] == b"\r\n":
            data_start = after + 2
        elif after < n and raw_bytes[after : after + 1] in (b"\n", b"\r"):
            data_start = after + 1
        else:
            pos = after
            continue

        if raw_bytes[data_start : data_start + 2] == b"\xff\xd8":
            e_idx = raw_bytes.find(b"endstream", data_start)
            if e_idx == -1:
                break
            candidate = raw_bytes[data_start:e_idx].rstrip(b"\r\n")
            if 8_000 <= len(candidate) <= 8_000_000 and b"\xff\xd9" in candidate[-16:]:
                jpegs.append(candidate)
            pos = e_idx + 9
        else:
            pos = data_start
    return jpegs


def _norm_tool_family(text: str) -> str:
    low = (text or "").lower()
    low = re.sub(r"[^a-z0-9]+", " ", low).strip()
    parts = [p for p in low.split() if not p.isdigit()]
    return " ".join(parts[:3])


def _is_valid_pdf_bytes(raw_bytes: bytes) -> bool:
    return b"%PDF-" in raw_bytes[:1024]


def run_pdf_analysis_pipeline(raw_bytes: bytes, filename: str, mode: str = "document") -> dict:
    """Saf Python ile düşük RAM'li PDF dekont/fatura/sözleşme iç yapı ve sahtecilik ön incelemesi."""
    t0 = time.perf_counter()
    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()

    if not _is_valid_pdf_bytes(raw_bytes):
        raise ValueError("Geçersiz PDF dosya başlığı.")

    hdr_m = re.search(rb"%PDF-(\d+\.\d+)", raw_bytes[:1024])
    pdf_version = hdr_m.group(1).decode("ascii") if hdr_m else "bilinmiyor"

    is_linearized = bool(re.search(rb"/Linearized\s+\d", raw_bytes[:4096]))
    is_encrypted = bool(re.search(rb"/Encrypt(?:\s+\d+\s+\d+\s+R|\s*<<)", raw_bytes))

    eof_count = len(re.findall(rb"(?:^|[\r\n])%%EOF(?:\s|$)", raw_bytes))
    startxref_count = len(re.findall(rb"(?:^|[\r\n])startxref\s+\d+", raw_bytes))
    if eof_count > 0 and startxref_count > 0:
        raw_revisions = min(eof_count, startxref_count)
    else:
        raw_revisions = max(1, eof_count, startxref_count)
    logical_revisions = max(1, raw_revisions - 1) if (is_linearized and raw_revisions >= 2) else raw_revisions

    obj_offsets: dict[bytes, list[int]] = {}
    for m in re.finditer(rb"(?:^|[\r\n])\s*(\d+)\s+\d+\s+obj\b", raw_bytes):
        obj_num = m.group(1)
        if len(obj_offsets.get(obj_num, [])) < 3:
            obj_offsets.setdefault(obj_num, []).append(m.end())

    dec_streams = [] if is_encrypted else _decompress_pdf_streams(raw_bytes)
    sources = [raw_bytes] + dec_streams

    page_counts = []
    for src in sources:
        for m in re.finditer(rb"/Type\s*/Pages(?![A-Za-z])[^<]{0,250}?/Count\s+(\d+)", src):
            c = int(m.group(1))
            if 1 <= c <= 5000:
                page_counts.append(c)
        for m in re.finditer(rb"/Count\s+(\d+)[^<]{0,250}?/Type\s*/Pages(?![A-Za-z])", src):
            c = int(m.group(1))
            if 1 <= c <= 5000:
                page_counts.append(c)
    if page_counts:
        page_count = max(page_counts)
    else:
        page_hits = sum(len(re.findall(rb"/Type\s*/Page(?![sA-Za-z])", src)) for src in sources)
        page_count = max(1, page_hits)

    all_creators = _extract_pdf_key_values(sources, obj_offsets, raw_bytes, b"Creator")
    all_producers = _extract_pdf_key_values(sources, obj_offsets, raw_bytes, b"Producer")
    all_authors = _extract_pdf_key_values(sources, obj_offsets, raw_bytes, b"Author")
    all_titles = _extract_pdf_key_values(sources, obj_offsets, raw_bytes, b"Title")
    all_create_dates = _extract_pdf_key_values(sources, obj_offsets, raw_bytes, b"CreationDate")
    all_mod_dates = _extract_pdf_key_values(sources, obj_offsets, raw_bytes, b"ModDate")

    xmp_blocks: list[str] = []
    for src in sources:
        for xm in re.finditer(rb"<x:xmpmeta\b.*?</x:xmpmeta>", src, re.IGNORECASE | re.DOTALL):
            if len(xm.group(0)) <= 200_000:
                xmp_blocks.append(xm.group(0).decode("utf-8", errors="ignore"))
    xmp_combined = "\n".join(xmp_blocks)

    xmp_creators = _extract_xmp_values(xmp_combined, "xmp:CreatorTool")
    xmp_producers = _extract_xmp_values(xmp_combined, "pdf:Producer")
    xmp_create_dates = _extract_xmp_values(xmp_combined, "xmp:CreateDate")
    xmp_mod_dates = _extract_xmp_values(xmp_combined, "xmp:ModifyDate")
    xmp_history_tools = _extract_xmp_values(xmp_combined, "stEvt:softwareAgent")

    creator = all_creators[-1] if all_creators else (xmp_creators[-1] if xmp_creators else "")
    producer = all_producers[-1] if all_producers else (xmp_producers[-1] if xmp_producers else "")
    author = all_authors[-1] if all_authors else ""
    title = all_titles[-1] if all_titles else ""
    xmp_creator_tool = xmp_creators[-1] if xmp_creators else ""
    xmp_producer = xmp_producers[-1] if xmp_producers else ""

    create_raw = all_create_dates[0] if all_create_dates else (xmp_create_dates[0] if xmp_create_dates else "")
    mod_raw = all_mod_dates[-1] if all_mod_dates else (xmp_mod_dates[-1] if xmp_mod_dates else "")
    create_dt = _parse_pdf_date(create_raw)
    mod_dt = _parse_pdf_date(mod_raw)

    date_anomaly = False
    date_modified_later = False
    date_diff_minutes = 0
    if create_dt is not None and mod_dt is not None:
        c_cmp = create_dt.replace(tzinfo=None) if (create_dt.tzinfo is None or mod_dt.tzinfo is None) else create_dt
        m_cmp = mod_dt.replace(tzinfo=None) if (create_dt.tzinfo is None or mod_dt.tzinfo is None) else mod_dt
        diff_sec = (m_cmp - c_cmp).total_seconds()
        date_diff_minutes = int(round(diff_sec / 60.0))
        if diff_sec < -600:
            date_anomaly = True
        elif diff_sec > 600:
            date_modified_later = True

    now_utc = datetime.now(timezone.utc)
    for dt_val in (create_dt, mod_dt):
        if dt_val is not None:
            cmp_val = dt_val.replace(tzinfo=timezone.utc) if dt_val.tzinfo is None else dt_val
            if cmp_val > now_utc + timedelta(days=1):
                date_anomaly = True

    sig_hits = sum(len(re.findall(rb"/Type\s*/Sig(?![A-Za-z])", src)) for src in sources)
    subfilter_hits = sum(
        len(re.findall(rb"/SubFilter\s*/(?:adbe\.pkcs7\.|ETSI\.CAdES\.|ETSI\.RFC3161|adbe\.x509\.)", src))
        for src in sources
    )
    byte_ranges = [
        (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
        for m in re.finditer(rb"/ByteRange\s*\[\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*\]", raw_bytes)
    ]
    signature_count = max(sig_hits, subfilter_hits, len(byte_ranges))
    has_digital_signature = signature_count > 0

    sig_covers_whole_file = None
    bytes_after_signature = 0
    if byte_ranges:
        max_end = max(b1 + l1 for _, _, b1, l1 in byte_ranges)
        trimmed_len = len(raw_bytes.rstrip(b"\r\n \t"))
        if max_end > len(raw_bytes):
            sig_covers_whole_file = False
            bytes_after_signature = max_end - len(raw_bytes)
        elif max_end >= trimmed_len:
            sig_covers_whole_file = True
        else:
            bytes_after_signature = trimmed_len - max_end
            sig_covers_whole_file = bytes_after_signature <= 64

    signer_names = _extract_pdf_key_values(sources, obj_offsets, raw_bytes, b"Name")[:3] if has_digital_signature else []
    unexplained_revisions = max(0, logical_revisions - 1 - signature_count)

    has_javascript = any(re.search(rb"/(?:JavaScript|JS)(?![A-Za-z])", src) for src in sources)
    has_embedded_files = any(re.search(rb"/EmbeddedFile(?![A-Za-z])", src) for src in sources)
    annot_types_found: set[str] = set()
    for src in sources:
        for atype in (b"FreeText", b"Square", b"Circle", b"Redact", b"Stamp", b"Text", b"Highlight"):
            if re.search(rb"/Subtype\s*/" + atype + rb"(?![A-Za-z])", src):
                annot_types_found.add(atype.decode("ascii"))
    has_annotations = bool(annot_types_found)

    image_count = len(re.findall(rb"/Subtype\s*/Image(?![A-Za-z])", raw_bytes))
    has_fonts = any(re.search(rb"/(?:Font|BaseFont)(?![A-Za-z])", src) for src in sources)
    has_text_blocks = any(re.search(rb"(?:^|[\r\n])BT(?:[\r\n\s]|$)", src) for src in dec_streams)
    has_selectable_text = has_fonts or has_text_blocks
    is_image_only_pdf = (not is_encrypted) and (image_count >= 1) and (not has_selectable_text)

    software_findings: list[dict] = []
    seen_sw: set[tuple[str, str]] = set()

    def _record_sw(val: str, source_label: str):
        label, cat = _classify_pdf_software(val)
        if label and (label, source_label) not in seen_sw:
            seen_sw.add((label, source_label))
            software_findings.append({"name": label, "category": cat, "source": source_label, "raw": val})

    for val in all_creators:
        _record_sw(val, "PDF Oluşturucu (Creator)")
    for val in all_producers:
        _record_sw(val, "PDF Üretici (Producer)")
    for val in xmp_creators:
        _record_sw(val, "XMP Oluşturucu")
    for val in xmp_producers:
        _record_sw(val, "XMP Üretici")
    for val in xmp_history_tools:
        _record_sw(val, "Düzenleme Geçmişi (XMP)")

    producer_families = {
        _norm_tool_family(p) for p in (all_producers + xmp_producers) if _norm_tool_family(p)
    }
    has_producer_mismatch = len(producer_families) >= 2

    pdf_meta_bytes = "\n".join(all_creators + all_producers + xmp_creators + xmp_producers + xmp_history_tools + [xmp_combined[:60_000]]).lower().encode("utf-8", errors="ignore")
    has_ai_meta, meta_reason = check_ai_metadata_signature(pdf_meta_bytes, None)

    embedded_jpegs = [] if is_encrypted else _extract_embedded_jpegs(raw_bytes, max_count=5)
    embedded_jpeg_software: list[str] = []
    embedded_img_result = None
    largest_jpeg = max(embedded_jpegs, key=len) if embedded_jpegs else None

    for idx, jbytes in enumerate(embedded_jpegs):
        jmeta = extract_metadata_bytes(jbytes)
        if not has_ai_meta:
            ai_hit, ai_lbl = check_ai_metadata_signature(jmeta, None)
            if ai_hit:
                has_ai_meta, meta_reason = True, f"Gömülü görsel: {ai_lbl}"
        for sig, label, cat in EDITING_SOFTWARE_SIGNATURES:
            if _match_sig_bytes(sig, jmeta):
                mapped_cat = "design_editor" if cat == "editor" else ("pdf_editor" if cat == "retouch" else cat)
                if label not in embedded_jpeg_software:
                    embedded_jpeg_software.append(label)
                if (label, "Gömülü Görsel") not in seen_sw:
                    seen_sw.add((label, "Gömülü Görsel"))
                    software_findings.append({
                        "name": label,
                        "category": mapped_cat,
                        "source": f"Gömülü Görsel #{idx + 1}",
                        "raw": label,
                    })
                break

    del dec_streams

    if is_image_only_pdf and largest_jpeg is not None:
        try:
            with Image.open(io.BytesIO(largest_jpeg)) as test_img:
                tw, th = test_img.size
            if max(tw, th) >= 200:
                embedded_img_result = run_analysis_pipeline(
                    largest_jpeg, f"{filename}_sayfa1.jpg", mode="document"
                )
        except Exception as exc:
            print(f"[DEBUG PDF] Gömülü JPEG görsel analizi atlandı: {exc}")

    risk_points = 0
    risk_reasons: list[str] = []
    positive_signals: list[str] = []
    info_notes: list[str] = []

    design_tools = sorted({f["name"] for f in software_findings if f["category"] == "design_editor"})
    pdf_editor_tools = sorted({f["name"] for f in software_findings if f["category"] == "pdf_editor"})
    office_tools = sorted({f["name"] for f in software_findings if f["category"] == "office"})
    print_tools = sorted({f["name"] for f in software_findings if f["category"] == "print_or_browser"})

    if has_ai_meta:
        risk_points += 3
        risk_reasons.append(f"Dosya bilgilerinde yapay zekâ üretim izi bulundu ({meta_reason}).")
    if design_tools:
        risk_points += 3
        risk_reasons.append(
            f"Belge bir tasarım veya fotoğraf düzenleme programıyla işlenmiş ({', '.join(design_tools)})."
        )
    if pdf_editor_tools:
        strong_editors = {
            "iLovePDF", "Sejda PDF", "Smallpdf", "PDFescape", "pdfFiller",
            "Soda PDF", "PDF24", "PDFgear", "UPDF", "PDF-XChange",
            "Foxit PDF Editor", "Foxit PhantomPDF", "Nitro PDF",
            "PDFelement", "Wondershare PDFelement",
        }
        if any(t in strong_editors for t in pdf_editor_tools):
            risk_points += 2
        else:
            risk_points += 1
        risk_reasons.append(
            f"Belge bir PDF düzenleme/çevirme aracından geçirilmiş ({', '.join(pdf_editor_tools)})."
        )
    if has_digital_signature and sig_covers_whole_file is False:
        risk_points += 3
        risk_reasons.append(
            "Belgedeki dijital imza sonrasında dosyaya sonradan ek veri yazılmış görünüyor."
        )
    if has_producer_mismatch:
        risk_points += 2
        risk_reasons.append(
            "Belge ilk oluşturulduğundan farklı bir PDF yazılımıyla yeniden kaydedilmiş görünüyor."
        )
    if date_anomaly:
        risk_points += 2
        risk_reasons.append(
            "Belgenin oluşturulma ve değiştirilme tarihleri arasında tutarsızlık var."
        )
    elif date_modified_later:
        risk_points += 1
        risk_reasons.append(
            "Belge ilk oluşturulduktan sonra tekrar kaydedilmiş/değiştirilmiş."
        )
    if unexplained_revisions >= 2:
        risk_points += 2
        risk_reasons.append(
            f"Belge oluşturulduktan sonra birden fazla kez güncellenmiş ({logical_revisions} kayıt katmanı)."
        )
    elif unexplained_revisions == 1:
        risk_points += 1
        risk_reasons.append(
            f"Belgede ilk kayıttan sonra ek bir düzenleme/güncelleme katmanı bulundu ({logical_revisions} katman)."
        )
    if has_javascript:
        risk_points += 2
        risk_reasons.append("Dosya içinde etkin betik (JavaScript) bulundu; güvenlik açısından riskli olabilir.")
    if annot_types_found & {"FreeText", "Redact", "Square", "Stamp"}:
        risk_points += 1
        risk_reasons.append(
            "Dosyada sonradan eklenmiş metin kutusu, şekil veya kapatma (sansür/damga) katmanı bulundu."
        )
    if is_image_only_pdf:
        risk_points += 1
        risk_reasons.append(
            "Belge seçilebilir metin içermiyor; tamamen resim (tarama veya ekran görüntüsü) olarak kaydedilmiş."
        )

    if has_digital_signature and sig_covers_whole_file is True:
        positive_signals.append(
            "Belgede dosyanın tamamını kapsayan bir dijital imza alanı bulundu (sertifika doğrulaması uygulama içinde yapılmaz; Adobe Acrobat veya resmî kurum doğrulamasını kullanın)."
        )
    if not design_tools and not pdf_editor_tools and not has_producer_mismatch and unexplained_revisions == 0 and not date_anomaly and (creator or producer):
        positive_signals.append(
            "Belge tek bir kayıt katmanına sahip ve bilinen bir tasarım/PDF değiştirme aracı izi görülmedi."
        )
    if office_tools:
        info_notes.append(
            f"Ofis yazılımı ile oluşturulmuş ({', '.join(office_tools)}). Sözleşme veya CV için normaldir; ancak resmî banka dekontu veya e-fatura için dikkatli olun."
        )
    if print_tools:
        info_notes.append(
            f"Tarayıcı veya sistem üzerinden 'PDF olarak yazdır' yöntemiyle oluşturulmuş ({', '.join(print_tools)}). Bu işlem orijinal dijital imzayı ve geçmiş kayıtları silebilir."
        )
    if is_encrypted:
        info_notes.append("Dosya şifreli veya kısıtlı olduğu için içindeki tüm katmanlar okunamadı.")
    if has_embedded_files:
        info_notes.append("PDF içinde gömülü ek dosya bulunuyor.")
    if is_linearized:
        info_notes.append("Belge hızlı web görüntüleme (Linearized) biçiminde kaydedilmiş; bu tek başına müdahale göstergesi değildir.")

    if embedded_img_result is not None:
        if embedded_img_result.get("is_manipulated"):
            risk_points += 2
            for rr in embedded_img_result.get("risk_reasons", []):
                if rr not in risk_reasons:
                    risk_reasons.append(f"Gömülü sayfa görseli: {rr}")
        elif embedded_img_result.get("risk_level") == "medium":
            risk_points += 1

    if risk_points >= 3:
        risk_level = "high"
        is_manipulated = True
        confidence = min(0.95, 0.74 + (risk_points * 0.04))
    elif risk_points >= 1:
        risk_level = "medium"
        is_manipulated = False
        confidence = 0.68
    else:
        risk_level = "low"
        is_manipulated = False
        confidence = 0.62 if is_encrypted else (0.82 if (creator or producer or has_digital_signature) else 0.70)

    primary_sw_name = (
        design_tools[0]
        if design_tools
        else (pdf_editor_tools[0] if pdf_editor_tools else (office_tools[0] if office_tools else ""))
    )
    primary_sw_cat = (
        "editor"
        if (design_tools or pdf_editor_tools)
        else ("office" if office_tools else "")
    )

    summary_parts = [f"PDF belgesi ({page_count} sayfa, PDF {pdf_version}) iç yapı incelemesinden geçti."]
    if producer or creator:
        summary_parts.append(f"Kayıtlı yazılım bilgisi: {producer or creator}.")
    if logical_revisions > 1:
        summary_parts.append(f"Kayıt katmanı sayısı: {logical_revisions}.")
    if risk_reasons:
        summary_parts.append("Dikkat çeken bulgular: " + " ".join(risk_reasons))
    else:
        summary_parts.append("Belirgin bir düzenleme aracı, tarih çelişkisi veya ek kayıt katmanı izi bulunmadı.")

    elapsed = time.perf_counter() - t0
    peak_ram = get_peak_ram_mb()

    print(
        f"[DEBUG PDF] {filename} | ver={pdf_version} pages={page_count} | rev={logical_revisions} (unexp={unexplained_revisions}) | "
        f"enc={is_encrypted} lin={is_linearized} sig={signature_count} sig_full={sig_covers_whole_file} | "
        f"creator={creator or '-'} | producer={producer or '-'} | img_only={is_image_only_pdf} | "
        f"sw={primary_sw_name or '-'} | pts={risk_points} risk={risk_level} | time={elapsed:.2f}s | peak_ram={peak_ram:.1f}MB"
    )

    return {
        "file_type": "pdf",
        "mode_requested": mode,
        "detected_mode": "document",
        "sha256": sha256_hash,
        "is_manipulated": is_manipulated,
        "risk_level": risk_level,
        "risk_reasons": risk_reasons,
        "confidence": round(confidence, 4),
        "ela_score": embedded_img_result["ela_score"] if embedded_img_result else None,
        "ela_raw_score": embedded_img_result["ela_raw_score"] if embedded_img_result else None,
        "ela_q90": embedded_img_result["ela_q90"] if embedded_img_result else None,
        "ai_score": embedded_img_result["ai_score"] if embedded_img_result else None,
        "dl_ai_score": embedded_img_result["dl_ai_score"] if embedded_img_result else None,
        "fft_score": embedded_img_result["fft_score"] if embedded_img_result else None,
        "ela_hotspot_detected": embedded_img_result["ela_hotspot_detected"] if embedded_img_result else False,
        "copy_move_detected": embedded_img_result["copy_move_detected"] if embedded_img_result else False,
        "copy_move_matches": embedded_img_result["copy_move_matches"] if embedded_img_result else 0,
        "suspicious_regions": embedded_img_result["suspicious_regions"] if embedded_img_result else [],
        "editing_software_detected": bool(design_tools or pdf_editor_tools),
        "editing_software_name": primary_sw_name,
        "editing_software_category": primary_sw_cat,
        "exif_software": producer or creator,
        "camera_exif_detected": False,
        "metadata_ai_detected": has_ai_meta,
        "metadata_reason": meta_reason,
        "social_media_detected": False,
        "summary": " ".join(summary_parts),
        "heatmap_base64": embedded_img_result["heatmap_base64"] if embedded_img_result else None,
        "pdf_info": {
            "pdf_version": pdf_version,
            "page_count": page_count,
            "file_size_bytes": len(raw_bytes),
            "is_encrypted": is_encrypted,
            "is_linearized": is_linearized,
            "eof_count": eof_count,
            "logical_revisions": logical_revisions,
            "unexplained_revisions": unexplained_revisions,
            "creator": creator,
            "producer": producer,
            "author": author,
            "title": title,
            "creation_date_iso": create_dt.isoformat() if create_dt else "",
            "mod_date_iso": mod_dt.isoformat() if mod_dt else "",
            "creation_date_display": _format_dt_tr(create_dt),
            "mod_date_display": _format_dt_tr(mod_dt),
            "date_anomaly": date_anomaly,
            "date_modified_later": date_modified_later,
            "date_diff_minutes": date_diff_minutes,
            "all_creators": all_creators[:5],
            "all_producers": all_producers[:5],
            "xmp_creator_tool": xmp_creator_tool,
            "xmp_producer": xmp_producer,
            "xmp_history_tools": xmp_history_tools[:6],
            "has_producer_mismatch": has_producer_mismatch,
            "software_findings": software_findings[:10],
            "has_digital_signature": has_digital_signature,
            "signature_count": signature_count,
            "signature_covers_whole_file": sig_covers_whole_file,
            "bytes_after_signature": bytes_after_signature,
            "signer_names": signer_names,
            "has_javascript": has_javascript,
            "has_embedded_files": has_embedded_files,
            "has_annotations": has_annotations,
            "annotation_types": sorted(annot_types_found),
            "image_count": image_count,
            "has_selectable_text": has_selectable_text,
            "is_image_only_pdf": is_image_only_pdf,
            "embedded_jpeg_scanned": len(embedded_jpegs),
            "embedded_jpeg_software": embedded_jpeg_software,
            "positive_signals": positive_signals,
            "info_notes": info_notes,
        },
    }


# ---------------------------------------------------------
# 4. API ENDPOINT'LERİ
# ---------------------------------------------------------
@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {
        "status": "ok",
        "version": "4.0",
        "ela_model": True,
        "ai_model": ai_model is not None,
        "hybrid_detection": True,
        "software_trace_detection": True,
        "copy_move_detection": True,
        "region_localization": True,
        "pdf_analysis": True,
    }


@app.post("/analyze")
@app.post("/analyze-pdf")
async def analyze_file(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
):
    raw_bytes = await file.read(MAX_FILE_SIZE_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Boş dosya gönderildi.")
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Dosya boyutu çok büyük (maksimum 20 MB).",
        )

    filename = file.filename or "upload"
    content_type = (file.content_type or "").lower()
    is_pdf = (
        filename.lower().endswith(".pdf")
        or content_type == "application/pdf"
        or _is_valid_pdf_bytes(raw_bytes)
    )

    try:
        if is_pdf:
            if not _is_valid_pdf_bytes(raw_bytes):
                raise HTTPException(
                    status_code=400,
                    detail="Geçersiz veya bozuk PDF dosyası.",
                )
            return await run_in_threadpool(run_pdf_analysis_pipeline, raw_bytes, filename, mode)
        return await run_in_threadpool(run_analysis_pipeline, raw_bytes, filename, mode)
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="Geçersiz veya desteklenmeyen görsel/PDF dosyası.",
        )
    except Exception as exc:
        print(f"[ERROR] {filename} analiz hatası: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Dosya analiz edilirken sunucu tarafında bir hata oluştu.",
        )
