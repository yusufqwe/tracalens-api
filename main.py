import gc
import io
import os
import time
import zlib
import base64
import hashlib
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


app = FastAPI(title="TracaLens API v3.8 (Low-RAM + Software Trace + Copy-Move + Regions)")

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
    ai_model = build_ai_effnet().to(device)
    ai_model.load_state_dict(torch.load(AI_MODEL_PATH, map_location=device))
    ai_model.eval()
    print("✅ AI-Generated modeli yüklendi: tracalens_model_ai.pth")
else:
    print("ℹ️ tracalens_model_ai.pth bulunamadı, sadece ELA + Hibrit analiz çalışacak.")

gc.collect()
print(f"ℹ️ Başlangıç tepe RAM: {get_peak_ram_mb():.1f} MB")

img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------
# 2. YARDIMCI ANALİZ FONKSİYONLARI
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
            if marker in (0xD9, 0xDA):  # EOI veya SOS (piksel verisi başlangıcı)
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

    # Ham fark istatistiklerini 512 px alt-örneklemeyle (minimum RAM) hesapla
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
        ela_mean < 20.0 and ela_std < 16.0 and not has_local_hotspot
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
    kopyala-yapıştır (klonlama) izlerini arar; tekrarlanan doku/fayans/yazı için muhafazakârdır.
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

    # Birbirinden farklı 4+ güçlü küme genelde tekrarlayan doku/ızgara/yazı demektir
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
        "google ai", "imagen", "openai", "chatgpt", "midjourney",
        "dall-e", "firefly", "stable diffusion", "ai generated", "flux",
    ]
    combined = f"{make} {model}".strip()
    if any(kw in combined.lower() for kw in ai_keywords):
        return False, ""

    camera_param_count = 0
    try:
        sub_ifd = exif.get_ifd(0x8769) or {}
        for tag in (33434, 33437, 34855, 37386):  # ExposureTime, FNumber, ISO, FocalLength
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
            low_sw = exif_software_raw.lower()
            for sig, label, cat in EDITING_SOFTWARE_SIGNATURES:
                if sig.decode("ascii") in low_sw:
                    return True, label, cat, exif_software_raw
            if "photoshop" in low_sw:
                return True, "Adobe Photoshop", "editor", exif_software_raw
    except Exception:
        pass

    # Sadece gerçek meta veri bloklarında tara (APP13 'Photoshop 3.0' kapsayıcısı hariç)
    for sig, label, cat in EDITING_SOFTWARE_SIGNATURES:
        if sig in meta_bytes:
            return True, label, cat, exif_software_raw

    return False, "", "", exif_software_raw


def check_ai_metadata_signature(meta_bytes: bytes, image: Image.Image) -> tuple[bool, str]:
    """Gerçek meta veri blokları ve EXIF içinde yapay zekâ dijital imzalarını tarar."""
    signatures = {
        b"c2pa": "C2PA Dijital İçerik Kimliği",
        b"synthid": "Google SynthID / Imagen İzleri",
        b"made with google ai": "Google AI Üretimi",
        b"trainedalgorithmicmedia": "IPTC AI-Üretimi Etiketi",
        b"openai": "OpenAI / ChatGPT Üretimi",
        b"chatgpt": "ChatGPT Görsel Üretimi",
        b"midjourney": "Midjourney",
        b"dall-e": "DALL-E",
        b"stable diffusion": "Stable Diffusion",
        b"firefly": "Adobe Firefly",
        b"flux ai": "Flux AI",
        b"flux.1": "Flux AI",
    }
    for sig, label in signatures.items():
        if sig in meta_bytes:
            return True, label

    if b"jumb" in meta_bytes and any(tok in meta_bytes for tok in (b"c2pa", b"c2ma", b"c2cl", b"iptc")):
        return True, "JUMBF/C2PA Meta Verisi"

    exif_keywords = [
        "google ai", "imagen", "openai", "chatgpt", "midjourney",
        "dall-e", "firefly", "stable diffusion", "ai generated",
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
    """En-boy oranını bozmadan merkezden 512x512 kırparak FFT, Laplacian ve gürültü ölçer."""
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

    score = 0.0
    if ratio < 0.56:
        score += 0.25
    if lap_var < 150.0:
        score += 0.20
    if noise_std < 3.5:
        score += 0.30

    print(
        f"[DEBUG FFT] ratio={ratio:.3f} | lap_var={lap_var:.1f} | "
        f"noise_std={noise_std:.2f} | fft_score={score:.2f}"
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
    """512 MB ücretsiz sunucu sınırına uygun, düşük bellek tüketimli analiz hattı."""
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

        # Yüksek çözünürlüklü JPEG'leri tam boyutta RAM'e açmadan doğrudan küçülterek decode et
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

    # --- ELA Kararı (Moda göre kalibrasyon) ---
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
        ela_threshold = 0.78 if is_social else 0.72
        is_ela_fake = ela_score >= ela_threshold

    # --- Birleşik AI Skoru ---
    if has_ai_meta:
        ai_score = max(0.95, dl_ai_score)
        is_ai_fake = True
    elif ai_model is not None:
        if detected_mode == "document" and dl_ai_score < 0.50:
            # Düz beyaz belge arka planları FFT gürültüsünü yapay olarak düşürebilir
            ai_score = dl_ai_score
        elif dl_ai_score < 0.20 and fft_score < 0.90:
            ai_score = (0.75 * dl_ai_score) + (0.25 * fft_score)
        else:
            blended = (0.70 * dl_ai_score) + (0.30 * fft_score)
            ai_score = max(dl_ai_score, blended) if dl_ai_score >= 0.75 else blended

        if has_camera_exif and dl_ai_score < 0.40:
            ai_score *= 0.65

        ai_score = float(np.clip(ai_score, 0.0, 1.0))
        is_ai_fake = ai_score >= 0.65
    else:
        ai_score = 0.0 if detected_mode == "document" else fft_score * (0.65 if has_camera_exif else 1.0)
        is_ai_fake = ai_score >= 0.70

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
        risk_reasons.append(f"Görsel içinde kopyalanıp başka yere yapıştırılmış olabilecek benzer bölgeler bulundu ({copy_move_matches} eşleşme).")
    if has_edit_sw:
        if edit_sw_cat == "editor":
            risk_reasons.append(f"Dosya bir tasarım/düzenleme programıyla kaydedilmiş ({edit_sw_name}).")
        elif edit_sw_cat == "retouch":
            risk_reasons.append(f"Dosyada rötuş/düzenleme uygulaması izi bulundu ({edit_sw_name}).")
        else:
            risk_reasons.append(f"Dosyada renk/ton düzenleme aracı izi bulundu ({edit_sw_name}).")

    if is_manipulated:
        risk_level = "high"
    elif has_edit_sw or spatial["has_local_hotspot"]:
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
        fake_risk = (0.60 * ela_score) + (0.40 * ai_score)
        confidence = float(np.clip(1.0 - (fake_risk * 0.65), 0.55, 0.98))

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
        parts.append("Not: Sosyal medya/yeniden sıkıştırma izi algılandığı için ELA eşiği toleranslı tutuldu.")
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
    else:
        parts.append("Görsel büyük olasılıkla orijinal görünüyor.")

    elapsed = time.perf_counter() - t0
    peak_ram = get_peak_ram_mb()

    print(
        f"[DEBUG] {filename} | mode={detected_mode} | orig={orig_w}x{orig_h} | "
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
# 3. API ENDPOINT'LERİ
# ---------------------------------------------------------
@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {
        "status": "ok",
        "version": "3.8",
        "ela_model": True,
        "ai_model": ai_model is not None,
        "hybrid_detection": True,
        "software_trace_detection": True,
        "copy_move_detection": True,
        "region_localization": True,
    }


@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
):
    raw_bytes = await file.read(MAX_FILE_SIZE_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Boş dosya gönderildi.")
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Görsel boyutu çok büyük (maksimum 20 MB).",
        )

    filename = file.filename or "upload.jpg"
    try:
        return await run_in_threadpool(run_analysis_pipeline, raw_bytes, filename, mode)
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="Geçersiz veya desteklenmeyen görsel dosyası.",
        )
    except Exception as exc:
        print(f"[ERROR] {filename} analiz hatası: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Görsel analiz edilirken sunucu tarafında bir hata oluştu.",
        )
