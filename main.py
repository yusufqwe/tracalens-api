import gc
import io
import os
import time
import base64
import numpy as np
import cv2
from PIL import Image, ImageChops, ImageEnhance, ImageOps, UnidentifiedImageError

import torch
import torch.nn as nn
from torchvision import models, transforms

from fastapi import FastAPI, File, HTTPException, UploadFile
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


def get_peak_ram_mb() -> float:
    """Linux üzerinde sürecin ulaştığı tepe RAM kullanımını MB olarak döner."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return -1.0


app = FastAPI(title="TracaLens API v3.7 (512MB Ultra Low-RAM - Native q90 ELA + Calibrated FFT)")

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


def compute_ela_and_spatial(image: Image.Image, quality: int = 90) -> tuple[Image.Image, dict, int]:
    """
    Eğitimdeki (quality=90, max_diff ölçekleme) ELA dönüşümünü yapar ve
    tam boyutlu NumPy dizisi açmadan uzamsal metrikleri hesaplar.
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

    del ela_arr, ela_gray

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
    return ela_img, spatial, int(max_diff)


def detect_social_media_hint(image: Image.Image, raw_bytes: bytes, filename: str) -> bool:
    name = (filename or "").lower()
    if any(k in name for k in ["whatsapp", "wa0", "insta", "ig_", "fb_img", "telegram"]):
        return True
    exif = image.getexif()
    w, h = image.size
    if len(exif) == 0 and max(w, h) <= 1600 and len(raw_bytes) < 500_000:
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


def check_ai_metadata_signature(raw_bytes: bytes, image: Image.Image) -> tuple[bool, str]:
    """Dosya içindeki C2PA / XMP / EXIF yapay zekâ imzalarını tarar (dosya adından bağımsız)."""
    header_slice = raw_bytes[:200_000].lower()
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
        b"flux": "Flux AI",
    }
    for sig, label in signatures.items():
        if sig in header_slice:
            return True, label

    if b"jumb" in header_slice and any(tok in header_slice for tok in (b"c2pa", b"c2ma", b"c2cl", b"iptc")):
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


def run_analysis_pipeline(raw_bytes: bytes, filename: str) -> dict:
    """512 MB ücretsiz sunucu sınırına uygun, düşük bellek tüketimli analiz hattı."""
    t0 = time.perf_counter()

    with Image.open(io.BytesIO(raw_bytes)) as orig_img:
        is_social = detect_social_media_hint(orig_img, raw_bytes, filename)
        has_ai_meta, meta_reason = check_ai_metadata_signature(raw_bytes, orig_img)
        has_camera_exif, camera_info = detect_camera_exif(orig_img)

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

    # In-place küçültme (ekstra tam boyutlu kopya oluşturmaz)
    pil_img.thumbnail((ELA_MAX_SIDE, ELA_MAX_SIDE), Image.Resampling.LANCZOS)

    # --- KATMAN 3A: q=90 ELA ---
    main_ela_img, spatial, max_diff = compute_ela_and_spatial(pil_img, quality=90)

    with torch.inference_mode():
        t90 = img_transform(main_ela_img).unsqueeze(0).to(device)
        ela_raw_score = float(torch.sigmoid(ela_model(t90)).item())
        del t90

    heatmap_b64 = generate_ela_heatmap_base64(main_ela_img, max_side=600)
    main_ela_img.close()
    del main_ela_img
    gc.collect()

    # --- KATMAN 2 & 3B: Küçültülmüş görselle FFT ve AI modeli ---
    pil_img.thumbnail((WORK_MAX_SIDE, WORK_MAX_SIDE), Image.Resampling.LANCZOS)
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

    # --- ELA Kararı ---
    ela_score = ela_raw_score
    low_variance_note = False
    if has_camera_exif and not has_ai_meta and spatial["is_uniform_ela"]:
        ela_score = ela_raw_score * 0.45
        low_variance_note = True

    ela_threshold = 0.78 if is_social else 0.72
    is_ela_fake = ela_score >= ela_threshold

    # --- Birleşik AI Skoru ---
    if has_ai_meta:
        ai_score = max(0.95, dl_ai_score)
        is_ai_fake = True
    elif ai_model is not None:
        if dl_ai_score < 0.20 and fft_score < 0.90:
            ai_score = (0.75 * dl_ai_score) + (0.25 * fft_score)
        else:
            blended = (0.70 * dl_ai_score) + (0.30 * fft_score)
            ai_score = max(dl_ai_score, blended) if dl_ai_score >= 0.75 else blended

        if has_camera_exif and dl_ai_score < 0.40:
            ai_score *= 0.65

        ai_score = float(np.clip(ai_score, 0.0, 1.0))
        is_ai_fake = ai_score >= 0.65
    else:
        ai_score = fft_score * (0.65 if has_camera_exif else 1.0)
        is_ai_fake = ai_score >= 0.70

    # --- Genel Karar ve Güven Skoru ---
    is_manipulated = is_ela_fake or is_ai_fake
    if has_ai_meta:
        confidence = 0.96
    elif is_manipulated:
        confidence = max(ela_score if is_ela_fake else 0.0, ai_score if is_ai_fake else 0.0)
    else:
        fake_risk = (0.60 * ela_score) + (0.40 * ai_score)
        confidence = float(np.clip(1.0 - (fake_risk * 0.65), 0.55, 0.98))

    # --- Özet Metni ---
    parts = [f"Görsel ({orig_w}x{orig_h} px) Hibrit Analiz (ELA q90 + FFT + C2PA + EfficientNet-B0) ile incelendi."]
    if low_variance_note:
        parts.append(
            f"Montaj skoru: %{ela_score*100:.1f} (ham q90: %{ela_raw_score*100:.1f}, eşik: %{int(ela_threshold*100)})."
        )
    else:
        parts.append(f"Montaj skoru: %{ela_score*100:.1f} (eşik: %{int(ela_threshold*100)}).")
    parts.append(f"AI skoru: %{ai_score*100:.1f} (DL: %{dl_ai_score*100:.1f}, FFT: %{fft_score*100:.1f}).")

    if has_ai_meta:
        parts.append(f"Kritik bulgu: Dosyada yapay zekâ dijital imzası tespit edildi ({meta_reason}).")
    elif has_camera_exif:
        parts.append(f"Kamera EXIF verisi doğrulandı ({camera_info}).")

    if low_variance_note:
        parts.append("Not: ELA haritası tekdüze (yerel montaj odağı yok) ve kamera EXIF verisi mevcut olduğu için skor dengelendi.")
    if is_social:
        parts.append("Not: Sosyal medya/yeniden sıkıştırma izi algılandığı için ELA eşiği toleranslı tutuldu.")

    if has_ai_meta:
        parts.append("Görselin yapay zekâ tarafından üretilmiş olma ihtimali çok yüksek.")
    elif is_ai_fake and is_ela_fake:
        parts.append("Görselde hem yapay zekâ üretimi hem de manipülasyon izleri tespit edildi.")
    elif is_ai_fake:
        parts.append("Görselde yapay zekâ üretimi izleri tespit edildi.")
    elif is_ela_fake:
        parts.append("Görselde kes-yapıştır / montaj kaynaklı manipülasyon şüphesi tespit edildi.")
    else:
        parts.append("Görsel büyük olasılıkla orijinal görünüyor.")

    elapsed = time.perf_counter() - t0
    peak_ram = get_peak_ram_mb()

    print(
        f"[DEBUG] {filename} | orig={orig_w}x{orig_h} | "
        f"exif_cam={has_camera_exif} ({camera_info or '-'}) | social={is_social} | "
        f"dl_ai={dl_ai_score:.4f} (logit={ai_logit:.2f}) fft={fft_score:.2f} ai_final={ai_score:.3f} | "
        f"ela_q90={ela_raw_score:.3f} ela_final={ela_score:.3f} max_diff={max_diff} | "
        f"mean={spatial['ela_mean']:.2f} std={spatial['ela_std']:.2f} p99={spatial['ela_p99']:.1f} "
        f"raw_mean={spatial['raw_mean']:.2f} raw_p99={spatial['raw_p99']:.1f} | "
        f"blk_med={spatial['block_median']:.1f} blk_p95={spatial['block_p95']:.1f} "
        f"spread={spatial['block_spread']:.2f} hotspot={spatial['has_local_hotspot']} "
        f"uniform={spatial['is_uniform_ela']} | meta={has_ai_meta} | "
        f"time={elapsed:.2f}s | peak_ram={peak_ram:.1f}MB"
    )

    return {
        "is_manipulated": is_manipulated,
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
        "ela_model": True,
        "ai_model": ai_model is not None,
        "hybrid_detection": True,
    }


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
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
        return await run_in_threadpool(run_analysis_pipeline, raw_bytes, filename)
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
