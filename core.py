"""Mera Watermark Remover core: free, offline removal of the visible Gemini / Veo sparkle watermark.

How it works
  1. FIND   the watermark in the bottom-right corner (template match against the known Gemini
            sparkle at many sizes, or a profile you taught it with `learn`).
  2. REMOVE exact "reverse alpha blending":  original = (pixel - alpha*255) / (1 - alpha)
            This is maths, not guessing, so detail underneath is restored.  A small per-frame
            "gain" search keeps it matched when the opacity differs a little.
  3. CHECK  if a visible imprint is still left, it falls back to inpainting that spot.
  Videos: the watermark is also learned from the video itself (it is the one thing that never
  moves), only the small corner patch is rebuilt and laid back over the untouched original, so the
  rest of the picture and the audio are not touched.

Needs: numpy, opencv-python-headless, Pillow, (imageio-ffmpeg if ffmpeg is not installed).
Written to run on Python 3.9+.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
OUTPUT = HERE / "output"
PROFILES = HERE / "profiles"
for _d in (OUTPUT, PROFILES):
    _d.mkdir(exist_ok=True)

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VID_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
FOUND_AT = 0.72       # high-pass template-match score needed to trust an automatic detection
HP_K = 0.25           # high-pass strength (sigma = size * HP_K) so smooth gradients cannot fake a match


class Cancelled(Exception):
    pass


class NotFound(Exception):
    pass


def kind_of(name):
    ext = Path(name).suffix.lower()
    return "image" if ext in IMG_EXT else "video" if ext in VID_EXT else None


def unique_out(name, folder=None):
    folder = Path(folder) if folder else OUTPUT
    folder.mkdir(parents=True, exist_ok=True)
    p = Path(name)
    base = folder / (p.stem + "_clean" + p.suffix)
    n = 2
    while base.exists():
        base = folder / ("%s_clean_%d%s" % (p.stem, n, p.suffix))
        n += 1
    return base


# ------------------------------------------------------------------ alpha maps
_TPL = {}


def _base(n):
    if n not in _TPL:
        im = np.array(Image.open(ASSETS / ("bg_%d.png" % n)).convert("RGB"), np.float32)
        _TPL[n] = np.clip(im.max(2) / 255.0, 0, 1).astype(np.float32)   # logo is white over black
    return _TPL[n]


def alpha_at(size):
    if size in (48, 96):
        return _base(size)
    interp = cv2.INTER_AREA if size < 96 else cv2.INTER_CUBIC
    return np.clip(cv2.resize(_base(96), (size, size), interpolation=interp), 0, 1).astype(np.float32)


def candidates():
    c = [("gemini-48", alpha_at(48)), ("gemini-96", alpha_at(96))]
    c += [("gemini-%d" % s, alpha_at(s)) for s in range(28, 113, 4) if s not in (48, 96)]
    for f in sorted(PROFILES.glob("*.npz")):
        z = np.load(str(f))
        c.append(("profile:" + f.stem, z["alpha"].astype(np.float32)))
    return c


def _hp_template(a):
    s = a.shape[0]
    sig = max(1.0, s * HP_K)
    pad = int(sig * 3) + 1
    big = np.zeros((a.shape[0] + 2 * pad, a.shape[1] + 2 * pad), np.float32)
    big[pad:pad + a.shape[0], pad:pad + a.shape[1]] = a
    t = big - cv2.GaussianBlur(big, (0, 0), sig, borderType=cv2.BORDER_CONSTANT)
    return np.ascontiguousarray(t[pad:pad + a.shape[0], pad:pad + a.shape[1]])


def _search(gray, win=330, top=1):
    """Template-match every candidate in the bottom-right window. Returns the best hit or None."""
    H, W = gray.shape
    wx, wy = min(win, W), min(win, H)
    sx, sy = W - wx, H - wy
    reg = np.ascontiguousarray(gray[sy:, sx:], np.float32)
    hits = []
    for name, a in candidates():
        h, w = a.shape
        if h >= reg.shape[0] or w >= reg.shape[1]:
            continue
        sig = max(1.0, h * HP_K)
        rh = reg - cv2.GaussianBlur(reg, (0, 0), sig, borderType=cv2.BORDER_REFLECT)
        res = np.nan_to_num(cv2.matchTemplate(rh, _hp_template(a), cv2.TM_CCOEFF_NORMED))
        _, mx, _, loc = cv2.minMaxLoc(res)
        hits.append({"score": float(mx), "method": name, "box": [sx + loc[0], sy + loc[1], w, h], "alpha": a})
    hits.sort(key=lambda d: -d["score"])
    if top > 1:
        return hits[:top]
    return hits[0] if hits else None


# ------------------------------------------------------------------ the maths
def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-6 else 0.0


def _restore(reg, alpha, gain):
    a = np.clip(alpha * gain, 0, 0.95)[..., None]
    return np.clip((reg - 255.0 * a) / (1.0 - a), 0, 255)


def best_gain(reg, alpha, g0=1.0, lo=0.75, hi=1.25, n=11):
    """Pick the opacity multiplier that leaves the least watermark imprint in the result."""
    m = alpha > 0.08
    if m.sum() < 30:
        return g0
    gray = reg.mean(2)
    best, bg = 9.0, g0
    for g in np.linspace(max(0.3, g0 + lo - 1), g0 + hi - 1, n):
        a = np.clip(alpha * g, 0, 0.95)
        r = (gray - 255.0 * a) / (1.0 - a)
        s = abs(_corr(r[m], alpha[m])) + 0.04 * abs(g - g0)
        if s < best:
            best, bg = s, float(g)
    return bg


def edge_cost(res, alpha):
    """How visible the logo outline still is: gradient of the result across the logo's edge.
    Too little removal leaves a bright outline, too much leaves a dark one; the true opacity is the minimum."""
    gray = np.ascontiguousarray(res.mean(2), dtype=np.float32)
    alpha = np.ascontiguousarray(alpha, dtype=np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ax = cv2.Sobel(alpha, cv2.CV_32F, 1, 0, ksize=3)
    ay = cv2.Sobel(alpha, cv2.CV_32F, 0, 1, ksize=3)
    n = np.hypot(ax, ay)
    band = n > 0.05
    if band.sum() < 10:
        return 99.0
    return float(np.abs((gx * ax + gy * ay) / (n + 1e-6))[band].mean())


def best_gain_edge(reg, alpha, lo=0.3, hi=1.3, n=41):
    gs = np.linspace(lo, hi, n)
    cs = [edge_cost(_restore(reg, alpha, g), alpha) for g in gs]
    k = int(np.argmin(cs))
    return float(gs[k]), float(cs[k])


def imprint(reg, alpha):
    """How much watermark shape is still visible (0 = none, 1 = fully)."""
    m = alpha > 0.08
    return abs(_corr(reg.mean(2)[m], alpha[m])) if m.sum() >= 30 else 0.0


def _inpaint(reg_rgb, mask):
    bgr = cv2.cvtColor(np.clip(reg_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32)


def _outline_mask(alpha):
    """Thin band along the logo's edge, where an exact removal can leave a faint line (image compression)."""
    a = np.ascontiguousarray(alpha, dtype=np.float32)
    n = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3))
    return cv2.dilate((n > 0.04).astype(np.uint8), np.ones((3, 3), np.uint8))


def _soften_outline(res, alpha):
    """Median-filter only the thin outline band: removes a faint line but keeps real edges crossing the logo."""
    m = _outline_mask(alpha).astype(bool)
    u8 = np.clip(res + 0.5, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(cv2.medianBlur(u8, 5), 3).astype(np.float32)
    out = res.copy()
    out[m] = 0.35 * res[m] + 0.65 * med[m]
    return out


def _mask_from_alpha(alpha):
    m = (alpha > 0.02).astype(np.uint8)
    return cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=1)


# ------------------------------------------------------------------ learning a watermark
def learn_alpha(stack, pct=8, prior=None):
    """stack: K x h x w float32 grey crops of the bottom-right corner from K different pictures
    / frames. The logo is the one thing that is the same in all of them, so the low percentile
    shows it lifted above a smooth background. Returns (alpha_map_h_x_w, [x,y,w,h]) or None."""
    K, h, w = stack.shape
    L = np.percentile(stack, pct, axis=0).astype(np.float32)
    d = L - cv2.GaussianBlur(L, (0, 0), 10)
    d = np.clip(d, 0, None)
    if d.max() < 8:
        return None
    if prior is not None:          # only look near where the known sparkle template matched
        px, py, pw_, ph_ = prior
        win = np.zeros((h, w), np.float32)
        win[max(0, py - 14):py + ph_ + 14, max(0, px - 14):px + pw_ + 14] = 1
        d = d * win
        if d.max() < 8:
            return None
    m = (d > max(5.0, d.max() * 0.22)).astype(np.uint8)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=2)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
    pad = 3
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    if not (20 <= x1 - x0 <= 150 and 20 <= y1 - y0 <= 150):
        return None
    # smooth background plane fitted on a ring just outside the box
    ring = np.zeros((h, w), bool)
    ring[max(0, y0 - 8):min(h, y1 + 8), max(0, x0 - 8):min(w, x1 + 8)] = True
    ring[y0:y1, x0:x1] = False
    ys, xs = np.nonzero(ring)
    if len(ys) < 40:
        return None
    A = np.c_[xs, ys, np.ones(len(xs))]
    coef, *_ = np.linalg.lstsq(A, L[ys, xs], rcond=None)
    gy, gx = np.mgrid[y0:y1, x0:x1]
    base = coef[0] * gx + coef[1] * gy + coef[2]
    if base.mean() > 205:
        return None            # background too bright to separate a white logo from it
    a = np.clip((L[y0:y1, x0:x1] - base) / (255.0 - base), 0, 0.95).astype(np.float32)
    a[a < 0.03] = 0
    if a.max() < 0.12:
        return None
    # refine: remove the logo with this estimate, look at what bump is still left, correct for it
    boxes = stack[:, y0:y1, x0:x1]
    Lfull = np.percentile(stack, pct, axis=0)
    coef2, *_ = np.linalg.lstsq(A, Lfull[ys, xs], rcond=None)
    base2 = coef2[0] * gx + coef2[1] * gy + coef2[2]
    for _ in range(3):
        am = np.clip(a, 0, 0.95)[None]
        L2 = np.percentile(np.clip((boxes - 255.0 * am) / (1.0 - am), 0, 255), pct, axis=0)
        delta = np.clip((L2 - base2) / (255.0 - base2), -0.15, 0.15)
        a = np.clip(a + 0.8 * delta * (a > 0.02), 0, 0.95).astype(np.float32)
    a[a < 0.03] = 0
    return a, [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


def learn_profile(paths, name=None, progress=None):
    """Teach the tool a watermark layout from >= 6 images made at the same size (e.g. a new
    Gemini version). Saves profiles/<name>.npz. Returns a short report string."""
    items = []
    for p in paths:
        try:
            g = np.array(Image.open(p).convert("L"), np.float32)
            items.append(g)
        except Exception:
            pass
    if len(items) < 6:
        raise ValueError("Need at least 6 images (the more the better, 15-30 is ideal).")
    sizes = {}
    for g in items:
        sizes.setdefault(g.shape, []).append(g)
    shape, group = max(sizes.items(), key=lambda kv: len(kv[1]))
    if len(group) < 6:
        raise ValueError("Need at least 6 images with the same pixel size (found at most %d)." % len(group))
    H, W = shape
    win = min(330, H, W)
    stack = np.stack([g[H - win:, W - win:] for g in group])
    r = learn_alpha(stack)
    if r is None:
        raise ValueError("Could not isolate a watermark. Use pictures with different, not-too-bright "
                         "backgrounds, all made in the same Gemini version.")
    a, (x, y, w, h) = r
    name = name or "learned_%dx%d" % (W, H)
    np.savez(str(PROFILES / (name + ".npz")), alpha=a)
    return "Learned '%s' from %d images: logo %dx%d px, %d px from the right, %d px from the bottom." % (
        name, len(group), w, h, win - (x + w), win - (y + h))


# ------------------------------------------------------------------ images
def detect_image(path):
    im = Image.open(path).convert("RGB")
    rgb = np.array(im, np.float32)
    gray = np.array(im.convert("L"), np.float32)
    info = {"kind": "image", "width": im.width, "height": im.height, "found": False, "score": 0.0,
            "method": None, "box": None}
    hits = _search(gray, top=4)
    if not hits:
        return info, None
    top = hits[0]["score"]
    best, best_adj, best_g, best_c = hits[0], 1e9, 1.0, 99.0
    for h in hits:
        if h["score"] < max(0.5, top * 0.85):
            continue
        x, y, w, hh = h["box"]
        g, c = best_gain_edge(rgb[y:y + hh, x:x + w], h["alpha"])
        adj = c * (1.0 + abs(g - 1.0))            # prefer a map that fits at about its own opacity
        if adj < best_adj:
            best, best_adj, best_g, best_c = h, adj, g, c
    info.update(score=round(best["score"], 3), method=best["method"], box=best["box"],
                found=best["score"] >= FOUND_AT, gain=best_g, edge_cost=round(best_c, 1))
    return info, best["alpha"]


def process_image(src, out, opts, progress, cancelled):
    mode = opts.get("mode", "auto")
    region = opts.get("region")
    im = Image.open(src)
    fmt = (im.format or "PNG").upper()
    a_ch = im.getchannel("A") if im.mode in ("RGBA", "LA") else None
    icc = im.info.get("icc_profile")
    rgb = np.array(im.convert("RGB"), np.float32)
    H, W = rgb.shape[:2]
    progress(10, "Looking for the watermark")
    report = {}
    if region:
        x, y, w, h = [int(v) for v in region]
        x, y = max(0, min(x, W - 1)), max(0, min(y, H - 1))
        w, h = max(1, min(w, W - x)), max(1, min(h, H - y))
        pad = 12
        px0, py0, px1, py1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        mask = np.zeros((py1 - py0, px1 - px0), np.uint8)
        mask[y - py0:y - py0 + h, x - px0:x - px0 + w] = 1
        rgb[py0:py1, px0:px1] = _inpaint(rgb[py0:py1, px0:px1], mask)
        report = {"method": "inpaint (your region)", "box": [x, y, w, h]}
    else:
        info, alpha = detect_image(src)
        if not info["found"]:
            raise NotFound("No known Gemini watermark found (best match %.2f). Draw a box around it "
                           "and use Inpaint, or teach the tool a new layout with `learn`." % info["score"])
        x, y, w, h = info["box"]
        reg = rgb[y:y + h, x:x + w].copy()
        if mode == "inpaint":
            rgb[y:y + h, x:x + w] = _inpaint(reg, _mask_from_alpha(alpha))
            report = {"method": "inpaint", "box": info["box"], "score": info["score"]}
        else:
            progress(40, "Reversing the watermark")
            g = info["gain"]                                   # opacity differs between Gemini versions
            res = _restore(reg, alpha, g)
            left = imprint(res, alpha)
            method = info["method"] + " (exact)"
            if left > 0.35 or info["edge_cost"] > 45:      # still visible -> clean the spot by inpainting instead
                res = _inpaint(reg, _mask_from_alpha(alpha))
                method = info["method"] + " -> inpaint fallback"
            else:
                res = _soften_outline(res, alpha)              # blend away any faint edge line
            rgb[y:y + h, x:x + w] = res
            report = {"method": method, "box": info["box"], "score": info["score"], "gain": round(g, 2),
                      "imprint_left": round(left, 2)}
    progress(80, "Saving")
    out_im = Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8), "RGB")
    if a_ch is not None:
        out_im.putalpha(a_ch)
    kw = {}
    if icc:
        kw["icc_profile"] = icc
    ext = Path(out).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        out_im = out_im.convert("RGB")
        kw.update(quality=96, subsampling=0)
    elif ext == ".webp":
        kw.update(quality=96, method=4)
    out_im.save(str(out), **kw)
    progress(100, "Done")
    return report


# ------------------------------------------------------------------ video
def ffmpeg_exe():
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise RuntimeError("ffmpeg not found. Install it (brew install ffmpeg) or run: pip install imageio-ffmpeg")


def probe(src):
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(src)], capture_output=True, text=True)
    s = r.stderr
    v = re.search(r"Video:(.*)", s)
    if not v:
        raise ValueError("Could not read this video.")
    vl = v.group(1)
    wh = re.search(r"[, ](\d{2,5})x(\d{2,5})", vl)
    fps = re.search(r"([\d.]+) fps", vl) or re.search(r"([\d.]+) tbr", vl)
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", s)
    dur = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)) if d else 0.0
    W, H = int(wh.group(1)), int(wh.group(2))
    fps = float(fps.group(1)) if fps else 24.0
    matrix = "bt709" if "bt709" in vl else "bt601" if re.search(r"smpte170m|bt470bg", vl) else ("bt709" if H >= 720 else "bt601")
    rng = "pc" if ("yuvj" in vl or re.search(r"\(pc[,)]", vl)) else "tv"
    return {"width": W, "height": H, "fps": fps, "duration": dur, "frames": max(1, int(round(dur * fps))),
            "matrix": matrix, "range": rng, "audio": "Audio:" in s, "rotated": "rotate" in s.lower()}


def _decode_cmd(src, info, crop=None, fps=None):
    vf = []
    if fps:
        vf.append("fps=%s" % fps)
    if crop:
        vf.append("crop=%d:%d:%d:%d" % (crop[2], crop[3], crop[0], crop[1]))
    vf.append("scale=in_color_matrix=%s:in_range=%s:out_range=pc:flags=accurate_rnd+full_chroma_int"
              % (info["matrix"], info["range"]))
    return [ffmpeg_exe(), "-v", "error", "-i", str(src), "-an", "-vf", ",".join(vf),
            "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]


def _read_frames(cmd, w, h, limit=None):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = w * h * 3
    out = []
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        out.append(np.frombuffer(b, np.uint8).reshape(h, w, 3).copy())
        if limit and len(out) >= limit:
            break
    p.kill()
    p.wait()
    return out


def detect_video(src, info=None, samples=36):
    info = info or probe(src)
    W, H = info["width"], info["height"]
    cw, ch = min(360, W // 3), min(360, H // 3)
    ox, oy = W - cw, H - ch
    rate = max(0.2, samples / max(info["duration"], 0.5))
    frames = _read_frames(_decode_cmd(src, info, (ox, oy, cw, ch), "%.4f" % rate), cw, ch, samples + 4)
    res = {"kind": "video", "width": W, "height": H, "found": False, "score": 0.0, "method": None,
           "box": None, "frames": info["frames"], "fps": info["fps"], "duration": info["duration"]}
    if len(frames) < 4:
        return res, None, None
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames])
    low = np.percentile(grays, 8, axis=0).astype(np.float32)
    b = _search(low, win=min(cw, ch))
    motion = float(grays.std(axis=0).mean())
    prior = b["box"] if (b and b["score"] >= 0.6) else None
    learned = learn_alpha(grays, prior=prior) if motion >= 6 else None
    cands = []                                    # (alpha, box in crop coords, label)
    if learned is not None:
        a, lb = learned
        cands.append((a, lb, "learned from this video"))
    if b and b["score"] >= 0.6:
        cands.append((b["alpha"], b["box"], b["method"]))
    alpha, box, method, best_left = None, None, None, 9.0
    for a, (cx_, cy_, cw_, ch_), label in cands:           # keep the one that leaves less watermark
        lefts = []
        for g_ in grays[:: max(1, len(grays) // 14)]:
            reg = g_[cy_:cy_ + ch_, cx_:cx_ + cw_][..., None]
            gg = best_gain(reg, a, 1.0, 0.85, 1.15, 13)
            lefts.append(imprint(_restore(reg, a, gg), a))
        left = float(np.mean(lefts))
        if left < best_left - 0.01:
            best_left, alpha, box, method = left, a, [ox + cx_, oy + cy_, cw_, ch_], label
    res["score"] = round(b["score"], 3) if b else 0.0
    if alpha is not None:
        res["found"] = bool((b and b["score"] >= FOUND_AT) or (float(alpha.max()) >= 0.25 and best_left < 0.35))
        res["imprint_left"] = round(best_left, 2)
    if res["found"]:
        res.update(method=method, box=box)
    return res, alpha, (ox, oy, cw, ch)


def process_video(src, out, opts, progress, cancelled):
    info = probe(src)
    W, H = info["width"], info["height"]
    mode = opts.get("mode", "auto")
    region = opts.get("region")
    progress(2, "Looking for the watermark")
    if region:
        x, y, w, h = [int(v) for v in region]
        x, y = max(0, min(x, W - 2)), max(0, min(y, H - 2))
        w, h = max(2, min(w, W - x)), max(2, min(h, H - y))
        alpha, method, score = None, "inpaint (your region)", 0.0
    else:
        det, alpha, _ = detect_video(src, info)
        if not det["found"]:
            raise NotFound("No Gemini/Veo watermark found in this video (best match %.2f). Draw a box "
                           "around it and use Inpaint." % det["score"])
        x, y, w, h = det["box"]
        method, score = det["method"], det["score"]
    pad = 8
    px0, py0 = max(0, x - pad) & ~1, max(0, y - pad) & ~1
    px1, py1 = min(W, x + w + pad), min(H, y + h + pad)
    pw, ph = (px1 - px0) & ~1, (py1 - py0) & ~1
    # per-pixel alpha / mask in patch coordinates
    A = np.zeros((ph, pw), np.float32)
    if alpha is not None:
        ay, ax = y - py0, x - px0
        sh, sw = alpha.shape
        ys, xs = max(0, ay), max(0, ax)
        ye, xe = min(ph, ay + sh), min(pw, ax + sw)
        A[ys:ye, xs:xe] = alpha[ys - ay:ye - ay, xs - ax:xe - ax]
        mask = _mask_from_alpha(A)
    else:
        mask = np.zeros((ph, pw), np.uint8)
        mask[y - py0:y - py0 + h, x - px0:x - px0 + w] = 1
    use_alpha = alpha is not None and mode != "inpaint"
    soft = cv2.GaussianBlur(cv2.dilate(mask, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.2)
    soft = np.clip(soft * 1.6, 0, 1)              # alpha channel of the patch laid over the original

    ff = ffmpeg_exe()
    m, rg = info["matrix"], info["range"]
    graph = ("[1:v]format=bgra,scale=out_color_matrix=%s:out_range=%s:flags=accurate_rnd+full_chroma_int,"
             "format=yuva420p[p];[0:v][p]overlay=%d:%d:eof_action=pass:format=yuv420[v]") % (m, rg, px0, py0)
    enc_cmd = [ff, "-v", "error", "-y", "-i", str(src),
               "-f", "rawvideo", "-pix_fmt", "bgra", "-s", "%dx%d" % (pw, ph), "-r", "%.5f" % info["fps"], "-i", "pipe:0",
               "-filter_complex", graph, "-map", "[v]", "-map", "0:a?",
               "-c:v", "libx264", "-preset", opts.get("preset", "veryfast"), "-crf", str(opts.get("crf", 14)),
               "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out)]
    err = tempfile.TemporaryFile()
    dec = subprocess.Popen(_decode_cmd(src, info, (px0, py0, pw, ph)), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=err)
    nbytes = pw * ph * 3
    g_prev, gains, i, total = 1.0, [], 0, info["frames"]
    inp = 0
    try:
        while True:
            if cancelled():
                raise Cancelled()
            b = dec.stdout.read(nbytes)
            if len(b) < nbytes:
                break
            bgr = np.frombuffer(b, np.uint8).reshape(ph, pw, 3)
            rgb = bgr[..., ::-1].astype(np.float32)
            if use_alpha:
                # the learned map already has this video's real opacity, so only allow a small,
                # smoothed correction (fades, compression) around 1.0
                g = best_gain(rgb, A, 1.0, 0.94, 1.06, 7)
                g = 0.85 * g_prev + 0.15 * g
                g_prev = g
                res = _restore(rgb, A, g)
                if imprint(res, A) > 0.45:
                    inp += 1
                    res = _inpaint(rgb, mask)
                gains.append(g)
            else:
                res = _inpaint(rgb, mask)
            outb = np.empty((ph, pw, 4), np.uint8)
            outb[..., :3] = np.clip(res + 0.5, 0, 255).astype(np.uint8)[..., ::-1]
            outb[..., 3] = (soft * 255).astype(np.uint8)
            enc.stdin.write(outb.tobytes())
            i += 1
            if i % 12 == 0:
                progress(5 + 90 * min(i, total) / total, "Frame %d / %d" % (i, total))
        enc.stdin.close()
        enc.wait()
        dec.wait()
        if enc.returncode != 0:
            err.seek(0)
            raise RuntimeError("ffmpeg failed: " + err.read().decode("utf-8", "ignore")[-400:])
    except BaseException:
        for p in (dec, enc):
            try:
                p.kill()
            except Exception:
                pass
        try:
            Path(out).unlink()
        except Exception:
            pass
        raise
    progress(100, "Done")
    if use_alpha and not region and method.startswith("learned") and det.get("imprint_left", 1) < 0.1:
        # a clean, well-measured watermark: keep it so images of the same layout use the true opacity
        np.savez(str(PROFILES / ("video_%dx%d.npz" % (W, H))), alpha=alpha.astype(np.float32))
    rep = {"method": method + (" (exact)" if use_alpha else " (inpaint)"), "box": [x, y, w, h], "score": score,
           "frames": i}
    if gains:
        rep["gain_avg"] = round(float(np.mean(gains)), 2)
        rep["inpaint_fallback_frames"] = inp
    return rep


# ------------------------------------------------------------------ public entry points
def analyse(path):
    k = kind_of(path)
    if k == "image":
        info, _ = detect_image(path)
        return info
    if k == "video":
        info, _, _ = detect_video(path)
        return info
    raise ValueError("Unsupported file type.")


def remove(src, out, opts, progress, cancelled):
    k = kind_of(src)
    if k == "image":
        return process_image(src, out, opts, progress, cancelled)
    if k == "video":
        return process_video(src, out, opts, progress, cancelled)
    raise ValueError("Unsupported file type.")


def crop_preview(path, size=320):
    """Bottom-right corner picture for the region picker. Returns (jpeg_bytes, x0, y0, w, h)."""
    if kind_of(path) == "image":
        im = Image.open(path).convert("RGB")
    else:
        info = probe(path)
        t = min(1.0, info["duration"] / 3)
        r = subprocess.run([ffmpeg_exe(), "-v", "error", "-ss", "%.2f" % t, "-i", str(path), "-frames:v", "1",
                            "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
        import io
        im = Image.open(io.BytesIO(r.stdout)).convert("RGB")
    W, H = im.size
    cw, ch = min(size, W), min(size, H)
    x0, y0 = W - cw, H - ch
    import io
    buf = io.BytesIO()
    im.crop((x0, y0, W, H)).save(buf, "JPEG", quality=90)
    return buf.getvalue(), x0, y0, cw, ch
