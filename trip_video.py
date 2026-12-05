"""
trip_video.py - turn a trip folder of photos and videos into ONE short highlight video.

Used by Local AI (the "Trip video" panel). The AI is the vision model in LM Studio.
Can also run on its own:   python trip_video.py "D:\\Photos\\Japan 2026" --length 180

Steps:
  1. Scan the folder (and sub-folders) for photos and videos, sort by date taken.
  2. Drop screenshots, near-duplicate burst shots, very dark / blurry shots.
  3. The AI rates each photo, and the loudest / liveliest moments of each video.
  4. Pick the best items day by day until the target length is reached.
  5. Render: photos get a slow zoom, video clips keep their original sound,
     short fades between items, audio levels evened out.

Everything goes to "<trip folder>\\_reel\\" - the originals are never changed.
AI results are cached there, so a second run (other length, other picks) takes minutes.
"""
import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

import read_video as rv

try:
    import pillow_heif  # iPhone / Samsung .HEIC photos
    pillow_heif.register_heif_opener()
except ImportError:
    pillow_heif = None

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mts", ".m2ts", ".avi", ".mkv", ".3gp"}
W, H, FPS = 1920, 1080, 30
WORK = "_reel"
CACHE_VERSION = 2
FALLBACK_MODEL = "qwen/qwen3-vl-8b"
NO_WINDOW = 0x08000000 if os.name == "nt" else 0   # no black console windows popping up

PHOTO_PROMPT = """You are choosing photos for a short travel highlight video.
Reply with JSON only, exactly like:
{"score": 7, "junk": false, "desc": "family smiling in front of temple gate"}
score is 0-10, desc at most 12 words.
High (7-10): people smiling, laughing or having fun together, famous landmarks,
beautiful scenery or sunsets, memorable activities, attractive food.
Medium (4-6): ordinary but pleasant travel shots.
Low (0-3) and junk=true: screenshots, documents, receipts, tickets, menus,
signs or maps photographed for reference, pictures of screens, blurry or
accidental shots, very dark photos."""

CLIP_PROMPT = """These {n} images are frames, in order, from one {d}-second moment of a
travel video. The sound at this moment is {loud}.
Rate how interesting or fun this moment would be in a short travel highlight video.
Reply with JSON only, exactly like:
{{"score": 7, "junk": false, "desc": "kids laughing while feeding deer"}}
score is 0-10, desc at most 12 words.
High (7-10): people laughing, reacting, playing or doing something fun, exciting
action, impressive views or landmarks.
Low (0-3) and junk=true: floor or pocket shots, nothing happening, very shaky or
blurry, filming a screen or a document."""


def heic_support(log):
    """Install pillow-heif once, automatically, so phone .HEIC photos are included."""
    global pillow_heif
    if pillow_heif is not None:
        return
    try:
        log("Installing HEIC photo support (one time)...")
        py = Path(sys.executable)
        if py.name.lower() == "pythonw.exe":
            py = py.with_name("python.exe")
        subprocess.run([str(py), "-m", "pip", "install", "--quiet", "pillow-heif"],
                       timeout=300, creationflags=NO_WINDOW, capture_output=True)
        import pillow_heif as ph
        ph.register_heif_opener()
        pillow_heif = ph
    except Exception:  # noqa
        log("Note: .HEIC photos are skipped (run: pip install pillow-heif)")


class Stopped(Exception):
    pass


# --------------------------------------------------------------------------- utils
def run(cmd, check=True):
    p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=NO_WINDOW)
    if check and p.returncode != 0:
        raise RuntimeError(f"{Path(str(cmd[0])).name} failed: "
                           f"{p.stderr.decode(errors='replace')[-800:]}")
    return p


def file_key(p: Path):
    st = p.stat()
    return f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"


def short_id(key: str):
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def parse_iso(s: str):
    s = s.strip().replace("Z", "+00:00")
    s = re.sub(r"([+-]\d\d)(\d\d)$", r"\1:\2", s)
    try:
        return dt.datetime.fromisoformat(s)
    except ValueError:
        return None


def fmt_dur(sec):
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def work_dir(folder) -> Path:
    return Path(folder).resolve() / WORK


def out_path(folder) -> Path:
    root = Path(folder).resolve()
    return root / WORK / f"{root.name or 'trip'}_highlights.mp4"


# ------------------------------------------------------------------------ the AI
class Scorer:
    """Asks the LM Studio vision model for a JSON score. Falls back to simple scoring."""

    def __init__(self, api, model, log, enabled=True):
        self.api, self.log, self.enabled = api, log, enabled
        self.model = model or rv.loaded_vision_model(api) or FALLBACK_MODEL
        self.fails = 0
        self.switched = False

    def ask(self, prompt, jpegs):
        if not self.enabled:
            return None
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
            for b in jpegs]
        try:
            txt = rv.chat(self.api, self.model, [{"role": "user", "content": content}],
                          max_tokens=1200, timeout=600)
        except rv.VideoError as e:
            if e.code in (400, 404) and not self.switched:
                alt = rv.loaded_vision_model(self.api)
                self.switched = True
                if alt and alt != self.model:
                    self.log(f"Model '{self.model}' not usable, switching to loaded model '{alt}'")
                    self.model = alt
                    return self.ask(prompt, jpegs)
            return self._fail(e)
        except Exception as e:  # noqa
            return self._fail(e)
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            d = json.loads(m.group(0)) if m else {}
            score = float(d.get("score", 0))
        except (ValueError, TypeError):
            return self._fail(f"unreadable answer: {txt[:80]}")
        self.fails = 0
        return {"score": max(0.0, min(10.0, score)), "junk": bool(d.get("junk", False)),
                "desc": str(d.get("desc", ""))[:120]}

    def _fail(self, err):
        self.fails += 1
        self.log(f"AI call failed: {str(err)[:200]}")
        if self.fails >= 3:
            self.enabled = False
            self.log("AI failed 3 times in a row - using simple scoring for the rest "
                     "(check LM Studio has a vision model loaded, e.g. Qwen3-VL 8B)")
        return None


# -------------------------------------------------------------------------- photos
def exif_time(im):
    try:
        exif = im.getexif()
        s = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        if s:
            t = dt.datetime.strptime(str(s).strip()[:19], "%Y:%m:%d %H:%M:%S")
            if t.year >= 2000:
                return t, True
    except Exception:
        pass
    return None, False


def dhash(im):
    g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def analyze_photo(path: Path, key: str, thumbs: Path):
    with Image.open(path) as im0:
        if im0.format == "JPEG":
            im0.draft("RGB", (1024, 1024))
        t, has_exif = exif_time(im0)
        im = ImageOps.exif_transpose(im0).convert("RGB")
    w, h = im.size
    im.thumbnail((512, 512))
    arr = np.asarray(im, np.float32)
    gray = arr.mean(2)
    lap = (gray[1:-1, 1:-1] * -4 + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
    rg = arr[..., 0] - arr[..., 1]
    yb = 0.5 * (arr[..., 0] + arr[..., 1]) - arr[..., 2]
    colorful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    pid = short_id(key)
    im.save(thumbs / f"{pid}.jpg", "JPEG", quality=88)
    if t is None:
        t = dt.datetime.fromtimestamp(path.stat().st_mtime)
    name = path.name.lower()
    screenshot = ("screenshot" in name or "screen shot" in name
                  or (path.suffix.lower() == ".png" and not has_exif))
    return {"id": pid, "src": str(path), "time": t.isoformat(), "w": w, "h": h,
            "sharp": float(lap.var()), "bright": float(gray.mean()), "colorful": colorful,
            "dhash": dhash(im), "screenshot": screenshot}


def simple_photo_score(m):
    s = 4.0 + min(m["colorful"] / 40.0, 2.5)
    s += 1.5 if m["sharp"] > 100 else (0.0 if m["sharp"] > 30 else -2.0)
    if m["bright"] < 35 or m["bright"] > 235:
        s -= 2.0
    return {"score": round(max(0.0, min(10.0, s)), 1), "junk": False, "desc": "(simple score)"}


def dedupe_photos(photos):
    """Burst shots / near-duplicates (within 90 s and look alike): keep the sharpest."""
    groups = []
    for m in sorted(photos, key=lambda x: x["time"]):
        t = dt.datetime.fromisoformat(m["time"])
        for g in groups[-6:]:
            rep = g[0]
            if (abs((t - dt.datetime.fromisoformat(rep["time"])).total_seconds()) <= 90
                    and bin(m["dhash"] ^ rep["dhash"]).count("1") <= 10):
                g.append(m)
                break
        else:
            groups.append([m])
    return [max(g, key=lambda x: x["sharp"]) for g in groups]


# -------------------------------------------------------------------------- videos
def probe(path: Path):
    return json.loads(run(["ffprobe", "-v", "error", "-print_format", "json",
                           "-show_format", "-show_streams", path]).stdout)


NAME_TIME = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})[_\-. ]?(\d{2})(\d{2})(\d{2})(?!\d)")


def name_time(path: Path):
    m = NAME_TIME.search(path.stem)
    if not m:
        return None
    try:
        return dt.datetime(*map(int, m.groups()))
    except ValueError:
        return None


def video_time(info, path: Path, tz_offset):
    t = video_time_meta(info, path, tz_offset)
    n = name_time(path)
    # phone / action-cam names like 20170705_070503.MOV are local time; metadata is often
    # off by the time zone (e.g. +8 h), which puts videos in the wrong order next to photos
    if n and tz_offset is None and abs((t - n).total_seconds()) < 15 * 3600:
        return n
    return t


def video_time_meta(info, path: Path, tz_offset):
    ftags = {k.lower(): v for k, v in info.get("format", {}).get("tags", {}).items()}
    s = ftags.get("com.apple.quicktime.creationdate")   # iPhone: local time with offset
    if s:
        t = parse_iso(s)
        if t and t.year >= 2000:
            return t.replace(tzinfo=None)
    for s in [ftags.get("creation_time")] + [st.get("tags", {}).get("creation_time")
                                              for st in info.get("streams", [])]:
        t = parse_iso(s) if s else None
        if not t or t.year < 2000:
            continue
        if t.tzinfo is None:
            t = t.replace(tzinfo=dt.timezone.utc)
        if tz_offset is not None:
            return (t.astimezone(dt.timezone.utc) + dt.timedelta(hours=tz_offset)).replace(tzinfo=None)
        return t.astimezone().replace(tzinfo=None)
    return dt.datetime.fromtimestamp(path.stat().st_mtime)


def zscore(x):
    if len(x) == 0:
        return x
    sd = x.std()
    return (x - np.median(x)) / (sd if sd > 1e-6 else 1.0)


def video_signals(path: Path, has_audio: bool):
    """Per half-second: loudness (dB), motion, brightness."""
    loud = np.zeros(0, np.float32)
    if has_audio:
        a = run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "8000",
                 "-f", "s16le", "-"], check=False).stdout
        smp = np.frombuffer(a, np.int16).astype(np.float32)
        n = len(smp) // 4000
        if n:
            loud = 20 * np.log10(np.sqrt((smp[: n * 4000].reshape(n, 4000) ** 2).mean(1)) + 1.0)
    v = run(["ffmpeg", "-v", "error", "-i", path, "-vf", "fps=2,scale=160:90,format=gray",
             "-f", "rawvideo", "-"], check=False).stdout
    fr = np.frombuffer(v, np.uint8)
    k = len(fr) // (160 * 90)
    frames = fr[: k * 160 * 90].reshape(k, 90, 160).astype(np.float32)
    motion = np.r_[0.0, np.abs(np.diff(frames, axis=0)).mean((1, 2))] if k else np.zeros(0)
    bright = frames.mean((1, 2)) if k else np.zeros(0)
    m = max(len(loud), len(motion))

    def pad(x, val):
        return np.r_[x, np.full(m - len(x), val)] if len(x) < m else x[:m]
    return pad(loud, loud.min() if len(loud) else 0.0), pad(motion, 0.0), pad(bright, 128.0)


def pick_windows(score, clip, dur, n):
    L = max(1, int(clip * 2))
    if len(score) < L:
        return [max(0.0, (dur - clip) / 2)]
    sm = np.convolve(score, np.ones(L) / L, mode="valid")
    starts = []
    for i in np.argsort(sm)[::-1]:
        st = i / 2
        if st + clip > dur - 0.1:
            continue
        if all(abs(st - s) >= clip for s in starts):
            starts.append(float(st))
        if len(starts) >= n:
            break
    return starts or [max(0.0, (dur - clip) / 2)]


def grab_frame(path: Path, t: float, size=512):
    p = run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
             "-vf", f"scale={size}:{size}:force_original_aspect_ratio=decrease",
             "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "4", "-"], check=False)
    return p.stdout if p.stdout[:2] == b"\xff\xd8" else None


def analyze_video(path: Path, key: str, opt, scorer: Scorer, thumbs: Path):
    info = probe(path)
    vs = [s for s in info.get("streams", []) if s.get("codec_type") == "video"
          and not s.get("disposition", {}).get("attached_pic")]
    if not vs:
        return None
    try:
        dur = float(info["format"].get("duration") or vs[0].get("duration") or 0)
    except (TypeError, ValueError):
        dur = 0.0
    if dur < 1.5:
        return None
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    vid = short_id(key)
    meta = {"id": vid, "src": str(path), "dur": dur, "has_audio": has_audio,
            "time": video_time(info, path, opt.get("tz")).isoformat(),
            "hdr": vs[0].get("color_transfer") in ("arib-std-b67", "smpte2084"), "clips": []}
    clip = opt["clip"]
    loud, motion, bright = video_signals(path, has_audio)
    lz = zscore(loud)
    if dur <= clip + 1.5:
        windows = [(0.0, max(1.0, dur - 0.15))]
        wl = [float(lz.mean()) if len(lz) else 0.0]
    else:
        sig = lz + 0.7 * np.clip(zscore(motion), -2, 2) - np.where(bright < 25, 2.0, 0.0)
        per = opt.get("windows_per_min", 3)
        starts = pick_windows(sig, clip, dur, int(min(opt.get("max_windows", 6), max(1, round(dur / 60 * per)))))
        windows = [(s, clip) for s in starts]
        wl = [float(lz[int(s * 2): int((s + clip) * 2)].mean()) if len(lz) else 0.0 for s in starts]
    tick = opt.get("tick") or (lambda k, n: None)
    for k, ((st, d), lzw) in enumerate(zip(windows, wl), 1):
        tick(k, len(windows))
        jpegs = [j for j in (grab_frame(path, st + d * f) for f in (0.2, 0.5, 0.8)) if j]
        if not jpegs:
            continue
        cid = f"{vid}_{int(st * 10)}"
        (thumbs / f"{cid}.jpg").write_bytes(jpegs[len(jpegs) // 2])
        loud_txt = ("louder than usual (maybe laughing, cheering or excited talking)"
                    if lzw > 1.0 else "quieter than usual" if lzw < -0.5 else "normal")
        res = scorer.ask(CLIP_PROMPT.format(n=len(jpegs), d=f"{d:.0f}", loud=loud_txt), jpegs)
        if res is None:
            res = {"score": round(max(0.0, min(10.0, 5.0 + lzw)), 1), "junk": False, "desc": "(simple score)"}
        meta["clips"].append({"id": cid, "start": round(st, 2), "dur": round(d, 2), **res})
    return meta


# ------------------------------------------------------------------------- choosing
def build_candidates(photos, videos, opt):
    """Lengths vary with how good the moment is, so the video doesn't feel mechanical:
    photos 2-3.5 s, video clips 3.5-7.5 s (best moments get the most time)."""
    items = []
    for m in photos:
        if m.get("junk") or m["score"] < opt["min_score"]:
            continue
        d = round(min(3.5, max(2.0, 2.0 + (m["score"] - 5) * 0.35)), 2)
        items.append({"id": m["id"], "type": "photo", "src": m["src"], "time": m["time"],
                      "score": m["score"], "desc": m["desc"], "dur": d})
    for v in videos:
        t0 = dt.datetime.fromisoformat(v["time"])
        for c in v["clips"]:
            if c.get("junk") or c["score"] < opt["min_score"]:
                continue
            want = min(7.5, max(3.5, 3.5 + (c["score"] - 5) * 0.8))
            want = min(want, max(1.0, v["dur"] - 0.2))
            centre = c["start"] + c["dur"] / 2
            start = min(max(0.0, centre - want / 2), max(0.0, v["dur"] - want - 0.1))
            items.append({"id": c["id"], "type": "clip", "src": v["src"], "video": v["id"],
                          "time": (t0 + dt.timedelta(seconds=start)).isoformat(),
                          "start": round(start, 2), "dur": round(want, 2), "hdr": v.get("hdr", False),
                          "has_audio": v["has_audio"], "score": round(c["score"] + 0.5, 2),
                          "desc": c["desc"]})
    return items


def select_items(items, target, max_per_video=2):
    """Best first, day by day, so every day of the trip is in the video."""
    by_day = {}
    for it in sorted(items, key=lambda x: -x["score"]):
        by_day.setdefault(it["time"][:10], []).append(it)
    chosen, total, per_video = [], 0.0, {}
    while total < target:
        progress = False
        for d in sorted(by_day):
            lst = by_day[d]
            while lst:
                it = lst.pop(0)
                if it["type"] == "clip" and per_video.get(it["video"], 0) >= max_per_video:
                    continue
                chosen.append(it)
                total += it["dur"]
                if it["type"] == "clip":
                    per_video[it["video"]] = per_video.get(it["video"], 0) + 1
                progress = True
                break
            if total >= target:
                break
        if not progress:
            break
    spares = sorted([i for lst in by_day.values() for i in lst], key=lambda x: -x["score"])
    return chosen, spares


# ------------------------------------------------------------- opening / ending shot
SCENE_WORDS = ("entrance", "sign", "view", "landscape", "skyline", "arriv", "gate", "building",
               "beach", "street", "aerial", "panorama", "scenery", "landmark", "welcome")
HAPPY_WORDS = ("smil", "laugh", "group", "together", "family", "hug", "wave", "sunset", "goodbye",
               "cheer", "happy", "celebrat", "cake")


def choose_bookends(chosen, scorer, log):
    """Mark the best opening shot (sets the scene) and ending shot (happy / group / sunset)."""
    for it in chosen:
        it.pop("role", None)
    if len(chosen) < 3:
        return
    order = sorted(chosen, key=lambda x: x["time"])
    pick = None
    if scorer.enabled:
        lines = "\n".join(f"{i + 1}. {'photo' if it['type'] == 'photo' else 'video'} "
                          f"{it['time'][:16].replace('T', ' ')} - {it['desc']}" for i, it in enumerate(order))
        prompt = ("These are the shots chosen for a family highlight video, in time order.\n"
                  f"{lines}\n\nChoose the best OPENING shot (sets the scene: the place, arriving, an "
                  "entrance or sign, a wide view) and the best ENDING shot (a happy moment: smiling "
                  "group, hug, wave goodbye, sunset). Reply with JSON only, like "
                  '{"opening": 3, "ending": 12}')
        try:
            txt = rv.chat(scorer.api, scorer.model, [{"role": "user", "content": prompt}],
                          max_tokens=800, timeout=300)
            m = re.search(r"\{.*?\}", txt, re.S)
            d = json.loads(m.group(0)) if m else {}
            o, e = int(d.get("opening", 0)) - 1, int(d.get("ending", 0)) - 1
            if 0 <= o < len(order) and 0 <= e < len(order) and o != e:
                pick = (order[o], order[e])
        except Exception as ex:  # noqa
            log(f"Opening/ending choice by AI failed ({str(ex)[:120]}); using a simple rule")
    if not pick:
        first_day, last_day = order[0]["time"][:10], order[-1]["time"][:10]

        def best(cands, words):
            hit = [c for c in cands if any(w in (c["desc"] or "").lower() for w in words)]
            return max(hit or cands, key=lambda c: c["score"])
        op = best([c for c in order if c["time"][:10] == first_day], SCENE_WORDS)
        rest = [c for c in order if c["time"][:10] == last_day and c is not op] or [c for c in order if c is not op]
        pick = (op, best(rest, HAPPY_WORDS))
    pick[0]["role"], pick[1]["role"] = "opening", "ending"
    log(f"Opening shot: {pick[0]['desc']}  |  Ending shot: {pick[1]['desc']}")


def play_order(items):
    rank = {"opening": 0, "ending": 2}
    return sorted(items, key=lambda x: (rank.get(x.get("role"), 1), x["time"]))


# ------------------------------------------------------------------ colour fixing
def colour_params(rgb):
    """Gentle auto levels + white balance + brightness from a small RGB image (numpy uint8)."""
    a = rgb.reshape(-1, 3).astype(np.float32) / 255.0
    lo = np.clip(np.percentile(a, 0.5, axis=0), 0, 0.15) * 0.7
    hi = 1 - (1 - np.clip(np.percentile(a, 99.5, axis=0), 0.75, 1)) * 0.7
    # keep warm/cool casts mostly (sunsets): only half-correct the difference between channels
    lo = lo.mean() + (lo - lo.mean()) * 0.5
    hi = hi.mean() + (hi - hi.mean()) * 0.5
    st = np.clip((a - lo) / np.maximum(hi - lo, 0.2), 0, 1)
    mean = float((st @ np.array([0.299, 0.587, 0.114], np.float32)).mean())
    gamma = 1.0
    if mean < 0.40:
        gamma = float(np.clip((0.45 / max(mean, 0.05)) ** 0.5, 1.0, 1.35))
    elif mean > 0.62:
        gamma = float(np.clip((0.55 / mean) ** 0.5, 0.88, 1.0))
    return {"lo": [round(float(x), 4) for x in lo], "hi": [round(float(x), 4) for x in hi],
            "gamma": round(gamma, 3)}


def colour_pil(im):
    p = colour_params(np.asarray(im.resize((160, 90)) if im.width > 160 else im))
    a = np.asarray(im, np.float32) / 255.0
    lo, hi = np.array(p["lo"], np.float32), np.array(p["hi"], np.float32)
    a = np.clip((a - lo) / (hi - lo), 0, 1) ** (1 / p["gamma"])
    out = Image.fromarray((a * 255 + 0.5).astype(np.uint8))
    return ImageEnhance.Color(out).enhance(1.08)


def colour_filter(p):
    (rl, gl, bl), (rh, gh, bh) = p["lo"], p["hi"]
    return (f"colorlevels=rimin={rl}:gimin={gl}:bimin={bl}:rimax={rh}:gimax={gh}:bimax={bh},"
            f"eq=gamma={p['gamma']}:saturation=1.08,")


# --------------------------------------------------------------------- text pictures
FONT_FILES = {
    "bold": ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "regular": ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "cjk": ["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"],
}


def font(size, text="", kind="bold"):
    from PIL import ImageFont
    files = (FONT_FILES["cjk"] if re.search(r"[\u3000-\u9fff\uac00-\ud7af]", text) else []) + FONT_FILES[kind]
    for f in files:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def wrap(draw, text, fnt, width):
    words = text.split() if " " in text else list(text)
    joiner = " " if " " in text else ""
    lines, cur = [], ""
    for w in words:
        t = (cur + joiner + w) if cur else w
        if draw.textlength(t, font=fnt) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def subtitle_png(text, out: Path):
    from PIL import ImageDraw
    fnt = font(52, text, "bold")
    probe_draw = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    lines = wrap(probe_draw, text, fnt, 1500)[:2]
    lh = 66
    w = int(max(probe_draw.textlength(l, font=fnt) for l in lines)) + 56
    h = lh * len(lines) + 30
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=18, fill=(0, 0, 0, 150))
    for i, l in enumerate(lines):
        x = (w - d.textlength(l, font=fnt)) / 2
        d.text((x, 12 + i * lh), l, font=fnt, fill=(255, 255, 255, 255))
    im.save(out)


def date_range(items):
    ds = sorted({dt.date.fromisoformat(i["time"][:10]) for i in items})
    if not ds:
        return ""
    a, b = ds[0], ds[-1]
    if a == b:
        return f"{a.day} {a:%b %Y}"
    if (a.year, a.month) == (b.year, b.month):
        return f"{a.day} – {b.day} {b:%b %Y}"
    if a.year == b.year:
        return f"{a.day} {a:%b} – {b.day} {b:%b %Y}"
    return f"{a:%b %Y} – {b:%b %Y}"


def title_card(title, sub, background: Image.Image, out: Path):
    """2x-size title picture: blurred, darkened first shot with the title in the middle."""
    from PIL import ImageDraw
    cw, ch = W * 2, H * 2
    bg = ImageOps.fit(background.convert("RGB"), (cw // 4, ch // 4), Image.BILINEAR)
    bg = bg.filter(ImageFilter.GaussianBlur(5)).resize((cw, ch), Image.BILINEAR)
    bg = ImageEnhance.Brightness(bg).enhance(0.5)
    d = ImageDraw.Draw(bg)
    f1 = font(230, title, "bold")
    lines = wrap(d, title, f1, cw - 400)[:3]
    lh = 270
    f2 = font(96, sub, "regular")
    total = lh * len(lines) + (150 if sub else 0)
    y = (ch - total) / 2
    for l in lines:
        x = (cw - d.textlength(l, font=f1)) / 2
        d.text((x + 6, y + 6), l, font=f1, fill=(0, 0, 0))
        d.text((x, y), l, font=f1, fill=(255, 255, 255))
        y += lh
    if sub:
        x = (cw - d.textlength(sub, font=f2)) / 2
        d.text((x, y + 40), sub, font=f2, fill=(235, 225, 210))
    bg.save(out, "JPEG", quality=92)


# ------------------------------------------------------------------------ subtitles
_WHISPER = {}
JUNK_TEXT = re.compile(r"^(thank(s| you)( for watching)?|subscribe|you|\W*)[.!]*$", re.I)


def whisper_model(name):
    if name not in _WHISPER:
        from faster_whisper import WhisperModel
        _WHISPER[name] = WhisperModel(name, device="cpu", compute_type="int8")
    return _WHISPER[name]


def transcribe_clip(it, style):
    a = run(["ffmpeg", "-v", "error", "-ss", f"{it['start']:.2f}", "-t", f"{it['dur']:.2f}", "-i", it["src"],
             "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], check=False).stdout
    audio = np.frombuffer(a, np.int16).astype(np.float32) / 32768.0
    if len(audio) < 16000 * 0.6:
        return []
    segs, _ = whisper_model(style.get("whisper") or "small").transcribe(
        audio, language=style.get("lang") or None, beam_size=3, vad_filter=True,
        condition_on_previous_text=False)
    out = []
    for s in segs:
        text = s.text.strip()
        if (s.no_speech_prob > 0.6 or s.avg_logprob < -1.0 or len(text) < 2
                or JUNK_TEXT.match(text)):
            continue
        out.append([round(max(0.0, s.start), 2), round(min(it["dur"], s.end + 0.3), 2), text[:120]])
    for a, b in zip(out, out[1:]):          # never show two lines on top of each other
        a[1] = min(a[1], b[0])
    return [x for x in out if x[1] - x[0] >= 0.4]


# ------------------------------------------------------------------------ rendering
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
       "-r", str(FPS), "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]
STYLE_DEFAULT = {"title": "", "music": "", "colour": True, "denoise": True, "subs": True,
                 "whisper": "small", "lang": ""}


def compose_photo(src: str, out: Path, colour=True):
    """Blurred fill background + the whole photo centred (2x size for a smooth zoom)."""
    with Image.open(src) as im0:
        im = ImageOps.exif_transpose(im0).convert("RGB")
    if colour:
        im = colour_pil(im)
    cw, ch = W * 2, H * 2
    bg = ImageOps.fit(im.copy(), (cw // 8, ch // 8), Image.BILINEAR)
    bg = bg.filter(ImageFilter.GaussianBlur(6)).resize((cw, ch), Image.BILINEAR)
    bg = ImageEnhance.Brightness(bg).enhance(0.6)
    fg = ImageOps.contain(im, (cw, ch), Image.LANCZOS)
    bg.paste(fg, ((cw - fg.width) // 2, (ch - fg.height) // 2))
    bg.save(out, "JPEG", quality=92)


def render_photo(it, idx, seg: Path, style):
    d = it["dur"]
    n = int(round(d * FPS))
    if it.get("prepared"):
        img = Path(it["src"])
    else:
        img = seg.with_suffix(".jpg")
        compose_photo(it["src"], img, style["colour"])
    zoom = f"min(1+0.08*on/{n},1.08)" if idx % 2 == 0 else f"max(1.08-0.08*on/{n},1)"
    fin = 0.6 if it.get("prepared") else 0.25
    vf = (f"[0:v]zoompan=z='{zoom}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={n}:"
          f"s={W}x{H}:fps={FPS},setsar=1,format=yuv420p,"
          f"fade=t=in:st=0:d={fin},fade=t=out:st={d - 0.3:.2f}:d=0.3[v]")
    run(["ffmpeg", "-y", "-v", "error", "-i", img, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
         "-filter_complex", vf, "-map", "[v]", "-map", "1:a", "-t", f"{d:.2f}", *ENC, seg])
    if not it.get("prepared"):
        img.unlink(missing_ok=True)


def render_clip(it, seg: Path, style, work: Path):
    d = it["dur"]
    col = ""
    if style["colour"]:
        th = work / "thumbs" / f"{it['id']}.jpg"
        if th.exists():
            with Image.open(th) as im:
                col = colour_filter(colour_params(np.asarray(im.convert("RGB").resize((160, 90)))))
    extra = [] if it["has_audio"] else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    subs = it.get("subs") or []
    sub_inputs, first_sub = [], 1 + len(extra) // 4
    for k, (a, b, text) in enumerate(subs):
        png = seg.parent / f"{seg.stem}_s{k}.png"
        subtitle_png(text, png)
        sub_inputs += ["-loop", "1", "-t", f"{d:.2f}", "-i", png]
    v = (f"split[a][b];[a]scale=480:270:force_original_aspect_ratio=increase,crop=480:270,"
         f"boxblur=10:2,scale={W}:{H},eq=brightness=-0.08[bg];"
         f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];"
         f"[bg][fg]overlay=(W-w)/2:(H-h)/2,fps={FPS},setsar=1[s0]")
    for k, (a, b, _) in enumerate(subs):
        v += (f";[s{k}][{first_sub + k}:v]overlay=(W-w)/2:H-h-70:"
              f"enable='between(t,{a},{b})'[s{k + 1}]")
    v += f";[s{len(subs)}]format=yuv420p,fade=t=in:st=0:d=0.25,fade=t=out:st={d - 0.25:.2f}:d=0.25[v]"
    tonemap = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
               "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,")
    a_in = "[0:a]" if it["has_audio"] else "[1:a]"
    den = "afftdn=nf=-25," if style["denoise"] and it["has_audio"] else ""
    af = (f"{a_in}{den}aresample=48000,aformat=channel_layouts=stereo,"
          f"afade=t=in:st=0:d=0.15,afade=t=out:st={d - 0.15:.2f}:d=0.15[a]")

    def attempt(pre):
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{it['start']:.2f}", "-t", f"{d:.2f}",
             "-i", it["src"], *extra, *sub_inputs, "-filter_complex", f"[0:v]{pre}{col}{v};{af}",
             "-map", "[v]", "-map", "[a]", "-t", f"{d:.2f}", *ENC, seg])
    try:
        if it.get("hdr"):
            try:
                return attempt(tonemap)
            except RuntimeError:
                pass
        attempt("")
    finally:
        for p in seg.parent.glob(f"{seg.stem}_s*.png"):
            p.unlink(missing_ok=True)


def add_subtitles(items, work: Path, style, log, stop):
    if not style["subs"]:
        return
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        log("Subtitles skipped: faster-whisper is not installed (run setup_local_ai.bat)")
        return
    cache_path = work / "subs.json"
    cache = load_json(cache_path, {})
    clips = [i for i in items if i["type"] == "clip" and i["has_audio"]]
    todo = [i for i in clips if f"{i['id']}|{i['start']}|{i['dur']}|{style['lang']}" not in cache]
    if todo:
        log(f"Writing subtitles for {len(todo)} clips (speech-to-text)")
    for n, it in enumerate(todo, 1):
        if stop():
            raise Stopped()
        try:
            cache[f"{it['id']}|{it['start']}|{it['dur']}|{style['lang']}"] = transcribe_clip(it, style)
        except Exception as e:  # noqa
            log(f"Subtitles skipped - speech-to-text failed: {str(e)[:150]}")
            break
        if n % 5 == 0:
            save_json(cache_path, cache)
    save_json(cache_path, cache)
    for it in clips:
        subs = [list(x) for x in cache.get(f"{it['id']}|{it['start']}|{it['dur']}|{style['lang']}", [])]
        for a, b in zip(subs, subs[1:]):     # older results may overlap
            a[1] = min(a[1], b[0])
        it["subs"] = [x for x in subs if x[1] - x[0] >= 0.4]


def render(plan, folder, log, stop=lambda: False, progress=lambda f: None, jobs=3):
    work = work_dir(folder)
    style = {**STYLE_DEFAULT, **(plan.get("style") or {})}
    items = play_order([dict(i) for i in plan["items"] if i.get("keep")])
    if not items:
        raise ValueError("Nothing is ticked to put in the video.")
    segdir = work / "segments"
    segdir.mkdir(exist_ok=True)
    add_subtitles(items, work, style, log, stop)

    if style["title"].strip():
        first = items[0]
        if first["type"] == "photo":
            with Image.open(first["src"]) as im0:
                bg = ImageOps.exif_transpose(im0).convert("RGB")
        else:
            j = grab_frame(Path(first["src"]), first["start"] + first["dur"] / 2, 1280)
            import io
            bg = Image.open(io.BytesIO(j)).convert("RGB") if j else Image.new("RGB", (16, 9), (40, 40, 40))
        sub = style.get("subtitle") or date_range(items)
        tkey = short_id(f"{style['title']}|{sub}|{first['id']}")
        tjpg = segdir / f"title_{tkey}.jpg"
        if not tjpg.exists():
            title_card(style["title"].strip(), sub, bg, tjpg)
        items.insert(0, {"id": f"title_{tkey}", "type": "photo", "src": str(tjpg), "dur": 3.5,
                         "prepared": True, "time": items[0]["time"]})
    log(f"Making the video: {len(items)} pieces, about {fmt_dur(sum(i['dur'] for i in items))}")

    look = f"{int(style['colour'])}{int(style['denoise'])}"

    def one(arg):
        idx, it = arg
        if stop():
            raise Stopped()
        subs = json.dumps(it.get("subs") or [])
        tag = (f"{it['id']}_{it.get('start', 0)}_{it['dur']}_{idx % 2 if it['type'] == 'photo' else 0}"
               f"_{look}_{subs}")
        seg = segdir / f"seg_{short_id(tag)}.mp4"
        if not seg.exists():
            tmp = segdir / f"tmp_{seg.name}"
            if it["type"] == "photo":
                render_photo(it, idx, tmp, style)
            else:
                render_clip(it, tmp, style, work)
            os.replace(tmp, seg)
        return seg

    segs = []
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for i, seg in enumerate(ex.map(one, enumerate(items)), 1):
            segs.append(seg)
            progress(0.8 + 0.17 * i / len(items))
            if i % 10 == 0 or i == len(items):
                log(f"  {i}/{len(items)} pieces done")
    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{s.resolve().as_posix()}'\n" for s in segs), encoding="utf-8")
    joined = work / "joined_tmp.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", joined])
    out = out_path(folder)
    total = sum(i["dur"] for i in items)
    music = style.get("music") or ""
    if music and not os.path.isabs(music):
        music = str(Path(folder) / music)
    if music and os.path.exists(music):
        log(f"Adding music: {Path(music).name} (quieter when people talk)")
        fc = (f"[0:a]asplit=2[voice][key];"
              f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume=0.35,"
              f"afade=t=in:st=0:d=1.5,afade=t=out:st={max(0.0, total - 3):.2f}:d=3[m];"
              f"[m][key]sidechaincompress=threshold=0.015:ratio=10:attack=15:release=500[duck];"
              f"[voice][duck]amix=inputs=2:duration=first:normalize=0,"
              f"loudnorm=I=-16:TP=-1.5:LRA=11[a]")
        run(["ffmpeg", "-y", "-v", "error", "-i", joined, "-stream_loop", "-1", "-i", music,
             "-filter_complex", fc, "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac",
             "-b:a", "192k", "-ar", "48000", "-t", f"{total:.2f}", "-movflags", "+faststart", out])
    else:
        if music:
            log(f"Music file not found: {music}")
        log("Evening out the sound levels")
        run(["ffmpeg", "-y", "-v", "error", "-i", joined, "-c:v", "copy",
             "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k",
             "-ar", "48000", "-movflags", "+faststart", out])
    joined.unlink(missing_ok=True)
    progress(1.0)
    log(f"Done: {out}")
    return out


# ---------------------------------------------------------------------- whole job
def make(folder, opt, log=print, stop=lambda: False, progress=lambda f: None, api=rv.DEFAULT_API):
    """Analyse + pick + render. Returns (plan, output path). opt keys: length, photo, clip,
    min_score, model, tz, no_ai, plan_only."""
    opt = {"length": 180, "clip": 5.0, "min_score": 5.0, "model": None,
           "tz": None, "no_ai": False, "plan_only": False, **{k: v for k, v in opt.items() if v is not None}}
    style = {k: opt.get(k, STYLE_DEFAULT[k]) for k in STYLE_DEFAULT}
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise ValueError("ffmpeg is not installed. Run: winget install Gyan.FFmpeg, then restart Local AI.")
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Folder not found: {root}")
    work = root / WORK
    thumbs = work / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)

    def check():
        if stop():
            raise Stopped()

    scorer = Scorer(api, opt["model"], log, enabled=not opt["no_ai"])
    log(f"AI model: {scorer.model}" if scorer.enabled else "No AI: simple scoring only")
    heic_support(log)

    files = [p for p in root.rglob("*") if p.is_file() and WORK not in p.parts]
    photo_files = [p for p in files if p.suffix.lower() in PHOTO_EXT
                   and not (p.suffix.lower() in (".heic", ".heif") and pillow_heif is None)]
    video_files = [p for p in files if p.suffix.lower() in VIDEO_EXT]
    log(f"Found {len(photo_files)} photos and {len(video_files)} videos")
    if not photo_files and not video_files:
        raise ValueError("No photos or videos in this folder.")

    # how many moments to look at: enough to fill the target length from the footage there is
    vid_secs = 0.0
    for p in video_files:
        try:
            vid_secs += float(probe(p)["format"].get("duration") or 0)
        except Exception:  # noqa
            pass
    photo_secs = 2.5 * len(photo_files) * 0.5          # roughly half the photos survive
    clips_needed = max(0.0, opt["length"] - photo_secs) / 5.0
    wpm = int(min(12, max(3, round(clips_needed * 2 / max(vid_secs / 60, 0.1)))))
    opt["windows_per_min"], opt["max_windows"] = wpm, 40
    opt["per_video"] = max(2, int(-(-clips_needed * 1.5 // max(1, len(video_files)))))
    if video_files:
        log(f"{vid_secs / 60:.1f} min of video: checking about {wpm} moments per minute")

    cache_path = work / "cache.json"
    cache = load_json(cache_path, {})
    if cache.get("version") != CACHE_VERSION:
        cache = {"version": CACHE_VERSION, "photos": {}, "videos": {}}
    mode = "simple" if opt["no_ai"] else scorer.model

    # 1. photo basics (CPU, parallel)
    todo = [(p, file_key(p)) for p in photo_files]
    need = [(p, k) for p, k in todo if k not in cache["photos"]
            or not (thumbs / f"{cache['photos'][k]['id']}.jpg").exists()]
    if need:
        log(f"Checking {len(need)} photos (sharpness, brightness, duplicates)")

        def basic(pk):
            p, k = pk
            if stop():
                return k, None
            try:
                return k, analyze_photo(p, k, thumbs)
            except Exception as e:  # noqa
                log(f"  skip {p.name}: {e}")
                return k, None
        with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 2)) as ex:
            for k, m in ex.map(basic, need):
                if m:
                    cache["photos"][k] = m
        save_json(cache_path, cache)
        check()
    photos = [cache["photos"][k] for _, k in todo if k in cache["photos"]]
    shots = sum(1 for m in photos if m["screenshot"])
    photos = [m for m in photos if not m["screenshot"]]
    uniq = dedupe_photos(photos)
    log(f"Dropped {shots} screenshots and {len(photos) - len(uniq)} near-duplicates; "
        f"{len(uniq)} photos to rate")

    total_ai = len(uniq) + len(video_files) * 3
    done_ai = 0

    # 2. AI rates photos
    to_rate = [m for m in uniq if m.get("mode") != mode]
    done_ai += len(uniq) - len(to_rate)
    t0 = time.time()
    for i, m in enumerate(to_rate, 1):
        check()
        res = scorer.ask(PHOTO_PROMPT, [(thumbs / f"{m['id']}.jpg").read_bytes()])
        m.update(res or simple_photo_score(m))
        m["mode"] = mode if res or not scorer.enabled else "failed"
        done_ai += 1
        progress(0.05 + 0.75 * done_ai / max(1, total_ai))
        if i % 10 == 0 or i == len(to_rate):
            save_json(cache_path, cache)
            eta = (time.time() - t0) / i * (len(to_rate) - i + len(video_files) * 3)
            log(f"Rated {i}/{len(to_rate)} photos, about {eta / 60:.0f} min left")

    # 3. videos
    videos = []
    total_ai = len(uniq) + max(1, int(vid_secs / 60 * opt["windows_per_min"]))
    for i, p in enumerate(video_files, 1):
        check()
        base = done_ai
        last_log = [0.0]

        def tick(k, n, i=i, base=base):
            if stop():
                raise Stopped()
            progress(0.05 + 0.75 * min(1.0, (base + k) / max(1, total_ai)))
            if time.time() - last_log[0] > 60 or k == n:
                last_log[0] = time.time()
                log(f"  video {i}/{len(video_files)}: rating moment {k} of {n}")
        opt["tick"] = tick
        k = file_key(p)
        c = cache["videos"].get(k)
        if not (c and c.get("mode") == mode and c.get("clip_s") == opt["clip"] and c.get("win") == f"{opt['windows_per_min']}/{opt['max_windows']}"):
            log(f"Video {i}/{len(video_files)}: {p.name}")
            try:
                meta = analyze_video(p, k, opt, scorer, thumbs)
            except Stopped:
                raise
            except Exception as e:  # noqa
                log(f"  skip {p.name}: {str(e)[:200]}")
                meta = None
            c = {"mode": mode, "clip_s": opt["clip"], "win": f"{opt['windows_per_min']}/{opt['max_windows']}",
                 "meta": meta}
            cache["videos"][k] = c
            save_json(cache_path, cache)
        done_ai = base + len((c.get("meta") or {}).get("clips", [])) or base + 1
        progress(0.05 + 0.75 * min(1.0, done_ai / max(1, total_ai)))
        if c["meta"]:
            videos.append(c["meta"])
    save_json(cache_path, cache)

    # 4. pick
    chosen, spares = select_items(build_candidates(uniq, videos, opt), opt["length"], opt["per_video"])
    choose_bookends(chosen, scorer, log)
    for it in chosen:
        it["keep"] = True
    for it in spares[:40]:
        it["keep"] = False
    plan = {"folder": str(root), "length": opt["length"], "style": style, "items": chosen + spares[:40]}
    save_json(work / "plan.json", plan)
    n_clips = sum(1 for i in chosen if i["type"] == "clip")
    log(f"Picked {len(chosen) - n_clips} photos + {n_clips} video clips over "
        f"{len({i['time'][:10] for i in chosen})} day(s), about {fmt_dur(sum(i['dur'] for i in chosen))}")
    progress(0.8)
    if opt["plan_only"] or not chosen:
        if not chosen:
            log("Nothing scored high enough - try a lower minimum score.")
        return plan, None
    return plan, render(plan, root, log, stop, progress)


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Make one highlight video from a trip folder.")
    ap.add_argument("folder")
    ap.add_argument("--length", type=float, default=180, help="target seconds (default 180)")
    ap.add_argument("--min-score", type=float, default=5.0)
    ap.add_argument("--model", help="LM Studio vision model (default: the loaded one)")
    ap.add_argument("--api", default=rv.DEFAULT_API)
    ap.add_argument("--video-tz-offset", type=float, help="trip time zone in hours, e.g. 9 for Japan")
    ap.add_argument("--title", default="", help='title card text, e.g. "Adventure Cove 2018"')
    ap.add_argument("--music", default="", help="music file (mp3/m4a), quieter when people talk")
    ap.add_argument("--no-subs", action="store_true")
    ap.add_argument("--no-colour", action="store_true")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="re-render from the edited _reel/plan.json")
    a = ap.parse_args()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa
    try:
        if a.render_only:
            render(load_json(work_dir(a.folder) / "plan.json", {"items": []}), a.folder, log)
        else:
            make(a.folder, {"length": a.length, "min_score": a.min_score, "model": a.model,
                            "tz": a.video_tz_offset, "no_ai": a.no_ai, "plan_only": a.plan_only,
                            "title": a.title, "music": a.music, "subs": not a.no_subs,
                            "colour": not a.no_colour, "denoise": not a.no_denoise},
                 log, api=a.api)
    except (ValueError, Stopped) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
