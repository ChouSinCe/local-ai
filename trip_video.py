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


def video_time(info, path: Path, tz_offset):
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
    for (st, d), lzw in zip(windows, wl):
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
    items = []
    for m in photos:
        if m.get("junk") or m["score"] < opt["min_score"]:
            continue
        items.append({"id": m["id"], "type": "photo", "src": m["src"], "time": m["time"],
                      "score": m["score"], "desc": m["desc"], "dur": opt["photo"]})
    for v in videos:
        t0 = dt.datetime.fromisoformat(v["time"])
        for c in v["clips"]:
            if c.get("junk") or c["score"] < opt["min_score"]:
                continue
            items.append({"id": c["id"], "type": "clip", "src": v["src"], "video": v["id"],
                          "time": (t0 + dt.timedelta(seconds=c["start"])).isoformat(),
                          "start": c["start"], "dur": c["dur"], "hdr": v.get("hdr", False),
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


# ------------------------------------------------------------------------ rendering
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
       "-r", str(FPS), "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]


def compose_photo(src: str, out: Path):
    """Blurred fill background + the whole photo centred (2x size for a smooth zoom)."""
    with Image.open(src) as im0:
        im = ImageOps.exif_transpose(im0).convert("RGB")
    cw, ch = W * 2, H * 2
    bg = ImageOps.fit(im.copy(), (cw // 8, ch // 8), Image.BILINEAR)
    bg = bg.filter(ImageFilter.GaussianBlur(6)).resize((cw, ch), Image.BILINEAR)
    bg = ImageEnhance.Brightness(bg).enhance(0.6)
    fg = ImageOps.contain(im, (cw, ch), Image.LANCZOS)
    bg.paste(fg, ((cw - fg.width) // 2, (ch - fg.height) // 2))
    bg.save(out, "JPEG", quality=92)


def render_photo(it, idx, seg: Path):
    d = it["dur"]
    n = int(round(d * FPS))
    img = seg.with_suffix(".jpg")
    compose_photo(it["src"], img)
    zoom = f"min(1+0.08*on/{n},1.08)" if idx % 2 == 0 else f"max(1.08-0.08*on/{n},1)"
    vf = (f"[0:v]zoompan=z='{zoom}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={n}:"
          f"s={W}x{H}:fps={FPS},setsar=1,format=yuv420p,"
          f"fade=t=in:st=0:d=0.25,fade=t=out:st={d - 0.25:.2f}:d=0.25[v]")
    run(["ffmpeg", "-y", "-v", "error", "-i", img, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
         "-filter_complex", vf, "-map", "[v]", "-map", "1:a", "-t", f"{d:.2f}", *ENC, seg])
    img.unlink(missing_ok=True)


def render_clip(it, seg: Path):
    d = it["dur"]
    fit = (f"split[a][b];[a]scale=480:270:force_original_aspect_ratio=increase,crop=480:270,"
           f"boxblur=10:2,scale={W}:{H},eq=brightness=-0.08[bg];"
           f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];"
           f"[bg][fg]overlay=(W-w)/2:(H-h)/2,fps={FPS},setsar=1,format=yuv420p,"
           f"fade=t=in:st=0:d=0.25,fade=t=out:st={d - 0.25:.2f}:d=0.25[v]")
    tonemap = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
               "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,")
    a_in = "[0:a]" if it["has_audio"] else "[1:a]"
    af = (f"{a_in}aresample=48000,aformat=channel_layouts=stereo,"
          f"afade=t=in:st=0:d=0.15,afade=t=out:st={d - 0.15:.2f}:d=0.15[a]")
    extra = [] if it["has_audio"] else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]

    def attempt(pre):
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{it['start']:.2f}", "-t", f"{d:.2f}",
             "-i", it["src"], *extra, "-filter_complex", f"[0:v]{pre}{fit};{af}",
             "-map", "[v]", "-map", "[a]", "-t", f"{d:.2f}", *ENC, seg])
    if it.get("hdr"):
        try:
            return attempt(tonemap)
        except RuntimeError:
            pass
    attempt("")


def render(plan, folder, log, stop=lambda: False, progress=lambda f: None, jobs=3):
    work = work_dir(folder)
    items = sorted([i for i in plan["items"] if i.get("keep")], key=lambda x: x["time"])
    if not items:
        raise ValueError("Nothing is ticked to put in the video.")
    segdir = work / "segments"
    segdir.mkdir(exist_ok=True)
    log(f"Making the video: {len(items)} pieces, about {fmt_dur(sum(i['dur'] for i in items))}")

    def one(arg):
        idx, it = arg
        if stop():
            raise Stopped()
        tag = f"{it['id']}_{it.get('start', 0)}_{it['dur']}_{idx % 2 if it['type'] == 'photo' else 0}"
        seg = segdir / f"seg_{short_id(tag)}.mp4"
        if not seg.exists():
            tmp = segdir / f"tmp_{seg.name}"
            (render_photo(it, idx, tmp) if it["type"] == "photo" else render_clip(it, tmp))
            os.replace(tmp, seg)
        return seg

    segs = []
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        for i, seg in enumerate(ex.map(one, enumerate(items)), 1):
            segs.append(seg)
            progress(0.8 + 0.18 * i / len(items))
            if i % 10 == 0 or i == len(items):
                log(f"  {i}/{len(items)} pieces done")
    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{s.resolve().as_posix()}'\n" for s in segs), encoding="utf-8")
    joined = work / "joined_tmp.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", joined])
    log("Evening out the sound levels")
    out = out_path(folder)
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
    opt = {"length": 180, "photo": 2.5, "clip": 5.0, "min_score": 5.0, "model": None,
           "tz": None, "no_ai": False, "plan_only": False, **{k: v for k, v in opt.items() if v is not None}}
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

    few = len(video_files) <= 3          # one or a few videos: take many moments from each
    opt["windows_per_min"], opt["max_windows"], opt["per_video"] = (6, 40, 99) if few else (3, 6, 2)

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
    for i, p in enumerate(video_files, 1):
        check()
        k = file_key(p)
        c = cache["videos"].get(k)
        if not (c and c.get("mode") == mode and c.get("clip_s") == opt["clip"] and c.get("win") == opt["max_windows"]):
            log(f"Video {i}/{len(video_files)}: {p.name}")
            try:
                meta = analyze_video(p, k, opt, scorer, thumbs)
            except Stopped:
                raise
            except Exception as e:  # noqa
                log(f"  skip {p.name}: {str(e)[:200]}")
                meta = None
            c = {"mode": mode, "clip_s": opt["clip"], "win": opt["max_windows"], "meta": meta}
            cache["videos"][k] = c
            save_json(cache_path, cache)
        done_ai += 3
        progress(0.05 + 0.75 * done_ai / max(1, total_ai))
        if c["meta"]:
            videos.append(c["meta"])
    save_json(cache_path, cache)

    # 4. pick
    chosen, spares = select_items(build_candidates(uniq, videos, opt), opt["length"], opt["per_video"])
    for it in chosen:
        it["keep"] = True
    for it in spares[:40]:
        it["keep"] = False
    plan = {"folder": str(root), "length": opt["length"], "items": chosen + spares[:40]}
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
                            "tz": a.video_tz_offset, "no_ai": a.no_ai, "plan_only": a.plan_only},
                 log, api=a.api)
    except (ValueError, Stopped) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
