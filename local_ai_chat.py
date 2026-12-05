"""
local_ai_chat.py - a Claude-style chat app for your local LM Studio models.

One window to chat, paste screenshots, and attach images, videos, audio,
PDF / Word / text files. Everything runs on this PC.

Start:  double-click start_local_ai.bat   (or: python local_ai_chat.py)
        run setup_local_ai.bat once to start it automatically (hidden) at Windows logon
Opens:  http://localhost:8765

Updates: Settings -> Check for updates downloads the latest files from
         github.com/ChouSinCe/local-ai and restarts itself (also checked at startup).

Needs in the same folder: read_video.py and chat_ui.html
Needs: LM Studio server on port 1234, ffmpeg (video/audio),
       optional: pip install faster-whisper pypdf python-docx
"""

import argparse
import base64
import json
import os
import py_compile
import re
import shutil
import sys
import subprocess
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import read_video as rv

PORT = 8765
HERE = Path(__file__).resolve().parent
API = rv.DEFAULT_API
UPDATE_URL = os.environ.get("LOCALAI_UPDATE_URL", "https://raw.githubusercontent.com/ChouSinCe/local-ai/main/")
LOG = HERE / "local_ai.log"
JOBS = {}
GENS = {}   # answers being generated - kept on the PC so a phone can lock / reconnect


def tidy_messages(msgs):
    """Make the history safe for strict templates (Gemma, Mistral...): roles must go
    user / assistant / user ... - drop empty turns (e.g. failed answers) and merge repeats."""
    def parts(c):
        if isinstance(c, list):
            return [p for p in c if not (p.get("type") == "text" and not str(p.get("text", "")).strip())]
        return [{"type": "text", "text": c}] if str(c or "").strip() else []
    system = [m for m in msgs if m.get("role") == "system"]
    out = []
    for m in msgs:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        p = parts(m.get("content"))
        if not p:
            continue
        if not out and role == "assistant":
            continue
        if out and out[-1]["role"] == role:
            out[-1]["parts"] += p
        else:
            out.append({"role": role, "parts": p})
    res = []
    if system:
        res.append({"role": "system", "content": "\n\n".join(str(m.get("content") or "") for m in system)})
    for m in out:
        p = m["parts"]
        if all(x.get("type") == "text" for x in p):
            res.append({"role": m["role"], "content": "\n\n".join(x["text"] for x in p)})
        else:
            res.append({"role": m["role"], "content": p})
    return res


def generate(gen, body):
    """Stream the answer from LM Studio into GENS on the PC, independent of the browser."""
    body["stream"] = True
    if isinstance(body.get("messages"), list):
        body["messages"] = tidy_messages(body["messages"])
    req = urllib.request.Request(f"{API}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as up:
            for raw in up:
                if gen["stop"]:
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    continue
                try:
                    j = json.loads(data)
                except ValueError:
                    continue
                if j.get("error"):
                    err = j["error"]
                    gen["error"] = err if isinstance(err, str) else err.get("message", str(err))
                    break
                delta = (j.get("choices") or [{}])[0].get("delta") or {}
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if r:
                    gen["reasoning"] += r
                    gen["tokens"] += 1
                if delta.get("content"):
                    gen["text"] += delta["content"]
                    gen["tokens"] += 1
    except urllib.error.HTTPError as e:
        gen["error"] = f"LM Studio error {e.code}: {e.read().decode('utf-8', 'replace')[:500]}"
    except Exception as e:  # noqa
        gen["error"] = f"Cannot reach LM Studio at {API}: {e}"
    finally:
        gen["done"] = True
        gen["finished"] = time.time()
        # forget answers older than 6 hours
        for k in [k for k, g in GENS.items() if g.get("finished") and time.time() - g["finished"] > 21600]:
            GENS.pop(k, None)
MEDIA_LOCK = threading.Lock()  # one video/audio at a time


# ---------------- logging / version / self-update ----------------

def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + str(msg)
    print(line, flush=True)
    try:
        if LOG.exists() and LOG.stat().st_size > 2_000_000:
            LOG.replace(LOG.with_suffix(".old.log"))
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def local_version():
    try:
        return (HERE / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"


def fetch(url, timeout=20):
    req = urllib.request.Request(url + ("&" if "?" in url else "?") + f"t={int(time.time())}",
                                 headers={"Cache-Control": "no-cache", "User-Agent": "LocalAI-updater"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def check_update():
    """Return {current, latest, available, files} from GitHub (raises on network error)."""
    manifest = json.loads(fetch(UPDATE_URL + "files.json"))
    cur = local_version()
    return {"current": cur, "latest": manifest.get("version", "?"), "notes": manifest.get("notes", ""),
            "available": manifest.get("version") not in (None, cur), "files": manifest.get("files", [])}


def apply_update():
    """Download every file listed in files.json, check them, back up the current ones, replace."""
    info = check_update()
    if not info["available"]:
        return {"updated": False, "message": f"Already up to date ({info['current']})."}
    staged = {}
    for name in info["files"]:
        if "/" in name or "\\" in name or name.startswith("."):
            raise RuntimeError(f"Refusing unsafe file name in manifest: {name}")
        data = fetch(UPDATE_URL + name)
        if not data:
            raise RuntimeError(f"Downloaded file is empty: {name}")
        staged[name] = data
    tmp = Path(tempfile.mkdtemp(prefix="lai_upd_"))
    try:
        for name, data in staged.items():          # refuse to install Python that does not compile
            (tmp / name).write_bytes(data)
            if name.endswith(".py"):
                py_compile.compile(str(tmp / name), doraise=True)
        backup = HERE / "backup" / time.strftime("%Y%m%d-%H%M%S")
        backup.mkdir(parents=True, exist_ok=True)
        for name in list(staged) + ["VERSION"]:
            if (HERE / name).exists():
                shutil.copy2(HERE / name, backup / name)
        for name in staged:
            shutil.copy2(tmp / name, HERE / name)
        (HERE / "VERSION").write_text(info["latest"], encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"Updated {info['current']} -> {info['latest']} ({len(staged)} files)")
    return {"updated": True, "message": f"Updated to {info['latest']}.", "from": info["current"],
            "to": info["latest"]}


def relaunch(delay=1.0):
    """Start a fresh copy of Local AI (in the background) and end this one."""
    def go():
        time.sleep(delay)
        exe = sys.executable
        pyw = Path(exe).with_name("pythonw.exe")
        if pyw.exists():
            exe = str(pyw)
        args = [exe, str(HERE / "local_ai_chat.py"), "--background", "--wait-port", "--no-update-check"]
        flags = 0
        if os.name == "nt":
            flags = 0x00000008 | 0x00000200          # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
            try:
                subprocess.Popen(args, cwd=str(HERE), creationflags=flags | 0x01000000)  # + BREAKAWAY_FROM_JOB
            except OSError:
                subprocess.Popen(args, cwd=str(HERE), creationflags=flags)
        else:
            subprocess.Popen(args, cwd=str(HERE), start_new_session=True)
        log("Restarting…")
        os._exit(0)
    threading.Thread(target=go, daemon=True).start()


def startup_update_check():
    """At startup: if GitHub has a newer version, install it and restart once."""
    try:
        info = check_update()
        if info["available"]:
            log(f"Update available at startup: {info['current']} -> {info['latest']}")
            apply_update()
            relaunch(0.5)
        else:
            log(f"Up to date ({info['current']})")
    except Exception as e:  # noqa - offline, GitHub down... just keep running
        log(f"Update check skipped: {e}")


# ---------------- media (video / audio) ----------------

def probe_streams(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                        "-show_format", "-show_streams", str(path)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise rv.VideoError(f"Cannot read file: {r.stderr.strip()[:300]}")
    info = json.loads(r.stdout)
    streams = info.get("streams", [])
    duration = float(info.get("format", {}).get("duration", 0) or 0)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    has_video = any(s.get("codec_type") == "video" and
                    not s.get("disposition", {}).get("attached_pic") for s in streams)
    return duration, has_audio, has_video


def media_job(job, path, opts):
    with MEDIA_LOCK:
        job["status"] = "running"
        rv.LOG = lambda m: job["log"].append(m.strip())
        try:
            if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
                raise rv.VideoError("ffmpeg is not installed. Run: winget install Gyan.FFmpeg, then restart.")
            duration, has_audio, has_video = probe_streams(path)
            job["duration"] = rv.fmt_time(duration)
            job["kind"] = "video" if has_video else "audio"
            n_frames = max(1, min(int(opts.get("frames") or 12), 64))

            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                frames = []
                if has_video:
                    job["log"].append("Extracting frames")
                    frames = rv.extract_frames(path, duration, n_frames, 768, tmp)
                    job["thumbs"] = ["data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()
                                     for _, p in frames]
                    job["times"] = [rv.fmt_time(t) for t, _ in frames]
                if has_audio and not opts.get("noAudio"):
                    job["log"].append("Transcribing speech")
                    job["transcript"] = rv.transcribe(path, tmp, opts.get("whisper") or "small",
                                                      opts.get("language") or None)
                if frames:
                    job["log"].append(f"Looking at {len(frames)} frames")
                    job["visual"] = rv.describe_frames(API, opts.get("vision") or rv.DEFAULT_VISION,
                                                       frames, 4)
            job["status"] = "done"
        except rv.VideoError as e:
            job["error"], job["status"] = str(e), "error"
        except Exception as e:  # noqa
            job["error"], job["status"] = f"{e}\n{traceback.format_exc(limit=2)}", "error"
        finally:
            rv.LOG = print
            try:
                if job.get("kind") == "video" and job["status"] == "done":
                    keep_video(job, path)      # kept for "Make highlight"
                else:
                    Path(path).unlink()
                Path(path).parent.rmdir()
            except OSError:
                pass


VIDEO_STORE = HERE / "videos"


def keep_video(job, path):
    """Move an attached video to Local AI\\videos\\<id>\\ so it can be made into a highlight.
    Keeps the 10 newest; older ones (and their highlights) are deleted."""
    dest = VIDEO_STORE / job["id"]
    dest.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dest / Path(path).name))
    job["saved"] = True
    old = sorted((d for d in VIDEO_STORE.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
    for d in old[10:]:
        shutil.rmtree(d, ignore_errors=True)


# ---------------- documents ----------------

def extract_doc(path):
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise rv.VideoError("To read PDFs run: pip install pypdf  (then restart)")
        reader = PdfReader(str(path))
        pages = [f"--- page {i + 1} ---\n{(p.extract_text() or '').strip()}" for i, p in enumerate(reader.pages)]
        text = "\n\n".join(pages).strip()
        if len(text.replace("-", "").replace("page", "").strip()) < 20:
            raise rv.VideoError("This PDF has no text layer (scanned). Take screenshots of the pages and attach them as images instead.")
        return text
    if ext == ".docx":
        try:
            import docx
        except ImportError:
            raise rv.VideoError("To read Word files run: pip install python-docx  (then restart)")
        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts)
    raise rv.VideoError(f"Unsupported document type: {ext}")


# ---------------- Word export ----------------

def build_docx(data):
    try:
        import docx
        from docx.shared import Inches, Pt, RGBColor
    except ImportError:
        raise rv.VideoError("To export Word files run: pip install python-docx  (then restart)")
    import io
    d = docx.Document()
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(11)
    title = (data.get("title") or "Document").strip()
    d.add_heading(title, level=0)
    if data.get("subtitle"):
        p = d.add_paragraph(data["subtitle"])
        p.runs[0].font.color.rgb = RGBColor(0x70, 0x70, 0x70)
    for b in data.get("blocks", []):
        t = b.get("t")
        text = (b.get("text") or "").strip()
        if t == "h":
            d.add_heading(text, level=min(max(int(b.get("level", 2)), 1), 3))
        elif t == "p" and text:
            d.add_paragraph(text)
        elif t == "li" and text:
            d.add_paragraph(text, style="List Number" if b.get("ordered") else "List Bullet")
        elif t == "code" and text:
            p = d.add_paragraph()
            r = p.add_run(text)
            r.font.name, r.font.size = "Consolas", Pt(9.5)
        elif t == "table" and b.get("rows"):
            rows = b["rows"]
            cols = max(len(r) for r in rows)
            tbl = d.add_table(rows=len(rows), cols=cols)
            tbl.style = "Table Grid"
            for i, row in enumerate(rows):
                for j in range(cols):
                    cell = tbl.cell(i, j)
                    cell.text = row[j] if j < len(row) else ""
                    if i == 0:
                        for r in cell.paragraphs[0].runs:
                            r.bold = True
            d.add_paragraph()
        elif t == "img" and str(b.get("src", "")).startswith("data:image"):
            raw = base64.b64decode(b["src"].split(",", 1)[1])
            d.add_picture(io.BytesIO(raw), width=Inches(6))
            if b.get("caption"):
                cp = d.add_paragraph(b["caption"])
                cp.runs[0].italic = True
                cp.runs[0].font.size = Pt(9)
                cp.runs[0].font.color.rgb = RGBColor(0x70, 0x70, 0x70)
    out = io.BytesIO()
    d.save(out)
    return out.getvalue()


# ---------------- HTTP ----------------

def save_upload(handler):
    name = Path(unquote(handler.headers.get("X-Filename", "file"))).name or "file"
    length = int(handler.headers.get("Content-Length", 0))
    tmpdir = Path(tempfile.mkdtemp(prefix="lai_"))
    path = tmpdir / name
    remaining = length
    with open(path, "wb") as f:
        while remaining > 0:
            chunk = handler.rfile.read(min(1 << 20, remaining))
            if not chunk:
                break
            f.write(chunk)
            remaining -= len(chunk)
    return name, path


# ---------- LM Studio remote control (uses LM Studio's own "lms" command-line tool) ----------
LMS_JOBS = {}
SAFE_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@:+-]{0,200}$")


def find_lms():
    for c in (shutil.which("lms"), str(Path.home() / ".lmstudio" / "bin" / "lms.exe"),
              str(Path.home() / ".lmstudio" / "bin" / "lms"), str(Path.home() / ".cache" / "lm-studio" / "bin" / "lms.exe")):
        if c and Path(c).exists():
            return c
    return None


def lms_run(args, timeout=60):
    exe = find_lms()
    if not exe:
        raise RuntimeError("LM Studio's 'lms' tool was not found on the PC. Open LM Studio once, then try again.")
    flags = 0x08000000 if os.name == "nt" else 0          # no console window
    r = subprocess.run([exe] + args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, creationflags=flags)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def lms_json(args):
    code, out = lms_run(args + ["--json"], timeout=40)
    m = re.search(r"(\[.*\]|\{.*\})", out, re.S)
    try:
        return json.loads(m.group(1)) if m else []
    except Exception:
        return []


def lms_status():
    loaded = lms_json(["ps"])
    if isinstance(loaded, dict):
        loaded = loaded.get("models") or loaded.get("data") or []
    models = lms_json(["ls"])
    if isinstance(models, dict):
        models = models.get("models") or models.get("data") or []
    def key(m): return m.get("modelKey") or m.get("identifier") or m.get("path") or m.get("id") or "?"
    out_loaded = [{"id": m.get("identifier") or key(m), "key": key(m)} for m in loaded if isinstance(m, dict)]
    out_models = []
    for m in models:
        if not isinstance(m, dict) or (m.get("type") or "llm") == "embedding":
            continue
        size = m.get("sizeBytes") or m.get("size") or 0
        out_models.append({"key": key(m), "name": m.get("displayName") or key(m),
                           "vision": bool(m.get("vision")), "gb": round(size / 1e9, 1) if size else None})
    return {"ok": True, "loaded": out_loaded, "models": out_models}


def lms_job(args, label, timeout=7200):
    jid = uuid.uuid4().hex[:10]
    job = LMS_JOBS[jid] = {"label": label, "log": "", "done": False, "ok": None}
    def run():
        exe = find_lms()
        if not exe:
            job.update(log="LM Studio's 'lms' tool was not found on the PC.", done=True, ok=False); return
        log(f"LM Studio: {label}")
        try:
            flags = 0x08000000 if os.name == "nt" else 0
            p = subprocess.Popen([exe] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 encoding="utf-8", errors="replace", creationflags=flags)
            start = time.time()
            for line in p.stdout:
                line = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", line).replace("\r", "\n")
                job["log"] = (job["log"] + line)[-4000:]
                if time.time() - start > timeout:
                    p.kill(); break
            p.wait()
            job.update(done=True, ok=(p.returncode == 0))
        except Exception as e:  # noqa
            job.update(log=job["log"] + f"\n{e}", done=True, ok=False)
    threading.Thread(target=run, daemon=True).start()
    return jid


# ---------- speech-to-text service (used by the robot on the Pi) ----------
STT_MODEL_NAME = os.environ.get("LOCALAI_STT_MODEL", "large-v3-turbo")
_STT = {"model": None, "lock": threading.Lock()}


def stt_transcribe(wav_bytes, language="en", prompt=""):
    import io, wave
    import numpy as np
    with wave.open(io.BytesIO(wav_bytes)) as w:
        rate, ch = w.getframerate(), w.getnchannels()
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    if rate != 16000 and len(a):
        a = np.interp(np.linspace(0, len(a), int(len(a) * 16000 / rate), endpoint=False),
                      np.arange(len(a)), a).astype(np.float32)
    with _STT["lock"]:
        if _STT["model"] is None:
            from faster_whisper import WhisperModel
            log(f"Loading speech model {STT_MODEL_NAME} (first time downloads it)...")
            _STT["model"] = WhisperModel(STT_MODEL_NAME, device="cpu", compute_type="int8",
                                         cpu_threads=max(2, (os.cpu_count() or 4) - 2))
        segs, _ = _STT["model"].transcribe(a, language=language or None, beam_size=3, vad_filter=True,
                                           initial_prompt=prompt or None, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()


# ---------------- trip video (highlight reel) ----------------

REEL_JOBS = {}
REEL_LOCK = threading.Lock()
AUDIO_EXT = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus"}
STYLE_KEYS = ("title", "music", "colour", "denoise", "subs", "lang")


def style_from(body):
    st = {}
    for k in STYLE_KEYS:
        if k in body:
            v = body[k]
            st[k] = bool(v) if k in ("colour", "denoise", "subs") else str(v or "").strip()
    if st.get("music") and Path(st["music"]).name != st["music"]:
        st["music"] = Path(st["music"]).name          # only files inside the trip folder
    return st
MEDIA_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp",
             ".mp4", ".mov", ".m4v", ".mts", ".m2ts", ".avi", ".mkv", ".3gp"}


def reel_browse(path):
    """Folders to pick from: the drives (Windows) when path is empty, else sub-folders."""
    if not path:
        if os.name == "nt":
            import string
            drives = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
            return {"path": "", "parent": None, "folders": drives, "media": 0}
        path = "/"
    p = Path(path)
    if not p.is_dir():
        raise ValueError(f"Not a folder: {path}")
    folders, media, audio = [], 0, []
    try:
        for e in sorted(os.scandir(p), key=lambda e: e.name.lower()):
            try:
                if e.is_dir() and not e.name.startswith((".", "$")) and e.name != "_reel":
                    folders.append(e.name)
                elif e.is_file() and Path(e.name).suffix.lower() in MEDIA_EXT:
                    media += 1
                elif e.is_file() and Path(e.name).suffix.lower() in AUDIO_EXT:
                    audio.append(e.name)
            except OSError:
                pass
    except PermissionError:
        raise ValueError(f"No permission to open {path}")
    parent = str(p.parent) if p.parent != p else ("" if os.name == "nt" else None)
    return {"path": str(p), "parent": parent, "folders": folders, "media": media, "audio": audio,
            "has_video": (p / "_reel" / f"{p.name}_highlights.mp4").exists()}


# Photos / videos uploaded from a phone go to <TRIP_STORE>\<trip name>\
TRIP_STORE = Path(os.environ.get("LOCALAI_TRIP_DIR") or
                  (r"D:\Trips from phone" if os.name == "nt" and os.path.isdir("D:\\") else HERE / "trips"))
BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def clean_name(s, fallback):
    s = BAD_NAME.sub("_", str(s or "")).strip(" .")
    return s[:120] or fallback


def trip_dir(name):
    return TRIP_STORE / clean_name(name, time.strftime("Trip %Y-%m-%d"))


def reel_upcheck(body):
    """Which of the phone's files still need uploading (same name and size already there = skip)."""
    folder = trip_dir(body.get("trip"))
    need = []
    for f in body.get("files") or []:
        name = clean_name(Path(str(f.get("name", ""))).name, "file")
        dest = folder / name
        if not (dest.is_file() and dest.stat().st_size == int(f.get("size") or -1)):
            need.append(f.get("name"))
    return {"ok": True, "folder": str(folder), "need": need}


def reel_upload(handler):
    """Save one uploaded photo / video into the trip folder (body = the raw file)."""
    length = int(handler.headers.get("Content-Length", 0))
    name = clean_name(Path(unquote(handler.headers.get("X-Filename", ""))).name, "")
    folder = trip_dir(unquote(handler.headers.get("X-Trip", "")))
    if not name or Path(name).suffix.lower() not in MEDIA_EXT | AUDIO_EXT:
        handler.rfile.read(length)
        return handler.send(200, {"ok": False, "error": f"Not a photo, video or music file: {name or '?'}"})
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    if dest.exists() and dest.stat().st_size != length:      # same name, different file
        stem, ext, i = dest.stem, dest.suffix, 2
        while (folder / f"{stem}_{i}{ext}").exists():
            i += 1
        dest = folder / f"{stem}_{i}{ext}"
    part = folder / f".{dest.name}.part"
    left = length
    try:
        with open(part, "wb") as f:
            while left > 0:
                chunk = handler.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left:
            raise IOError("upload was cut off")
        os.replace(part, dest)
    except Exception as e:  # noqa
        part.unlink(missing_ok=True)
        return handler.send(200, {"ok": False, "error": str(e)})
    try:   # keep the phone's file time (used when a photo / video has no date inside)
        ms = float(handler.headers.get("X-Modified") or 0)
        if ms > 0:
            os.utime(dest, (ms / 1000, ms / 1000))
    except (ValueError, OSError):
        pass
    return handler.send(200, {"ok": True, "folder": str(folder), "name": dest.name})


def reel_public(job):
    out = {k: job.get(k) for k in ("id", "folder", "status", "error", "progress", "started", "finished")}
    out["log"] = job["log"][-60:]
    out["video"] = bool(job.get("out"))
    out["style"] = (job.get("plan") or {}).get("style")
    plan = job.get("plan") or {}
    out["items"] = [{k: it.get(k) for k in ("id", "type", "time", "score", "desc", "dur", "keep")}
                    | {"name": Path(it["src"]).name} for it in plan.get("items", [])]
    return out


def reel_run(job, opts, render_only=False):
    import trip_video as tv
    with REEL_LOCK:
        job["status"], job["error"] = "running", None
        job["log"].append("Started" if not render_only else "Re-making the video with your picks")

        def lg(m):
            job["log"].append(str(m))
            log("reel: " + str(m))
        try:
            if render_only:
                job["out"] = str(tv.render(job["plan"], job["folder"], lg, lambda: job["stop"],
                                           lambda f: job.__setitem__("progress", round(f, 3))))
                tv.save_json(tv.work_dir(job["folder"]) / "plan.json", job["plan"])
            else:
                plan, out = tv.make(job["folder"], opts, lg, lambda: job["stop"],
                                    lambda f: job.__setitem__("progress", round(f, 3)), api=API)
                job["plan"], job["out"] = plan, str(out) if out else None
            job["status"] = "done"
        except tv.Stopped:
            job["status"] = "stopped"
            job["log"].append("Stopped. Run again to continue - finished AI work is kept.")
        except ValueError as e:
            job["status"], job["error"] = "error", str(e)
        except Exception as e:  # noqa
            job["status"], job["error"] = "error", f"{e}"
            log(traceback.format_exc())
        finally:
            job["stop"] = False
            job["finished"] = time.time()


def reel_open(folder):
    """A job object for a folder that already has results (e.g. after Local AI restarted)."""
    import trip_video as tv
    plan = tv.load_json(tv.work_dir(folder) / "plan.json", None)
    if not plan:
        return None
    jid = uuid.uuid4().hex[:10]
    out = tv.out_path(folder)
    job = {"id": jid, "folder": str(Path(folder).resolve()), "status": "done", "error": None,
           "progress": 1.0, "log": ["Loaded earlier results"], "stop": False, "plan": plan,
           "out": str(out) if out.exists() else None, "started": time.time(), "finished": time.time()}
    REEL_JOBS[jid] = job
    return job


def send_file_range(handler, path, ctype, download_name=None):
    """Serve a big file with HTTP Range support (needed for video seeking on phones)."""
    size = os.path.getsize(path)
    start, end = 0, size - 1
    rng = handler.headers.get("Range")
    m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
    if m and (m.group(1) or m.group(2)):
        if m.group(1):
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else size - 1
        else:
            start = max(0, size - int(m.group(2)))
        end = min(end, size - 1)
        handler.send_response(206)
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    else:
        handler.send_response(200)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Content-Length", str(end - start + 1))
    if download_name:
        handler.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
    handler.end_headers()
    with open(path, "rb") as f:
        f.seek(start)
        left = end - start + 1
        try:
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                handler.wfile.write(chunk)
                left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


def reel_get(handler):
    from urllib.parse import urlparse, parse_qs
    u = urlparse(handler.path)
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    parts = u.path.split("/")      # ['', 'api', 'reel', action, id, extra]
    action = parts[3] if len(parts) > 3 else ""
    if action == "browse":
        try:
            return handler.send(200, {"ok": True, **reel_browse(q.get("path", ""))})
        except Exception as e:  # noqa
            return handler.send(200, {"ok": False, "error": str(e)})
    if action == "open":
        job = reel_open(q.get("folder", ""))
        return handler.send(200, {"ok": bool(job), **(reel_public(job) if job else {"error": "No results yet"})})
    job = REEL_JOBS.get(parts[4] if len(parts) > 4 else "")
    if not job:
        return handler.send(404, {"error": "This job is no longer on the PC (Local AI was restarted)."})
    if action == "job":
        return handler.send(200, reel_public(job))
    if action == "thumb":
        tid = parts[5].removesuffix(".jpg") if len(parts) > 5 else ""
        f = Path(job["folder"]) / "_reel" / "thumbs" / f"{tid}.jpg"
        if not re.fullmatch(r"[0-9a-f]{12}(_\d+)?", tid) or not f.exists():
            return handler.send(404, {"error": "no thumbnail"})
        return handler.send(200, f.read_bytes(), "image/jpeg")
    if action == "video":
        if not job.get("out") or not os.path.exists(job["out"]):
            return handler.send(404, {"error": "no video yet"})
        name = Path(job["out"]).name
        if Path(job["folder"]).parent == VIDEO_STORE:      # a chat video: name it after the original
            src = [f for f in Path(job["folder"]).iterdir() if f.is_file()]
            if src:
                name = f"{src[0].stem}_highlight.mp4"
        return send_file_range(handler, job["out"], "video/mp4", name if q.get("dl") else None)
    return handler.send(404, {"error": "not found"})


def reel_post(handler):
    parts = handler.path.split("?")[0].split("/")
    action = parts[3] if len(parts) > 3 else ""
    if action == "upload":
        return reel_upload(handler)
    body = handler.read_json()
    if action == "upcheck":
        return handler.send(200, reel_upcheck(body))
    if action == "start":
        try:
            import trip_video  # noqa: F401  (numpy / pillow present?)
        except ImportError as e:
            return handler.send(200, {"ok": False, "error": f"Missing package ({e}). Run setup_local_ai.bat once."})
        folder = (body.get("folder") or "").strip().strip('"')
        if body.get("video"):
            if not re.fullmatch(r"[0-9a-f]{10}", body["video"]):
                return handler.send(200, {"ok": False, "error": "Bad video id"})
            folder = str(VIDEO_STORE / body["video"])
            if not Path(folder).is_dir():
                return handler.send(200, {"ok": False, "error": "This video is no longer kept on the PC - attach it again."})
        if not folder or not Path(folder).is_dir():
            return handler.send(200, {"ok": False, "error": f"Folder not found: {folder}"})
        if any(j["status"] == "running" for j in REEL_JOBS.values()):
            return handler.send(200, {"ok": False, "error": "A trip video is already being made. Stop it first."})
        jid = uuid.uuid4().hex[:10]
        job = {"id": jid, "folder": str(Path(folder).resolve()), "status": "queued", "error": None,
               "progress": 0.0, "log": [], "stop": False, "plan": None, "out": None,
               "started": time.time(), "finished": None}
        REEL_JOBS[jid] = job
        opts = {"length": float(body.get("length") or 180), "min_score": float(body.get("minScore") or 5),
                "model": body.get("model") or None, "no_ai": bool(body.get("noAi")),
                "tz": float(body["tz"]) if body.get("tz") not in (None, "") else None, **style_from(body)}
        threading.Thread(target=reel_run, args=(job, opts), daemon=True).start()
        return handler.send(200, {"ok": True, "id": jid})
    job = REEL_JOBS.get(parts[4] if len(parts) > 4 else "")
    if not job:
        return handler.send(404, {"ok": False, "error": "This job is no longer on the PC."})
    if action == "stop":
        job["stop"] = True
        return handler.send(200, {"ok": True})
    if action == "render":
        if job["status"] == "running":
            return handler.send(200, {"ok": False, "error": "Still working - wait or stop it first."})
        job["plan"]["style"] = {**(job["plan"].get("style") or {}), **style_from(body)}
        keep = set(body.get("keep") or [])
        for it in job["plan"]["items"]:
            it["keep"] = it["id"] in keep
        if not keep:
            return handler.send(200, {"ok": False, "error": "Tick at least one item."})
        job["progress"] = 0.8
        threading.Thread(target=reel_run, args=(job, {}, True), daemon=True).start()
        return handler.send(200, {"ok": True})
    return handler.send(404, {"ok": False, "error": "not found"})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def read_json(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    # ----- GET -----
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self.send(200, (HERE / "chat_ui.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/models":
            try:
                with urllib.request.urlopen(f"{API}/models", timeout=5) as r:
                    ids = [m["id"] for m in json.loads(r.read()).get("data", []) if "embed" not in m["id"]]
                return self.send(200, {"ok": True, "models": ids})
            except Exception as e:
                return self.send(200, {"ok": False, "error": str(e), "models": []})
        if self.path == "/api/version":
            return self.send(200, {"version": local_version()})
        if self.path == "/api/update/check":
            try:
                info = check_update()
                info.pop("files", None)
                return self.send(200, {"ok": True, **info})
            except Exception as e:  # noqa
                return self.send(200, {"ok": False, "error": f"Cannot reach GitHub: {e}", "current": local_version()})
        if self.path.startswith("/api/gen/"):
            gen = GENS.get(self.path.rsplit("/", 1)[-1])
            if not gen:
                return self.send(404, {"error": "This answer is no longer on the PC (Local AI was restarted)."})
            return self.send(200, {k: gen[k] for k in ("text", "reasoning", "tokens", "done", "error")})
        if self.path == "/api/lms/status":
            try:
                return self.send(200, lms_status())
            except Exception as e:  # noqa
                return self.send(200, {"ok": False, "error": str(e)})
        if self.path.startswith("/api/lms/job/"):
            job = LMS_JOBS.get(self.path.rsplit("/", 1)[-1])
            return self.send(200 if job else 404, job or {"error": "unknown job"})
        if self.path.startswith("/api/reel/"):
            return reel_get(self)
        if self.path.startswith("/api/job/"):
            job = JOBS.get(self.path.rsplit("/", 1)[-1])
            return self.send(200 if job else 404, job or {"error": "unknown job"})
        self.send(404, {"error": "not found"})

    # ----- POST -----
    def do_POST(self):
        if self.path.startswith("/api/reel/"):
            return reel_post(self)
        if self.path.startswith("/api/transcribe"):
            from urllib.parse import urlparse, parse_qs
            q = parse_qs(urlparse(self.path).query)
            n = int(self.headers.get("Content-Length", 0))
            if not n or n > 20_000_000:
                return self.send(400, {"error": "send a WAV file (max 20 MB)"})
            data = self.rfile.read(n)
            t0 = time.time()
            try:
                text = stt_transcribe(data, (q.get("lang") or ["en"])[0], (q.get("prompt") or [""])[0])
            except Exception as e:  # noqa
                return self.send(200, {"ok": False, "error": str(e)})
            return self.send(200, {"ok": True, "text": text, "seconds": round(time.time() - t0, 2), "model": STT_MODEL_NAME})
        if self.path == "/api/update/apply":
            try:
                res = apply_update()
            except Exception as e:  # noqa
                log(f"Update failed: {e}")
                return self.send(200, {"ok": False, "error": f"Update failed, nothing was changed: {e}"})
            self.send(200, {"ok": True, **res})
            if res.get("updated"):
                relaunch()
            return
        if self.path.startswith("/api/lms/"):
            body = self.read_json()
            action = self.path.rsplit("/", 1)[-1]
            model = str(body.get("model") or "").strip()
            if action in ("load", "unload", "download") and model and not SAFE_MODEL.match(model):
                return self.send(200, {"ok": False, "error": "That model name has characters I can't use."})
            try:
                if action == "unload":
                    code, out = lms_run(["unload", model] if model else ["unload", "--all"], timeout=120)
                    return self.send(200, {"ok": code == 0, "message": out.strip()[-800:] or "Unloaded."})
                if action == "restart":
                    lms_run(["server", "stop"], timeout=60)
                    code, out = lms_run(["server", "start"], timeout=120)
                    return self.send(200, {"ok": code == 0, "message": out.strip()[-800:] or "LM Studio server restarted."})
                if action == "load" and model:
                    args = ["load", model, "-y"]
                    ctx = int(body.get("context") or 0)
                    if ctx >= 2048:
                        args += ["--context-length", str(ctx)]
                    return self.send(200, {"ok": True, "job": lms_job(args, f"load {model}", timeout=900)})
                if action == "download" and model:
                    return self.send(200, {"ok": True, "job": lms_job(["get", model, "-y"], f"download {model}")})
            except Exception as e:  # noqa
                return self.send(200, {"ok": False, "error": str(e)})
            return self.send(400, {"ok": False, "error": "unknown LM Studio action"})
        if self.path == "/api/restart":
            self.send(200, {"ok": True})
            relaunch()
            return
        if self.path == "/api/stop":
            self.send(200, {"ok": True})
            log("Stopped from the app")
            threading.Timer(0.5, lambda: os._exit(0)).start()
            return
        if self.path == "/api/chat":
            body = self.read_json()
            gid = uuid.uuid4().hex[:12]
            GENS[gid] = {"text": "", "reasoning": "", "tokens": 0, "done": False, "error": "", "stop": False}
            threading.Thread(target=generate, args=(GENS[gid], body), daemon=True).start()
            return self.send(200, {"id": gid})
        if self.path.startswith("/api/gen/") and self.path.endswith("/stop"):
            gen = GENS.get(self.path.split("/")[3])
            if gen:
                gen["stop"] = True
            return self.send(200, {"ok": True})
        if self.path == "/api/media":
            opts = json.loads(unquote(self.headers.get("X-Options", "%7B%7D")) or "{}")
            name, path = save_upload(self)
            jid = uuid.uuid4().hex[:10]
            JOBS[jid] = {"id": jid, "name": name, "status": "queued", "log": [], "thumbs": [], "times": [],
                         "visual": "", "transcript": "", "error": "", "duration": "", "kind": ""}
            threading.Thread(target=media_job, args=(JOBS[jid], path, opts), daemon=True).start()
            return self.send(200, {"id": jid})
        if self.path == "/api/docx":
            try:
                data = self.read_json()
                return self.send(200, build_docx(data),
                                 "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            except rv.VideoError as e:
                return self.send(400, {"error": str(e)})
            except Exception as e:  # noqa
                return self.send(500, {"error": f"Could not build Word file: {e}"})
        if self.path == "/api/extract":
            name, path = save_upload(self)
            try:
                return self.send(200, {"ok": True, "text": extract_doc(path)})
            except rv.VideoError as e:
                return self.send(200, {"ok": False, "error": str(e)})
            except Exception as e:  # noqa
                return self.send(200, {"ok": False, "error": f"Could not read {name}: {e}"})
            finally:
                try:
                    path.unlink()
                    path.parent.rmdir()
                except OSError:
                    pass
        self.send(404, {"error": "not found"})

    def proxy_chat(self):
        body = self.read_json()
        body["stream"] = True
        if isinstance(body.get("messages"), list):
            body["messages"] = tidy_messages(body["messages"])
        req = urllib.request.Request(f"{API}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with urllib.request.urlopen(req, timeout=1800) as up:
                for line in up:
                    self.wfile.write(line)
                    self.wfile.flush()
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:500]
            self.wfile.write(f"data: {json.dumps({'error': f'LM Studio error {e.code}: {msg}'})}\n\n".encode())
        except (BrokenPipeError, ConnectionResetError):
            pass  # user pressed Stop
        except Exception as e:  # noqa
            self.wfile.write(f"data: {json.dumps({'error': f'Cannot reach LM Studio at {API}: {e}'})}\n\n".encode())


def bind_server(wait):
    """Bind the port; when restarting, wait for the old copy to let go of it."""
    deadline = time.time() + (30 if wait else 0)
    while True:
        try:
            return ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
        except OSError:
            if time.time() > deadline:
                raise
            time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser(description="Local AI")
    ap.add_argument("--background", action="store_true", help="no browser window (used by autostart)")
    ap.add_argument("--wait-port", action="store_true", help="wait for the port (used when restarting)")
    ap.add_argument("--no-update-check", action="store_true", help="skip the GitHub update check at start")
    a = ap.parse_args()
    if not (HERE / "chat_ui.html").exists():
        raise SystemExit("chat_ui.html is missing - put it in the same folder as local_ai_chat.py")
    try:
        server = bind_server(a.wait_port)
    except OSError:
        log(f"Port {PORT} is already in use - Local AI is probably already running.")
        if not a.background:
            webbrowser.open(f"http://localhost:{PORT}")
        return
    url = f"http://localhost:{PORT}"
    log(f"Local AI {local_version()} running at {url}")
    if not a.background:
        print("Keep this window open; close it to stop. (Or run setup_local_ai.bat to run it in the background.)")
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    if not a.no_update_check:
        threading.Thread(target=startup_update_check, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
