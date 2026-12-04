"""
read_video.py - let your local AI "watch" a video.

How it works (all offline, on your PC):
  1. ffmpeg pulls evenly spaced frames from the video (pictures).
  2. faster-whisper transcribes the speech (sound -> text).
  3. Frames are sent to your LM Studio vision model (e.g. Qwen2.5-VL 7B)
     in small batches to describe what happens on screen.
  4. A text model writes the final summary / answers your question.
  5. Result is saved as <video name>_summary.md next to the video.

Setup (once):
  winget install Gyan.FFmpeg
  pip install faster-whisper
  LM Studio -> Settings -> Local Model API -> start the server (port 1234)

Usage:
  python read_video.py IMG_1098.MOV
  python read_video.py meeting.mp4 --question "Write MoM for this meeting"
  python read_video.py demo.mp4 --text-model qwen3-14b --frames 16
"""

import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_API = "http://localhost:1234/v1"
DEFAULT_VISION = "qwen2.5-vl-7b-instruct"


def LOG(msg):
    """Progress output; the web app swaps this out."""
    print(msg, flush=True)


class VideoError(Exception):
    def __init__(self, msg, code=None):
        super().__init__(msg)
        self.code = code


# ---------- helpers ----------

def need(tool):
    if shutil.which(tool) is None:
        sys.exit(f"ERROR: '{tool}' not found. Install it with: winget install Gyan.FFmpeg "
                 f"(then close and reopen PowerShell).")


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def probe(video):
    r = run(["ffprobe", "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", str(video)])
    if r.returncode != 0:
        raise VideoError(f"Cannot read video: {r.stderr.strip()}")
    info = json.loads(r.stdout)
    duration = float(info.get("format", {}).get("duration", 0) or 0)
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    return duration, has_audio


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def chat(api, model, messages, max_tokens=4000, timeout=900):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(f"{api}/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:   # LM Studio answered, but refused: show its real reason
        try:
            detail = json.loads(e.read().decode("utf-8", "replace")).get("error")
            detail = detail.get("message") if isinstance(detail, dict) else detail
        except Exception:
            detail = None
        raise VideoError(f"LM Studio refused the request for model '{model}' "
                         f"(HTTP {e.code}): {detail or e.reason}", code=e.code)
    except urllib.error.URLError as e:
        raise VideoError(f"Cannot reach LM Studio at {api} ({e}). "
                         f"Start it: LM Studio -> Settings -> Local Model API -> Start server.")
    text = data["choices"][0]["message"].get("content") or ""
    # Qwen3 and similar put reasoning in <think> tags - drop it
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def list_models(api):
    try:
        with urllib.request.urlopen(f"{api}/models", timeout=10) as resp:
            return [m["id"] for m in json.loads(resp.read().decode("utf-8")).get("data", [])]
    except Exception:
        return []


# ---------- steps ----------

def extract_frames(video, duration, n_frames, width, out_dir):
    if duration <= 0:
        duration = 60.0
    n_frames = max(1, n_frames)
    step = duration / n_frames
    frames = []
    for i in range(n_frames):
        t = step * i + step / 2  # middle of each slice
        out = out_dir / f"frame_{i:03d}.jpg"
        r = run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
                 "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "4", str(out)])
        if r.returncode == 0 and out.exists():
            frames.append((t, out))
    return frames


def transcribe(video, out_dir, whisper_model, language):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        LOG("  (skipping speech: run 'pip install faster-whisper' to enable it)")
        return ""
    wav = out_dir / "audio.wav"
    r = run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
             "-vn", "-ac", "1", "-ar", "16000", str(wav)])
    if r.returncode != 0:
        LOG("  (could not extract audio)")
        return ""
    LOG(f"  loading Whisper '{whisper_model}' on CPU (first run downloads it)...")
    try:
        # Read the 16 kHz mono WAV ourselves and pass raw samples, so faster-whisper
        # never calls PyAV (newer PyAV versions break its decode_audio()).
        import wave
        import numpy as np
        with wave.open(str(wav), "rb") as w:
            pcm = w.readframes(w.getnframes())
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return ""
        model = WhisperModel(whisper_model, device="cpu", compute_type="int8")
        segments, info = model.transcribe(audio, language=language, vad_filter=True)
        lines = [f"[{fmt_time(s.start)}] {s.text.strip()}" for s in segments if s.text.strip()]
        return "\n".join(lines)
    except Exception as e:  # speech is optional - keep going with visuals only
        LOG(f"  (speech skipped: {e})")
        return ""


def loaded_vision_model(api):
    """The vision model LM Studio has loaded right now (None if unknown)."""
    try:
        base = api.rsplit("/v1", 1)[0]
        with urllib.request.urlopen(f"{base}/api/v0/models", timeout=10) as resp:
            models = json.loads(resp.read().decode("utf-8")).get("data", [])
        for m in models:
            if m.get("state") == "loaded" and m.get("type") == "vlm":
                return m.get("id")
    except Exception:
        pass
    return None


def describe_frames(api, model, frames, batch):
    notes, i, switched = [], 0, False
    while i < len(frames):
        chunk = frames[i:i + batch]
        try:
            notes.append(_describe_chunk(api, model, chunk, i, len(frames)))
            i += len(chunk)
        except VideoError as e:
            if getattr(e, "code", None) not in (400, 404, 500):
                raise
            other = None if switched else loaded_vision_model(api)
            if other and other != model:          # use the vision model that is already loaded
                LOG(f"  '{model}' failed ({e}); using loaded model '{other}' instead")
                model, switched = other, True
            elif batch > 1:                        # too many pictures at once: send fewer
                batch = max(1, batch // 2)
                LOG(f"  request too big, retrying with {batch} frame(s) at a time")
            else:
                raise
    return "\n".join(notes)


def _describe_chunk(api, model, chunk, i, total):
    content = [{"type": "text", "text":
                "These are frames from one video, in time order. For each frame, "
                "describe briefly what is shown (people, actions, screen content, any "
                "readable text). Start each line with its timestamp.\n" +
                "\n".join(f"Frame {j + 1} = {fmt_time(t)}" for j, (t, _) in enumerate(chunk))}]
    for t, path in chunk:
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    LOG(f"  frames {i + 1}-{i + len(chunk)} of {total}...")
    return chat(api, model, [{"role": "user", "content": content}], max_tokens=3000)


def summarise(api, model, video_name, duration, visual, transcript, question):
    prompt = (
        f"You are given notes about a video '{video_name}' (length {fmt_time(duration)}).\n\n"
        f"VISUAL NOTES (from frames):\n{visual or '(none)'}\n\n"
        f"SPEECH TRANSCRIPT:\n{transcript or '(no speech)'}\n\n"
        f"TASK: {question}\n"
        "Use only these notes. If something is unclear, say so instead of guessing. /no_think"
    )
    return chat(api, model, [{"role": "user", "content": prompt}], max_tokens=1500)


# ---------- main ----------

def main():
    try:
        _main()
    except VideoError as e:
        sys.exit(f"ERROR: {e}")


def _main():
    p = argparse.ArgumentParser(description="Let your local LM Studio AI read a video.")
    p.add_argument("video", help="path to the video file (.mp4, .mov, .mkv ...)")
    p.add_argument("--question", default="Summarise what this video is about: "
                   "a short overview, then the key moments with timestamps.")
    p.add_argument("--vision-model", default=DEFAULT_VISION,
                   help=f"LM Studio vision model id (default {DEFAULT_VISION})")
    p.add_argument("--text-model", default=None,
                   help="model for the final summary, e.g. qwen3-14b (default: the vision model)")
    p.add_argument("--frames", type=int, default=12, help="how many frames to look at (default 12)")
    p.add_argument("--batch", type=int, default=4, help="frames per request (default 4)")
    p.add_argument("--width", type=int, default=768, help="frame width in pixels (default 768)")
    p.add_argument("--whisper", default="small",
                   help="Whisper size: base, small, medium, large-v3-turbo (default small)")
    p.add_argument("--language", default=None, help="speech language, e.g. en, zh (default auto)")
    p.add_argument("--no-audio", action="store_true", help="skip speech transcription")
    p.add_argument("--api", default=DEFAULT_API, help=f"LM Studio API (default {DEFAULT_API})")
    a = p.parse_args()

    video = Path(a.video).expanduser().resolve()
    if not video.exists():
        sys.exit(f"ERROR: file not found: {video}")
    need("ffmpeg")
    need("ffprobe")

    models = list_models(a.api)
    if models and a.vision_model not in models:
        print(f"NOTE: '{a.vision_model}' not in LM Studio's list. Available: {', '.join(models)}")
        print("      Use --vision-model <id> with the exact id shown above.")
    text_model = a.text_model or a.vision_model

    start = time.time()
    duration, has_audio = probe(video)
    print(f"Video: {video.name}  length {fmt_time(duration)}  audio: {'yes' if has_audio else 'no'}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print("1/4 Extracting frames...")
        frames = extract_frames(video, duration, a.frames, a.width, tmp)
        print(f"  got {len(frames)} frames")

        transcript = ""
        if has_audio and not a.no_audio:
            print("2/4 Transcribing speech...")
            transcript = transcribe(video, tmp, a.whisper, a.language)
            print(f"  {len(transcript.splitlines())} lines of speech")
        else:
            print("2/4 No speech to transcribe")

        print(f"3/4 Looking at frames with {a.vision_model}...")
        visual = describe_frames(a.api, a.vision_model, frames, a.batch) if frames else ""

    print(f"4/4 Writing the answer with {text_model}...")
    answer = summarise(a.api, text_model, video.name, duration, visual, transcript, a.question)

    out = video.with_name(video.stem + "_summary.md")
    out.write_text(
        f"# {video.name}\n\n## Answer\n\n{answer}\n\n"
        f"## Visual notes\n\n{visual or '(none)'}\n\n"
        f"## Transcript\n\n{transcript or '(no speech)'}\n",
        encoding="utf-8")

    print("\n" + "=" * 60 + "\n" + answer + "\n" + "=" * 60)
    print(f"Saved: {out}   ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
