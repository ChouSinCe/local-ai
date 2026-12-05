# Local AI

A Claude-style chat app for your own LM Studio models, running entirely on your PC.

- Chat with local models (Qwen3, gpt-oss, Qwen2.5-VL...)
- Paste screenshots, attach images, videos, audio, PDF, Word and text files
- Video understanding: frames + speech transcript, screenshots shown inside answers
- Trip video: pick a trip folder (or upload from the phone); the AI picks the best photos and video moments and makes one highlight video, with title card, subtitles, music that ducks under speech, noise reduction and auto colour
  - Phone uploads are saved in `D:\Trips from phone\<trip name>` (or `trips\` next to the app if there is no D: drive; set `LOCALAI_TRIP_DIR` to change)
- Export answers to Word; PowerPoint via the `make_presentation` MCP tool
- Answers keep generating on the PC even if your phone locks
- Self-updating from this repository (Settings → Check for updates)

## Files
| File | Purpose |
| --- | --- |
| `local_ai_chat.py` | The server (engine) – serves the page, talks to LM Studio, handles uploads and updates |
| `chat_ui.html` | The chat page |
| `trip_video.py` | Trip highlight video (sidebar → 🎬 Trip video); also runs alone: `python trip_video.py "D:\\Photos\\Trip"` |
| `read_video.py` | Video/audio processing (ffmpeg + Whisper + vision model) |
| `python_runner_mcp.py`, `slide_designer.py` | MCP tools for LM Studio: run Python, make designed PowerPoints |
| `setup_local_ai.bat` | One-time: install packages, run in background, start with Windows |
| `start_local_ai.bat` | Run with a visible window instead |
| `remove_autostart.bat` | Stop starting with Windows |
| `files.json`, `VERSION` | Update manifest and installed version |

## Requirements
Windows, Python 3.12+, ffmpeg on PATH, LM Studio with its server on port 1234.

## Remote access
Use Tailscale: `tailscale serve --bg --https=8443 http://127.0.0.1:8765`, then open
`https://<pc>.<tailnet>.ts.net:8443` from your phone. Do not expose it to the internet.

## Releasing an update
1. Change the files.
2. Bump `version` in `files.json` (and `VERSION`), add a short `notes` line.
3. Commit and push. The PC installs it at its next start, or via Settings → Check for updates.
