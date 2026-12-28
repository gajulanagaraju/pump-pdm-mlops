"""Deterministic 1080p Narrated Explainer Video Renderer (Playwright + FFmpeg).

Reads exact WAV narration durations from `video/audio/durations.json`,
builds one master 44.1kHz stereo audio track with 0.6s pauses, captures crisp
1920x1080 frames from `video/explainer.html` via headless Chromium (with smart
static-frame caching so transitions render at silky 15fps while holds take <1ms),
and pipes directly to FFmpeg H.264 (yuv420p) -> `video/Pump_PdM_MLOps_Explainer.mp4`.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

VIDEO_DIR = Path(r"R:\vashista\pump-pdm-mlops\video")
AUDIO_DIR = VIDEO_DIR / "audio"
HTML_PATH = VIDEO_DIR / "explainer.html"
OUT_MP4 = VIDEO_DIR / "Pump_PdM_MLOps_Explainer.mp4"
MASTER_WAV = AUDIO_DIR / "master_narration.wav"
FFMPEG_LOG = VIDEO_DIR / "ffmpeg_render.log"

FPS = 15
PAUSE_SEC = 0.6


def build_master_audio(scenes: list[dict]) -> list[tuple[int, float]]:
    """Concatenate per-scene WAVs with 0.6s silent pauses using FFmpeg filter_complex."""
    inputs: list[str] = []
    filter_parts: list[str] = []
    concat_labels: list[str] = []
    scene_timings: list[tuple[int, float]] = []

    for idx, s in enumerate(scenes):
        inputs += ["-i", s["wav"]]
        dur = float(s["duration"]) + PAUSE_SEC
        scene_timings.append((idx, dur))
        filter_parts.append(
            f"[{idx}:a]aresample=44100,aformat=channel_layouts=stereo,apad=pad_dur={PAUSE_SEC}[a{idx}]"
        )
        concat_labels.append(f"[a{idx}]")

    filter_str = ";".join(filter_parts) + f";{''.join(concat_labels)}concat=n={len(scenes)}:v=0:a=1[outa]"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", filter_str, "-map", "[outa]", str(MASTER_WAV)]
    subprocess.run(cmd, check=True)
    return scene_timings


def render_video():
    t0 = time.time()
    scenes = json.loads((AUDIO_DIR / "durations.json").read_text(encoding="utf-8-sig"))
    scene_timings = build_master_audio(scenes)
    total_sec = sum(d for _, d in scene_timings)
    total_frames = sum(max(1, int(round(d * FPS))) for _, d in scene_timings)
    print(
        f"[render] Runtime: {total_sec:.1f}s | {len(scenes)} scenes | {total_frames} frames @ {FPS}fps -> 30fps H.264",
        flush=True,
    )

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-framerate", str(FPS),
        "-i", "-",
        "-i", str(MASTER_WAV),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-r", "30",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        str(OUT_MP4),
    ]

    log_fp = open(FFMPEG_LOG, "wb")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_fp)
    assert proc.stdin is not None

    rendered = 0
    captured = 0
    preview_dir = VIDEO_DIR / "previews"
    preview_dir.mkdir(exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.goto(HTML_PATH.resolve().as_uri(), wait_until="networkidle")

        for scene_idx, dur in scene_timings:
            n_frames = max(1, int(round(dur * FPS)))
            last_state_key = None
            cached_jpg: bytes | None = None
            mid_frame = int(n_frames * 0.72)

            for f in range(n_frames):
                local_p = f / max(n_frames - 1, 1)
                global_p = rendered / max(total_frames - 1, 1)
                # Update DOM and return compact visual state signature (rounded progress bar to 0.5%)
                state_key = page.evaluate(
                    """([s, lp, gp]) => {
                        window.seekScene(s, lp, gp);
                        const sc = document.querySelector('.scene.active');
                        const ops = Array.from(sc.querySelectorAll('.anim')).map(e => e.style.opacity).join(',');
                        const lits = Array.from(sc.querySelectorAll('[data-lit]')).map(e => e.classList.contains('lit') ? '1' : '0').join('');
                        return s + '|' + Math.round(gp * 200) + '|' + ops + '|' + lits;
                    }""",
                    [scene_idx, local_p, global_p],
                )
                if state_key != last_state_key or cached_jpg is None:
                    cached_jpg = page.screenshot(type="jpeg", quality=92)
                    last_state_key = state_key
                    captured += 1
                    if f == mid_frame or (f > mid_frame and not (preview_dir / f"scene{scene_idx + 1}.jpg").exists()):
                        (preview_dir / f"scene{scene_idx + 1}.jpg").write_bytes(cached_jpg)

                proc.stdin.write(cached_jpg)
                rendered += 1

            print(
                f"  scene {scene_idx + 1}/{len(scene_timings)} done ({n_frames} frames, {captured} unique captures so far)",
                flush=True,
            )

        browser.close()

    proc.stdin.close()
    rc = proc.wait()
    log_fp.close()
    if rc != 0:
        err_txt = FFMPEG_LOG.read_text(encoding="utf-8", errors="ignore")
        raise RuntimeError(f"FFmpeg failed (rc={rc}): {err_txt}")

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"[render] SUCCESS in {time.time() - t0:.1f}s -> {OUT_MP4} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    render_video()
