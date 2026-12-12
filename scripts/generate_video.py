import asyncio
import json
import os
import shutil
import subprocess
import sys
import edge_tts
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from google import genai
import requests

matplotlib.use("Agg")

HISTORY_FILE = "history.json"
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
PIXABAY_API_KEY = os.environ["PIXABAY_API_KEY"]

NICHES = {
    "mystery_space": {
        "voice": "en-US-ChristopherNeural",
        "is_kids": False,
        "topic_hint": "Dark History, Unsolved Mysteries, or Space Scale",
        "style_rule": "Punchy hook in the first sentence. No intro filler. Keep it non-graphic.",
        "fallback_queries": ["space stars", "foggy forest", "ancient ruins"],
    },
    "math_animation": {
        "voice": "en-US-ChristopherNeural",
        "is_kids": False,
        "topic_hint": "Visual Math & Science Beats (key equations, curves, parabolas, waves, circles, or famous math/physics ideas)",
        "style_rule": "Fast-paced, engaging presenter tone like a visual math/science breakdown. Short punchy beats with clear formulas.",
        "fallback_queries": ["mathematics chalkboard", "science laboratory", "galaxy nebula"],
    },
}


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-250:], f, indent=2)


def get_niche_for_slot(slot):
    key = "mystery_space" if slot % 2 == 0 else "math_animation"
    return key, NICHES[key]


def build_script(slot, used_titles):
    niche_key, cfg = get_niche_for_slot(slot)
    client = genai.Client(api_key=GEMINI_API_KEY)

    if niche_key == "math_animation":
        prompt = f"""
Create a 30-42 second visual math/science YouTube Short script about: {cfg["topic_hint"]}.
Style: {cfg["style_rule"]}
Do NOT repeat these titles: {used_titles[-75:]}.

Return ONLY valid JSON with keys:
- "title": catchy Short title under 70 chars (include #Shorts)
- "description": two short sentences + 3 hashtags
- "narration": spoken text (~80-110 words, broken into 4-5 clear beats)
- "queries": list of 3 short 1-2 word image/video search keywords
- "beats": list of 4 to 5 objects, each with:
  - "heading": short label (max 4 words, e.g. "Parabola Shift" or "Wave Frequency")
  - "formula": short plain formula or key fact (max 28 chars, e.g. "y = a(x - h)^2 + k")
  - "shape": one of "parabola", "linear", "sine", "circle"
  - "start_val": number (e.g. 0.5)
  - "end_val": number (e.g. 3.0)
"""
    else:
        prompt = f"""
Write a 25-35 second YouTube Short script about: {cfg["topic_hint"]}.
Style: {cfg["style_rule"]}
Do NOT repeat these titles: {used_titles[-75:]}.

Return ONLY valid JSON with keys:
- "title": catchy Short title under 70 chars (include #Shorts)
- "description": two short sentences + 3 hashtags
- "narration": spoken text (~65-85 words, clear sentences)
- "queries": list of 3 short 1-2 word video search keywords
"""

    res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    data = json.loads(res.text)
    data["niche"] = niche_key
    data["voice"] = cfg["voice"]
    data["is_kids"] = False
    if not isinstance(data.get("queries"), list) or len(data["queries"]) < 3:
        data["queries"] = cfg["fallback_queries"]
    return data


def fmt_srt_time(seconds):
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def get_duration(media_path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", media_path
    ]).decode().strip()
    return float(out)


def build_fallback_srt_lines(text, total_dur):
    words = text.split()
    if not words:
        return [f"1\n{fmt_srt_time(0)} --> {fmt_srt_time(max(total_dur, 5.0))}\n \n"]

    chunks = [" ".join(words[i:i + 3]) for i in range(0, len(words), 3)]
    step = max(total_dur, 1.0) / len(chunks)
    lines = []
    for idx, phrase in enumerate(chunks, start=1):
        t_start_sec = (idx - 1) * step
        t_end_sec = max(idx * step, t_start_sec + 0.4)
        lines.append(f"{idx}\n{fmt_srt_time(t_start_sec)} --> {fmt_srt_time(t_end_sec)}\n{phrase}\n")
    return lines


async def synth_voice_and_srt(text, voice, out_mp3, out_srt):
    communicate = edge_tts.Communicate(text, voice=voice)
    word_events = []
    with open(out_mp3, "wb") as audio_f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 10_000_000
                end = start + (chunk["duration"] / 10_000_000)
                word_events.append((chunk["text"], start, end))

    srt_lines = []
    idx = 1
    for i in range(0, len(word_events), 3):
        group = word_events[i:i + 3]
        if not group:
            continue
        t_start = group[0][1]
        t_end = max(group[-1][2], t_start + 0.35)
        phrase = " ".join(w[0] for w in group).strip()
        if phrase:
            srt_lines.append(f"{idx}\n{fmt_srt_time(t_start)} --> {fmt_srt_time(t_end)}\n{phrase}\n")
            idx += 1

    if not srt_lines:
        audio_dur = get_duration(out_mp3) if os.path.exists(out_mp3) else 25.0
        srt_lines = build_fallback_srt_lines(text, audio_dur)

    with open(out_srt, "w", encoding="utf-8") as srt_f:
        srt_f.write("\n".join(srt_lines))


def fetch_backdrop_image(queries, fallback_queries, out_path):
    search_list = list(queries) + [q for q in fallback_queries if q not in queries]
    for q in search_list:
        try:
            resp = requests.get(
                "https://pixabay.com/api/",
                params={"key": PIXABAY_API_KEY, "q": q, "image_type": "photo", "per_page": 5},
                timeout=30,
            )
            resp.raise_for_status()
            for hit in resp.json().get("hits", []):
                url = hit.get("largeImageURL") or hit.get("webformatURL")
                if url:
                    img_data = requests.get(url, timeout=60).content
                    with open(out_path, "wb") as f:
                        f.write(img_data)
                    return out_path
        except Exception:
            continue
    return None


def fetch_clips(queries, fallback_queries, prefix):
    clips = []
    search_list = list(queries) + [q for q in fallback_queries if q not in queries]

    for q in search_list:
        if len(clips) >= 3:
            break
        resp = requests.get(
            "https://pixabay.com/api/videos/",
            params={"key": PIXABAY_API_KEY, "q": q, "per_page": 5},
            timeout=30,
        )
        resp.raise_for_status()
        for hit in resp.json().get("hits", []):
            videos = hit.get("videos", {})
            for variant in ("medium", "large", "small"):
                info = videos.get(variant, {})
                url = info.get("url")
                if url and info.get("height", 0) >= 480:
                    idx = len(clips)
                    path = f"{prefix}_clip_{idx}.mp4"
                    with open(path, "wb") as f:
                        f.write(requests.get(url, timeout=60).content)
                    clips.append(path)
                    break
            if len(clips) >= 3:
                break

    if not clips:
        raise RuntimeError("No Pixabay video clips found.")
    return clips


def render_pan_zoom_diagram_short(data, bg_image_path, voice_mp3, srt_path, out_mp4):
    total_dur = max(get_duration(voice_mp3), 10.0)
    fps = 24
    num_frames = int(round(total_dur * fps))
    frames_dir = f"{out_mp4}_frames"
    os.makedirs(frames_dir, exist_ok=True)

    beats = data.get("beats") if isinstance(data.get("beats"), list) and data.get("beats") else [
        {"heading": "Quadratic Curve", "formula": "y = a(x - h)^2 + k", "shape": "parabola", "start_val": 0.5, "end_val": 2.6},
        {"heading": "Linear Slope", "formula": "y = mx + b", "shape": "linear", "start_val": -2.0, "end_val": 2.5},
        {"heading": "Sine Wave", "formula": "y = A sin(kx)", "shape": "sine", "start_val": 0.8, "end_val": 3.5},
        {"heading": "Unit Circle", "formula": "x^2 + y^2 = r^2", "shape": "circle", "start_val": 1.0, "end_val": 4.2},
    ]

    bg_img = None
    if bg_image_path and os.path.exists(bg_image_path):
        try:
            bg_img = plt.imread(bg_image_path)
        except Exception:
            bg_img = None

    x = np.linspace(-6, 6, 350)
    beat_count = len(beats)

    try:
        for i in range(num_frames):
            t_norm = i / max(num_frames - 1, 1)
            beat_idx = min(int(t_norm * beat_count), beat_count - 1)
            beat_local_t = (t_norm * beat_count) - beat_idx
            osc = 0.5 - 0.5 * np.cos(2 * np.pi * beat_local_t)

            beat = beats[beat_idx] if isinstance(beats[beat_idx], dict) else {}
            heading = str(beat.get("heading", "Math Concept"))[:28]
            formula = str(beat.get("formula", "f(x)"))[:32]
            shape = str(beat.get("shape", "parabola")).lower()
            try:
                v0 = float(beat.get("start_val", 0.5))
            except (TypeError, ValueError):
                v0 = 0.5
            try:
                v1 = float(beat.get("end_val", 2.5))
            except (TypeError, ValueError):
                v1 = 2.5
            val = v0 + (v1 - v0) * osc

            fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
            fig.patch.set_facecolor("#0b1320")

            # Pan & zoom background layer (similar to slow camera push/pan over a wide image)
            ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            ax_bg.set_axis_off()
            if bg_img is not None:
                h_img, w_img = bg_img.shape[0], bg_img.shape[1]
                zoom = 1.15 + 0.25 * np.sin(2 * np.pi * t_norm)
                crop_w = max(int(w_img / zoom), 10)
                crop_h = max(int(h_img / zoom), 10)
                pan_x = 0.5 + 0.25 * np.cos(2 * np.pi * t_norm + beat_idx)
                pan_y = 0.5 + 0.20 * np.sin(2 * np.pi * t_norm + beat_idx)
                x0 = int(np.clip((w_img - crop_w) * pan_x, 0, max(w_img - crop_w, 0)))
                y0 = int(np.clip((h_img - crop_h) * pan_y, 0, max(h_img - crop_h, 0)))
                ax_bg.imshow(bg_img[y0:y0 + crop_h, x0:x0 + crop_w], aspect="auto")
                # Dark scrim so text and diagram pop clearly
                rect = plt.Rectangle((0, 0), 1, 1, transform=ax_bg.transAxes, facecolor="#09111e", alpha=0.72)
                ax_bg.add_patch(rect)
            else:
                ax_bg.set_facecolor("#0b1320")

            # Header card
            fig.text(
                0.5, 0.86, f"{beat_idx + 1}/{beat_count}  •  {heading}",
                color="#ffffff", fontsize=26, fontweight="bold", ha="center", va="center"
            )
            fig.text(
                0.5, 0.80, formula,
                color="#ffd43b", fontsize=24, fontweight="bold", ha="center", va="center"
            )

            # Central animated math/science plot
            ax = fig.add_axes([0.13, 0.30, 0.74, 0.42])
            ax.set_facecolor("#101d30")
            ax.set_xlim(-6, 6)
            ax.set_ylim(-6, 6)
            ax.axhline(0, color="#64748b", linewidth=1.2, alpha=0.8)
            ax.axvline(0, color="#64748b", linewidth=1.2, alpha=0.8)
            ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.9, alpha=0.85)
            ax.tick_params(colors="#cbd5e1", labelsize=12)

            if shape == "linear":
                y = np.clip(val * x + 0.5 * np.sin(beat_local_t * np.pi), -6, 6)
                ax.plot(x, y, color="#38bdf8", linewidth=5)
            elif shape == "sine":
                amp = np.clip(abs(val), 0.6, 4.5)
                y = amp * np.sin(1.4 * x + beat_local_t * 4.0)
                ax.plot(x, y, color="#a78bfa", linewidth=5)
            elif shape == "circle":
                r = np.clip(abs(val), 0.8, 5.0)
                theta = np.linspace(0, 2 * np.pi * (0.25 + 0.75 * beat_local_t), 350)
                ax.plot(r * np.cos(theta), r * np.sin(theta), color="#4ade80", linewidth=5)
            else:
                a = val if abs(val) >= 0.25 else 0.6
                h = 1.2 * np.sin(beat_local_t * np.pi)
                y = np.clip(a * ((x - h) ** 2) - 2.0, -6, 6)
                ax.plot(x, y, color="#fbbf24", linewidth=5)
                ax.scatter([np.clip(h, -5.5, 5.5)], [-2.0], color="#f87171", s=130, zorder=5)

            fig.text(
                0.5, 0.25, f"value = {val:.2f}",
                color="#7dd3fc", fontsize=22, fontweight="bold", ha="center", va="center"
            )

            frame_path = os.path.join(frames_dir, f"frame_{i:04d}.png")
            plt.savefig(frame_path, facecolor=fig.get_facecolor())
            plt.close(fig)

        if not os.path.exists(srt_path) or os.path.getsize(srt_path) == 0:
            fallback_lines = build_fallback_srt_lines("", total_dur)
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(fallback_lines))

        safe_srt = srt_path.replace("\\", "/")
        style = "FontName=DejaVu Sans,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=3,Outline=2,Alignment=10,MarginV=110"
        input_pattern = os.path.join(frames_dir, "frame_%04d.png").replace("\\", "/")

        subprocess.run([
            "ffmpeg", "-y",
            "-framerate", str(fps), "-i", input_pattern,
            "-i", voice_mp3,
            "-vf", f"subtitles={safe_srt}:force_style='{style}'",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", out_mp4
        ], check=True)
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)


def render_final(clips, voice_mp3, srt_path, out_mp4):
    total_dur = get_duration(voice_mp3)
    seg_dur = total_dur / len(clips)
    norm_paths = []

    for idx, clip in enumerate(clips):
        norm = f"{out_mp4}_seg_{idx}.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", clip,
            "-t", f"{seg_dur:.2f}",
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            norm
        ], check=True)
        norm_paths.append(norm)

    concat_list = f"{out_mp4}_concat.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for p in norm_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")

    merged_video = f"{out_mp4}_merged.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list,
        "-c", "copy", merged_video
    ], check=True)

    if not os.path.exists(srt_path) or os.path.getsize(srt_path) == 0:
        fallback_lines = build_fallback_srt_lines("", total_dur)
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(fallback_lines))

    safe_srt = srt_path.replace("\\", "/")
    style = "FontName=DejaVu Sans,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=3,Outline=2,Alignment=10,MarginV=120"
    subprocess.run([
        "ffmpeg", "-y", "-i", merged_video, "-i", voice_mp3,
        "-vf", f"subtitles={safe_srt}:force_style='{style}'",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", out_mp4
    ], check=True)


def main():
    slot = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    history = load_history()
    data = build_script(slot, history)
    _, cfg = get_niche_for_slot(slot)

    voice_mp3 = f"voice_{slot}.mp3"
    srt_path = f"subs_{slot}.srt"
    final_mp4 = f"short_{slot}.mp4"
    meta_path = f"meta_{slot}.json"
    bg_path = f"bg_{slot}.jpg"

    asyncio.run(synth_voice_and_srt(data["narration"], data["voice"], voice_mp3, srt_path))

    if data["niche"] == "math_animation":
        fetched_bg = fetch_backdrop_image(data["queries"], cfg["fallback_queries"], bg_path)
        render_pan_zoom_diagram_short(data, fetched_bg, voice_mp3, srt_path, final_mp4)
        if fetched_bg and os.path.exists(fetched_bg):
            os.remove(fetched_bg)
    else:
        clips = fetch_clips(data["queries"], cfg["fallback_queries"], f"s{slot}")
        render_final(clips, voice_mp3, srt_path, final_mp4)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "title": data["title"],
            "description": data["description"],
            "video_path": final_mp4,
            "niche": data["niche"],
            "is_kids": False,
        }, f)

    history.append(data["title"])
    save_history(history)
    print(f"Created {final_mp4} ({data['niche']}): {data['title']}")


if __name__ == "__main__":
    main()
