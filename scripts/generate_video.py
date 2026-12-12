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
from google.genai import types

matplotlib.use("Agg")

HISTORY_FILE = "history.json"
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

# Optional local background sound files in your repo (vocal/nasheed or calm ambient)
BG_SOUND_CANDIDATES = [
    "assets/islamic_bg.mp3",
    "assets/nasheed_bg.mp3",
    "assets/bg_sound.mp3",
]

SUBTITLE_STYLE = (
    "FontName=DejaVu Sans,FontSize=15,PrimaryColour=&H00FFFFFF,"
    "OutlineColour=&H00000000,BorderStyle=3,Outline=2,Alignment=2,MarginV=160"
)

NICHES = {
    "islamic_stories": {
        "voice": "en-US-ChristopherNeural",
        "is_kids": False,
        "topic_hint": "Authentic, uplifting Islamic stories, Hadith lessons, or moral stories from history (patience, sincerity, gratitude, trust in Allah, honesty)",
        "style_rule": "Hook immediately with the story. Keep narration vivid, respectful, and engaging with a clear moral takeaway at the end. No graphic violence.",
    },
    "math_animation": {
        "voice": "en-US-ChristopherNeural",
        "is_kids": False,
        "topic_hint": "Visual Math & Science Beats (key equations, curves, parabolas, waves, circles, or famous math/physics ideas)",
        "style_rule": "Fast-paced, engaging presenter tone like a visual math/science breakdown. Short punchy beats with clear formulas.",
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
    key = "islamic_stories" if slot % 2 == 0 else "math_animation"
    return key, NICHES[key]


def find_bg_sound():
    for candidate in BG_SOUND_CANDIDATES:
        if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
            return candidate
    return None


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
- "scene_prompt": short visual backdrop prompt (max 12 words)
- "beats": list of 4 to 5 objects, each with:
  - "heading": short label (max 4 words, e.g. "Parabola Shift" or "Wave Frequency")
  - "formula": short plain formula or key fact (max 28 chars, e.g. "y = a(x - h)^2 + k")
  - "shape": one of "parabola", "linear", "sine", "circle"
  - "start_val": number (e.g. 0.5)
  - "end_val": number (e.g. 3.0)
"""
    else:
        prompt = f"""
Write a 35-50 second cartoon story YouTube Short script about: {cfg["topic_hint"]}.
Style: {cfg["style_rule"]}
Do NOT repeat these titles: {used_titles[-75:]}.

Return ONLY valid JSON with keys:
- "title": compelling story title under 70 chars (include #Shorts)
- "description": two short sentences summarizing the story and moral + 3 hashtags
- "narration": spoken story (~95-130 words) with a strong opening scene, rising tension, turning point, and closing takeaway
- "scenes": list of 4 to 5 short cartoon scene descriptions (each max 14 words, no text or speech bubbles in image)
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


def build_mixed_audio(voice_mp3, total_dur, out_audio_mp3):
    bg_sound = find_bg_sound()
    if not bg_sound:
        return voice_mp3

    # Voice at 100%, gentle background sound looped at 12% volume
    subprocess.run([
        "ffmpeg", "-y",
        "-i", voice_mp3,
        "-stream_loop", "-1", "-i", bg_sound,
        "-t", f"{total_dur:.2f}",
        "-filter_complex",
        "[0:a]volume=1.0[voice];[1:a]volume=0.12,afade=t=out:st="
        f"{max(total_dur - 1.5, 0):.2f}:d=1.5[bg];[voice][bg]amix=inputs=2:duration=first:dropout_transition=2[outa]",
        "-map", "[outa]",
        "-c:a", "aac", "-b:a", "128k",
        out_audio_mp3
    ], check=True)
    return out_audio_mp3


def render_fallback_scene_card(prompt_text, scene_idx, out_path):
    palettes = [
        ("#0f2036", "#2b5876", "#fbbf24"),
        ("#1b1438", "#4a3f8a", "#38bdf8"),
        ("#102a24", "#276749", "#4ade80"),
        ("#2a190d", "#7c471b", "#f97316"),
    ]
    bg, accent, glow = palettes[scene_idx % len(palettes)]

    fig = plt.figure(figsize=(12.8, 12.8), dpi=100)
    fig.patch.set_facecolor(bg)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_axis_off()
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)

    rng = np.random.default_rng(scene_idx + 42)
    angles = np.linspace(0, 2 * np.pi, 300)
    for r in [2.5, 5.0, 7.5]:
        ax.plot(r * np.cos(angles), r * np.sin(angles), color=accent, alpha=0.4, lw=2.5)

    stars_x = rng.uniform(-9.5, 9.5, 70)
    stars_y = rng.uniform(-9.5, 9.5, 70)
    ax.scatter(stars_x, stars_y, s=rng.uniform(10, 50, 70), color=glow, alpha=0.65)

    ax.text(
        0, 1.4, f"CARTOON SCENE {scene_idx + 1}",
        color=glow, fontsize=22, fontweight="bold", ha="center", va="center"
    )
    ax.text(
        0, -1.2, prompt_text[:75],
        color="#f8fafc", fontsize=20, ha="center", va="center", wrap=True
    )

    plt.savefig(out_path, facecolor=bg)
    plt.close(fig)
    return out_path


def generate_scene_image(prompt_text, scene_idx, out_path, cartoon_style=True):
    client = genai.Client(api_key=GEMINI_API_KEY)
    style_prefix = (
        "2D cartoon animation style, warm expressive digital illustration, clean outlines, "
        "rich colors, vertical framing, no text, no captions, no watermarks: "
        if cartoon_style
        else "Cinematic vertical illustration, moody lighting, no text or watermarks: "
    )
    try:
        resp = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=f"{style_prefix}{prompt_text}",
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )
        for cand in resp.candidates or []:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", []) or []:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    with open(out_path, "wb") as f:
                        f.write(inline.data)
                    return out_path
    except Exception:
        pass

    return render_fallback_scene_card(prompt_text, scene_idx, out_path)


def render_story_pan_zoom(scenes, voice_mp3, srt_path, out_mp4):
    total_dur = max(get_duration(voice_mp3), 10.0)
    fps = 24
    num_frames = int(round(total_dur * fps))
    frames_dir = f"{out_mp4}_frames"
    os.makedirs(frames_dir, exist_ok=True)
    mixed_audio_path = f"{out_mp4}_mixed.m4a"

    scene_list = scenes if isinstance(scenes, list) and scenes else [
        "Cartoon travelers walking along a winding desert path as storm clouds gather",
        "Cartoon friends sheltering inside a cozy stone cave as rain falls outside",
        "Warm golden sunlight shining through clouds above a peaceful valley",
        "Smiling cartoon travelers walking safely into morning light",
    ]

    scene_imgs = []
    for idx, desc in enumerate(scene_list[:5]):
        img_file = f"{out_mp4}_scene_{idx}.png"
        generate_scene_image(str(desc), idx, img_file, cartoon_style=True)
        try:
            scene_imgs.append(plt.imread(img_file))
        except Exception:
            pass
        if os.path.exists(img_file):
            os.remove(img_file)

    count = max(len(scene_imgs), 1)

    try:
        for i in range(num_frames):
            t_norm = i / max(num_frames - 1, 1)
            s_idx = min(int(t_norm * count), count - 1)
            local_t = (t_norm * count) - s_idx

            fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
            fig.patch.set_facecolor("#090d16")
            ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            ax.set_axis_off()

            if scene_imgs:
                img = scene_imgs[s_idx]
                h_img, w_img = img.shape[0], img.shape[1]
                zoom = 1.08 + 0.22 * local_t
                crop_w = max(int(w_img / zoom), 10)
                crop_h = max(int(h_img / zoom), 10)
                pan_x = 0.5 + 0.18 * np.sin(np.pi * local_t) * (1 if s_idx % 2 == 0 else -1)
                pan_y = 0.5 + 0.12 * np.cos(np.pi * local_t)
                x0 = int(np.clip((w_img - crop_w) * pan_x, 0, max(w_img - crop_w, 0)))
                y0 = int(np.clip((h_img - crop_h) * pan_y, 0, max(h_img - crop_h, 0)))
                ax.imshow(img[y0:y0 + crop_h, x0:x0 + crop_w], aspect="auto")

            frame_path = os.path.join(frames_dir, f"frame_{i:04d}.png")
            plt.savefig(frame_path, facecolor=fig.get_facecolor())
            plt.close(fig)

        if not os.path.exists(srt_path) or os.path.getsize(srt_path) == 0:
            fallback_lines = build_fallback_srt_lines("", total_dur)
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(fallback_lines))

        audio_input = build_mixed_audio(voice_mp3, total_dur, mixed_audio_path)
        safe_srt = srt_path.replace("\\", "/")
        input_pattern = os.path.join(frames_dir, "frame_%04d.png").replace("\\", "/")

        subprocess.run([
            "ffmpeg", "-y",
            "-framerate", str(fps), "-i", input_pattern,
            "-i", audio_input,
            "-vf", f"subtitles={safe_srt}:force_style='{SUBTITLE_STYLE}'",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", out_mp4
        ], check=True)
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)
        if os.path.exists(mixed_audio_path):
            os.remove(mixed_audio_path)


def render_pan_zoom_diagram_short(data, bg_image_path, voice_mp3, srt_path, out_mp4):
    total_dur = max(get_duration(voice_mp3), 10.0)
    fps = 24
    num_frames = int(round(total_dur * fps))
    frames_dir = f"{out_mp4}_frames"
    os.makedirs(frames_dir, exist_ok=True)
    mixed_audio_path = f"{out_mp4}_mixed.m4a"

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
                rect = plt.Rectangle((0, 0), 1, 1, transform=ax_bg.transAxes, facecolor="#09111e", alpha=0.72)
                ax_bg.add_patch(rect)
            else:
                ax_bg.set_facecolor("#0b1320")

            fig.text(
                0.5, 0.86, f"{beat_idx + 1}/{beat_count}  •  {heading}",
                color="#ffffff", fontsize=26, fontweight="bold", ha="center", va="center"
            )
            fig.text(
                0.5, 0.80, formula,
                color="#ffd43b", fontsize=24, fontweight="bold", ha="center", va="center"
            )

            ax = fig.add_axes([0.13, 0.32, 0.74, 0.40])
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
                0.5, 0.27, f"value = {val:.2f}",
                color="#7dd3fc", fontsize=22, fontweight="bold", ha="center", va="center"
            )

            frame_path = os.path.join(frames_dir, f"frame_{i:04d}.png")
            plt.savefig(frame_path, facecolor=fig.get_facecolor())
            plt.close(fig)

        if not os.path.exists(srt_path) or os.path.getsize(srt_path) == 0:
            fallback_lines = build_fallback_srt_lines("", total_dur)
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(fallback_lines))

        audio_input = build_mixed_audio(voice_mp3, total_dur, mixed_audio_path)
        safe_srt = srt_path.replace("\\", "/")
        input_pattern = os.path.join(frames_dir, "frame_%04d.png").replace("\\", "/")

        subprocess.run([
            "ffmpeg", "-y",
            "-framerate", str(fps), "-i", input_pattern,
            "-i", audio_input,
            "-vf", f"subtitles={safe_srt}:force_style='{SUBTITLE_STYLE}'",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", out_mp4
        ], check=True)
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)
        if os.path.exists(mixed_audio_path):
            os.remove(mixed_audio_path)


def main():
    slot = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    history = load_history()
    data = build_script(slot, history)

    voice_mp3 = f"voice_{slot}.mp3"
    srt_path = f"subs_{slot}.srt"
    final_mp4 = f"short_{slot}.mp4"
    meta_path = f"meta_{slot}.json"
    bg_path = f"bg_{slot}.png"

    asyncio.run(synth_voice_and_srt(data["narration"], data["voice"], voice_mp3, srt_path))

    if data["niche"] == "math_animation":
        bg_prompt = str(data.get("scene_prompt") or "dark chalkboard geometry and mathematics grid")
        fetched_bg = generate_scene_image(bg_prompt, slot, bg_path, cartoon_style=False)
        render_pan_zoom_diagram_short(data, fetched_bg, voice_mp3, srt_path, final_mp4)
        if fetched_bg and os.path.exists(fetched_bg):
            os.remove(fetched_bg)
    else:
        render_story_pan_zoom(data.get("scenes"), voice_mp3, srt_path, final_mp4)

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
