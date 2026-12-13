import asyncio
import json
import os
import shutil
import subprocess
import sys
import edge_tts
import matplotlib
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Wedge
import matplotlib.pyplot as plt
import numpy as np
from google import genai

matplotlib.use("Agg")

HISTORY_FILE = "history.json"
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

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
        "style_rule": "Hook immediately with a lively, engaging cartoon-storyteller voice. Clear story beats, funny/expressive moments, and a meaningful moral at the end. No graphic content.",
    },
    "math_animation": {
        "voice": "en-US-ChristopherNeural",
        "is_kids": False,
        "topic_hint": "Visual Math & Science Beats (parabolas, slopes, sine waves, circles, exponents, or famous math concepts)",
        "style_rule": "Energetic, funny math host tone. Make formulas feel playful and visual with punchy beats.",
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


def ease_out_back(t):
    t = float(np.clip(t, 0.0, 1.0))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def ease_in_out_cubic(t):
    t = float(np.clip(t, 0.0, 1.0))
    if t < 0.5:
        return 4.0 * (t ** 3)
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def build_script(slot, used_titles):
    niche_key, cfg = get_niche_for_slot(slot)
    client = genai.Client(api_key=GEMINI_API_KEY)

    if niche_key == "math_animation":
        prompt = f"""
Create a 30-42 second funny visual math cartoon Short script about: {cfg["topic_hint"]}.
Style: {cfg["style_rule"]}
Do NOT repeat these titles: {used_titles[-75:]}.

Return ONLY valid JSON with keys:
- "title": catchy Short title under 70 chars (include #Shorts)
- "description": two short sentences + 3 hashtags
- "narration": spoken text (~80-110 words, broken into 4-5 lively beats)
- "beats": list of 4 to 5 objects, each with:
  - "heading": short punchy label (max 4 words)
  - "formula": short plain formula (max 26 chars, e.g. "y = a(x - h)^2 + k")
  - "shape": one of "parabola", "linear", "sine", "circle"
  - "mood": one of "excited", "shocked", "thinking", "cheering"
  - "start_val": number (e.g. 0.5)
  - "end_val": number (e.g. 3.0)
"""
    else:
        prompt = f"""
Write a 35-50 second animated cartoon story YouTube Short script about: {cfg["topic_hint"]}.
Style: {cfg["style_rule"]}
Do NOT repeat these titles: {used_titles[-75:]}.

Return ONLY valid JSON with keys:
- "title": compelling story title under 70 chars (include #Shorts)
- "description": two short sentences summarizing the story and moral + 3 hashtags
- "narration": spoken story (~95-130 words) with an immediate hook, rising tension, turning point, and clear moral lesson
- "beats": list of 4 to 5 objects, each with:
  - "tag": short beat badge (max 3 words, e.g. "THE STORM", "STUCK!", "DUA TIME", "MIRACLE")
  - "caption": short on-screen punchline/note (max 6 words)
  - "mood": one of "excited", "shocked", "thinking", "cheering"
  - "vfx": one of "sparks", "shockwave", "rays", "confetti"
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


def draw_motion_bg(ax, t_global, beat_idx, accent_hex):
    ax.set_xlim(-10, 10)
    ax.set_ylim(-18, 18)

    # Dynamic sweeping background bands & radial speed rays
    for k in range(-4, 5):
        shift = 2.2 * np.sin(t_global * 2.2 + k * 0.8 + beat_idx)
        band = Polygon(
            [(-11, k * 4.5 + shift), (11, k * 4.5 + 1.8 + shift), (11, k * 4.5 + 3.2 + shift), (-11, k * 4.5 + 1.4 + shift)],
            closed=True,
            facecolor="#132238" if (k + beat_idx) % 2 == 0 else "#0f1b2d",
            edgecolor="none",
            alpha=0.65,
        )
        ax.add_patch(band)

    # Subtle rotating rays around center
    n_rays = 16
    rot = t_global * 0.45 + beat_idx * 0.5
    for r_i in range(n_rays):
        ang = rot + (2 * np.pi * r_i / n_rays)
        x_end = 18.0 * np.cos(ang)
        y_end = 24.0 * np.sin(ang)
        ax.plot([0, x_end], [0, y_end], color=accent_hex, alpha=0.07, lw=2.2)


def draw_vfx_layer(ax, local_t, beat_idx, vfx_type, color_main="#fbbf24", color_alt="#38bdf8"):
    rng = np.random.default_rng(beat_idx * 97 + 13)
    burst_t = min(local_t * 2.4, 1.0)

    if vfx_type == "shockwave":
        for ring_i in range(3):
            p = float(np.clip((local_t * 1.6 - ring_i * 0.22) % 1.0, 0.0, 1.0))
            rad = 0.8 + p * 7.5
            alpha = (1.0 - p) * 0.75
            ring = Circle((0, 1.5), radius=rad, fill=False, edgecolor=color_alt if ring_i % 2 else color_main, lw=4.0 * (1.0 - p) + 1.0, alpha=alpha)
            ax.add_patch(ring)

    elif vfx_type == "rays":
        for i in range(12):
            ang = -np.pi * 0.85 + (np.pi * 0.7 * i / 11.0) + 0.08 * np.sin(local_t * 6.0 + i)
            length = 7.0 + 3.5 * np.sin(local_t * 8.0 + i * 1.7)
            x2 = np.cos(ang) * length
            y2 = 4.0 + np.sin(ang) * length
            ax.plot([0, x2], [4.0, y2], color="#fde047", alpha=0.22, lw=3.0)

    elif vfx_type == "confetti":
        count = 28
        for idx in range(count):
            px = float(rng.uniform(-8.5, 8.5)) + 0.9 * np.sin(local_t * 7.0 + idx)
            py = 16.0 - ((local_t * 22.0 + float(rng.uniform(0, 14))) % 32.0)
            sz = float(rng.uniform(0.25, 0.55))
            col = [color_main, color_alt, "#4ade80", "#f472b6"][idx % 4]
            patch = FancyBboxPatch((px - sz / 2, py - sz / 2), sz, sz * 0.65, boxstyle="round,pad=0.05", facecolor=col, edgecolor="none", alpha=0.9)
            ax.add_patch(patch)

    else:
        # Sparks / impact stars bursting outward
        count = 22
        for idx in range(count):
            ang = (2 * np.pi * idx / count) + 0.25 * beat_idx
            dist = 0.7 + burst_t * (3.5 + 2.5 * float(rng.uniform(0.3, 1.0)))
            sx = np.cos(ang) * dist
            sy = 2.0 + np.sin(ang) * dist
            fade = max(0.0, 1.0 - local_t * 1.15)
            ax.scatter([sx], [sy], s=90 * fade + 15, color=color_main if idx % 2 == 0 else color_alt, alpha=fade, zorder=8)


def draw_funny_cartoon(ax, cx, cy, scale, t_anim, mood="excited", shirt_color="#ef4444"):
    mood = str(mood).lower()
    bounce = abs(np.sin(t_anim * 7.0)) * 0.45 * scale
    wobble = 0.08 * np.sin(t_anim * 11.0)
    if mood == "shocked":
        bounce = abs(np.sin(t_anim * 18.0)) * 0.35 * scale
        wobble = 0.14 * np.sin(t_anim * 22.0)

    foot_y = cy - 2.6 * scale + bounce
    # Animated legs
    leg_swing = 0.55 * np.sin(t_anim * 8.0) * scale
    ax.plot([cx - 0.55 * scale, cx - 0.65 * scale + leg_swing], [cy - 1.1 * scale + bounce, foot_y], color="#1e293b", lw=6 * scale, solid_capstyle="round", zorder=5)
    ax.plot([cx + 0.55 * scale, cx + 0.65 * scale - leg_swing], [cy - 1.1 * scale + bounce, foot_y], color="#1e293b", lw=6 * scale, solid_capstyle="round", zorder=5)

    # Shoes
    for lx, swing in [(cx - 0.65 * scale + leg_swing, 1), (cx + 0.65 * scale - leg_swing, -1)]:
        shoe = Ellipse((lx + 0.25 * scale * swing, foot_y - 0.12 * scale), 0.9 * scale, 0.45 * scale, facecolor="#0f172a", edgecolor="#f8fafc", lw=1.5, zorder=6)
        ax.add_patch(shoe)

    # Torso / hoodie
    body = FancyBboxPatch(
        (cx - 1.1 * scale, cy - 1.3 * scale + bounce),
        2.2 * scale,
        1.7 * scale,
        boxstyle=f"round,pad={0.18 * scale}",
        facecolor=shirt_color,
        edgecolor="#0f172a",
        lw=2.5,
        zorder=5,
    )
    ax.add_patch(body)

    # Expressive arms
    arm_wave = np.sin(t_anim * 9.0) * 0.7 * scale
    if mood == "cheering":
        ax.plot([cx - 1.1 * scale, cx - 1.9 * scale], [cy - 0.1 * scale + bounce, cy + 1.1 * scale + bounce + arm_wave * 0.4], color="#fde68a", lw=5.5 * scale, solid_capstyle="round", zorder=5)
        ax.plot([cx + 1.1 * scale, cx + 1.9 * scale], [cy - 0.1 * scale + bounce, cy + 1.1 * scale + bounce - arm_wave * 0.4], color="#fde68a", lw=5.5 * scale, solid_capstyle="round", zorder=5)
    elif mood == "shocked":
        ax.plot([cx - 1.1 * scale, cx - 1.85 * scale], [cy - 0.2 * scale + bounce, cy + 0.9 * scale + bounce], color="#fde68a", lw=5.5 * scale, solid_capstyle="round", zorder=5)
        ax.plot([cx + 1.1 * scale, cx + 1.85 * scale], [cy - 0.2 * scale + bounce, cy + 0.9 * scale + bounce], color="#fde68a", lw=5.5 * scale, solid_capstyle="round", zorder=5)
    else:
        ax.plot([cx - 1.1 * scale, cx - 1.65 * scale], [cy - 0.3 * scale + bounce, cy - 0.8 * scale + bounce + arm_wave * 0.35], color="#fde68a", lw=5.5 * scale, solid_capstyle="round", zorder=5)
        ax.plot([cx + 1.1 * scale, cx + 1.65 * scale], [cy - 0.3 * scale + bounce, cy - 0.8 * scale + bounce - arm_wave * 0.35], color="#fde68a", lw=5.5 * scale, solid_capstyle="round", zorder=5)

    # Head with squash & stretch
    squash = 1.0 + 0.08 * np.sin(t_anim * 10.0)
    head_y = cy + 1.35 * scale + bounce
    head = Ellipse(
        (cx, head_y),
        2.15 * scale * squash,
        2.05 * scale / squash,
        facecolor="#fde68a",
        edgecolor="#0f172a",
        lw=2.8,
        zorder=6,
    )
    ax.add_patch(head)

    # Funny hair tuft / cap
    tuft = Polygon(
        [(cx - 0.55 * scale, head_y + 0.85 * scale), (cx, head_y + 1.55 * scale + wobble * 4), (cx + 0.55 * scale, head_y + 0.85 * scale)],
        closed=True,
        facecolor="#0f172a",
        edgecolor="#0f172a",
        zorder=7,
    )
    ax.add_patch(tuft)

    # Eyes (blink occasionally)
    blink = (int(t_anim * 3.0) % 9 == 0) and (mood != "shocked")
    eye_r = 0.34 * scale if mood == "shocked" else 0.24 * scale
    for side in (-1, 1):
        ex = cx + side * 0.45 * scale
        ey = head_y + 0.12 * scale
        if blink:
            ax.plot([ex - 0.22 * scale, ex + 0.22 * scale], [ey, ey], color="#0f172a", lw=2.5, zorder=8)
        else:
            white = Circle((ex, ey), radius=eye_r, facecolor="#ffffff", edgecolor="#0f172a", lw=2.0, zorder=7)
            pupil = Circle((ex + 0.06 * scale * np.sin(t_anim * 5.0), ey), radius=eye_r * 0.5, facecolor="#0f172a", zorder=8)
            ax.add_patch(white)
            ax.add_patch(pupil)

        # Expressive eyebrows
        brow_lift = 0.42 * scale if mood in ("shocked", "excited") else 0.28 * scale
        brow_tilt = side * (-0.12 if mood == "thinking" else 0.14) * scale
        ax.plot(
            [ex - 0.25 * scale, ex + 0.25 * scale],
            [ey + brow_lift - brow_tilt, ey + brow_lift + brow_tilt],
            color="#0f172a",
            lw=3.0,
            solid_capstyle="round",
            zorder=8,
        )

    # Mouth expression
    mx = cx
    my = head_y - 0.42 * scale
    if mood == "shocked":
        mouth = Ellipse((mx, my), 0.42 * scale, 0.58 * scale, facecolor="#7f1d1d", edgecolor="#0f172a", lw=2.2, zorder=8)
        ax.add_patch(mouth)
    elif mood == "thinking":
        ax.plot([mx - 0.25 * scale, mx + 0.25 * scale], [my, my + 0.08 * scale], color="#0f172a", lw=2.8, solid_capstyle="round", zorder=8)
    else:
        smile = Wedge((mx, my + 0.1 * scale), 0.45 * scale, 195, 345, facecolor="#ef4444", edgecolor="#0f172a", lw=2.2, zorder=8)
        ax.add_patch(smile)


def draw_motion_card(fig, title_text, subtitle_text, pop_t, badge_color="#fbbf24"):
    scale_anim = ease_out_back(min(pop_t * 2.2, 1.0))
    y_offset = (1.0 - min(pop_t * 2.5, 1.0)) * 0.04

    ax_card = fig.add_axes([0.08, 0.77 - y_offset, 0.84, 0.13])
    ax_card.set_axis_off()
    ax_card.set_xlim(0, 10)
    ax_card.set_ylim(0, 3)

    card = FancyBboxPatch(
        (0.2, 0.25),
        9.6,
        2.5,
        boxstyle="round,pad=0.18",
        facecolor="#111c2e",
        edgecolor=badge_color,
        lw=3.0 * max(scale_anim, 0.4),
    )
    ax_card.add_patch(card)

    ax_card.text(
        5.0, 1.95, title_text[:36],
        color="#ffffff", fontsize=23 * max(scale_anim, 0.6),
        fontweight="bold", ha="center", va="center"
    )
    ax_card.text(
        5.0, 0.95, subtitle_text[:44],
        color=badge_color, fontsize=18 * max(scale_anim, 0.6),
        fontweight="bold", ha="center", va="center"
    )


def render_cartoon_story_short(data, voice_mp3, srt_path, out_mp4):
    total_dur = max(get_duration(voice_mp3), 10.0)
    fps = 24
    num_frames = int(round(total_dur * fps))
    frames_dir = f"{out_mp4}_frames"
    os.makedirs(frames_dir, exist_ok=True)
    mixed_audio_path = f"{out_mp4}_mixed.m4a"

    beats = data.get("beats") if isinstance(data.get("beats"), list) and data.get("beats") else [
        {"tag": "HOOK", "caption": "A storm changed everything", "mood": "shocked", "vfx": "shockwave"},
        {"tag": "THE TEST", "caption": "No way out in sight", "mood": "thinking", "vfx": "sparks"},
        {"tag": "SINCERITY", "caption": "Calling on Allah alone", "mood": "excited", "vfx": "rays"},
        {"tag": "LESSON", "caption": "Good deeds open closed doors", "mood": "cheering", "vfx": "confetti"},
    ]

    beat_count = len(beats)
    shirt_colors = ["#ef4444", "#3b82f6", "#10b981", "#f59e0b"]

    try:
        for i in range(num_frames):
            t_global = i / fps
            t_norm = i / max(num_frames - 1, 1)
            beat_idx = min(int(t_norm * beat_count), beat_count - 1)
            local_t = (t_norm * beat_count) - beat_idx

            beat = beats[beat_idx] if isinstance(beats[beat_idx], dict) else {}
            tag = str(beat.get("tag", "STORY BEAT"))[:20]
            caption = str(beat.get("caption", ""))[:38]
            mood = str(beat.get("mood", "excited")).lower()
            vfx = str(beat.get("vfx", "sparks")).lower()

            fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
            fig.patch.set_facecolor("#09111e")

            # Subtle impact shake on beat transitions
            shake_amp = max(0.0, 1.0 - local_t * 4.0) * 0.012
            jx = shake_amp * np.sin(t_global * 65.0)
            jy = shake_amp * np.cos(t_global * 72.0)

            ax = fig.add_axes([0.04 + jx, 0.16 + jy, 0.92, 0.58])
            ax.set_facecolor("#0d192c")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#334155")
                spine.set_linewidth(2.5)

            draw_motion_bg(ax, t_global, beat_idx, "#fbbf24")
            draw_vfx_layer(ax, local_t, beat_idx, vfx, color_main="#fbbf24", color_alt="#38bdf8")

            # Ground stage
            stage = FancyBboxPatch((-9.5, -15.5), 19.0, 4.0, boxstyle="round,pad=0.3", facecolor="#1e293b", edgecolor="#475569", lw=2.0, zorder=3)
            ax.add_patch(stage)

            # Cartoon cast (main character + companion reacting)
            char_x = -2.2 + 1.4 * np.sin(local_t * np.pi)
            draw_funny_cartoon(ax, char_x, -8.2, scale=1.55, t_anim=t_global, mood=mood, shirt_color=shirt_colors[beat_idx % len(shirt_colors)])
            draw_funny_cartoon(ax, 3.6, -8.8, scale=1.2, t_anim=t_global + 0.6, mood="cheering" if mood == "cheering" else "shocked", shirt_color="#38bdf8")

            draw_motion_card(fig, f"{beat_idx + 1}/{beat_count} • {tag}", caption, local_t, badge_color="#fbbf24")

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


def render_math_cartoon_short(data, voice_mp3, srt_path, out_mp4):
    total_dur = max(get_duration(voice_mp3), 10.0)
    fps = 24
    num_frames = int(round(total_dur * fps))
    frames_dir = f"{out_mp4}_frames"
    os.makedirs(frames_dir, exist_ok=True)
    mixed_audio_path = f"{out_mp4}_mixed.m4a"

    beats = data.get("beats") if isinstance(data.get("beats"), list) and data.get("beats") else [
        {"heading": "Parabola Bounce", "formula": "y = a(x - h)^2 + k", "shape": "parabola", "mood": "excited", "start_val": 0.5, "end_val": 2.8},
        {"heading": "Slope Tilt", "formula": "y = mx + b", "shape": "linear", "mood": "thinking", "start_val": -2.2, "end_val": 2.4},
        {"heading": "Sine Wave", "formula": "y = A sin(kx)", "shape": "sine", "mood": "shocked", "start_val": 0.8, "end_val": 3.8},
        {"heading": "Circle Grow", "formula": "x^2 + y^2 = r^2", "shape": "circle", "mood": "cheering", "start_val": 1.0, "end_val": 4.4},
    ]

    x = np.linspace(-6, 6, 350)
    beat_count = len(beats)

    try:
        for i in range(num_frames):
            t_global = i / fps
            t_norm = i / max(num_frames - 1, 1)
            beat_idx = min(int(t_norm * beat_count), beat_count - 1)
            local_t = (t_norm * beat_count) - beat_idx
            smooth_t = ease_in_out_cubic(0.5 - 0.5 * np.cos(2 * np.pi * local_t))

            beat = beats[beat_idx] if isinstance(beats[beat_idx], dict) else {}
            heading = str(beat.get("heading", "Math Beat"))[:26]
            formula = str(beat.get("formula", "f(x)"))[:28]
            shape = str(beat.get("shape", "parabola")).lower()
            mood = str(beat.get("mood", "excited")).lower()
            try:
                v0 = float(beat.get("start_val", 0.5))
            except (TypeError, ValueError):
                v0 = 0.5
            try:
                v1 = float(beat.get("end_val", 2.5))
            except (TypeError, ValueError):
                v1 = 2.5
            val = v0 + (v1 - v0) * smooth_t

            fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
            fig.patch.set_facecolor("#09111e")

            # Motion backdrop + cartoon host corner
            ax_bg = fig.add_axes([0.04, 0.16, 0.92, 0.58])
            ax_bg.set_facecolor("#0d192c")
            ax_bg.set_xticks([])
            ax_bg.set_yticks([])
            for spine in ax_bg.spines.values():
                spine.set_edgecolor("#334155")
                spine.set_linewidth(2.5)

            draw_motion_bg(ax_bg, t_global, beat_idx, "#38bdf8")
            draw_vfx_layer(ax_bg, local_t, beat_idx, "sparks", color_main="#38bdf8", color_alt="#fbbf24")
            draw_funny_cartoon(ax_bg, 6.8, -11.5, scale=1.05, t_anim=t_global, mood=mood, shirt_color="#8b5cf6")

            draw_motion_card(fig, f"{beat_idx + 1}/{beat_count} • {heading}", formula, local_t, badge_color="#38bdf8")

            # Live animated math graph
            ax = fig.add_axes([0.14, 0.34, 0.64, 0.35])
            ax.set_facecolor("#0f172a")
            ax.set_xlim(-6, 6)
            ax.set_ylim(-6, 6)
            ax.axhline(0, color="#64748b", lw=1.2, alpha=0.8)
            ax.axvline(0, color="#64748b", lw=1.2, alpha=0.8)
            ax.grid(True, color="#1e293b", linestyle="--", lw=0.9, alpha=0.85)
            ax.tick_params(colors="#cbd5e1", labelsize=11)

            if shape == "linear":
                y = np.clip(val * x + 0.8 * np.sin(local_t * np.pi), -6, 6)
                ax.plot(x, y, color="#38bdf8", lw=5)
            elif shape == "sine":
                amp = np.clip(abs(val), 0.6, 4.5)
                y = amp * np.sin(1.5 * x + local_t * 4.5)
                ax.plot(x, y, color="#f472b6", lw=5)
            elif shape == "circle":
                r = np.clip(abs(val), 0.8, 5.0)
                theta = np.linspace(0, 2 * np.pi * (0.2 + 0.8 * local_t), 350)
                ax.plot(r * np.cos(theta), r * np.sin(theta), color="#4ade80", lw=5)
            else:
                a = val if abs(val) >= 0.25 else 0.6
                h = 1.4 * np.sin(local_t * np.pi)
                y = np.clip(a * ((x - h) ** 2) - 2.0, -6, 6)
                ax.plot(x, y, color="#fbbf24", lw=5)
                ax.scatter([np.clip(h, -5.5, 5.5)], [-2.0], color="#ef4444", s=130, zorder=6)

            fig.text(
                0.46, 0.29, f"value = {val:.2f}",
                color="#7dd3fc", fontsize=21, fontweight="bold", ha="center", va="center"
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

    asyncio.run(synth_voice_and_srt(data["narration"], data["voice"], voice_mp3, srt_path))

    if data["niche"] == "math_animation":
        render_math_cartoon_short(data, voice_mp3, srt_path, final_mp4)
    else:
        render_cartoon_story_short(data, voice_mp3, srt_path, final_mp4)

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
