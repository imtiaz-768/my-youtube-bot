import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import edge_tts
import matplotlib
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Wedge
import matplotlib.pyplot as plt
import numpy as np
from google import genai
import requests

matplotlib.use("Agg")

HISTORY_FILE = "history.json"
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

BG_SOUND_CANDIDATES = [
    "assets/islamic_bg.mp3",
    "assets/nasheed_bg.mp3",
    "assets/bg_sound.mp3",
]

SUBTITLE_STYLE = (
    "FontName=DejaVu Sans,FontSize=15,PrimaryColour=&H00FFFFFF,"
    "OutlineColour=&H00000000,BorderStyle=3,Outline=2,Alignment=2,MarginV=160"
)

PALETTES = {
    "royal_emerald": {
        "bg_top": "#06241b",
        "bg_bot": "#03120e",
        "panel": "#0d382b",
        "primary": "#10b981",
        "accent": "#fbbf24",
        "secondary": "#38bdf8",
    },
    "midnight_gold": {
        "bg_top": "#121738",
        "bg_bot": "#070917",
        "panel": "#1b2454",
        "primary": "#f59e0b",
        "accent": "#fde047",
        "secondary": "#a78bfa",
    },
    "crimson_amber": {
        "bg_top": "#2b0d18",
        "bg_bot": "#12050a",
        "panel": "#471426",
        "primary": "#fb7185",
        "accent": "#fbbf24",
        "secondary": "#34d399",
    },
    "sapphire_cyan": {
        "bg_top": "#09213a",
        "bg_bot": "#040e1a",
        "panel": "#0f355c",
        "primary": "#22d3ee",
        "accent": "#facc15",
        "secondary": "#f472b6",
    },
    "plum_coral": {
        "bg_top": "#241036",
        "bg_bot": "#0e0617",
        "panel": "#3a1957",
        "primary": "#c084fc",
        "accent": "#fb923c",
        "secondary": "#2dd4bf",
    },
}

NICHES = {
    "islamic_stories": {
        "voice": "en-US-ChristopherNeural",
        "is_kids": False,
        "topic_hint": (
            "Diverse authentic Islamic stories, Hadith lessons, and moral tales from history "
            "(patience, sincerity, trust in Allah, honesty, gratitude, forgiveness, generosity, humility)"
        ),
        "style_rule": (
            "Pick a fresh story every time—never repeat the same plot or character setup. "
            "Start with an immediate hook, build a clear arc, and end with an uplifting moral."
        ),
    },
    "math_animation": {
        "voice": "en-US-ChristopherNeural",
        "is_kids": False,
        "topic_hint": (
            "Diverse visual math & science ideas (parabolas, slopes, sine/cosine waves, circles, "
            "exponential growth, symmetry, golden ratio intuition, vectors)"
        ),
        "style_rule": (
            "Pick a fresh math topic and visual style every time. Explain the intuition clearly and "
            "playfully with animated graphs and reactive cartoon visuals."
        ),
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
    palette_names = list(PALETTES.keys())

    if niche_key == "math_animation":
        prompt = f"""
Create a 30-42 second visual math cartoon Short script about: {cfg["topic_hint"]}.
Style: {cfg["style_rule"]}
Avoid repeating recent titles: {used_titles[-75:]}.

Return ONLY valid JSON with keys:
- "title": catchy Short title under 70 chars (include #Shorts)
- "description": two short sentences + 3 hashtags
- "narration": spoken text (~80-110 words, broken into 4-5 lively beats)
- "palette": one of {palette_names}
- "char_archetype": one of "scholar", "explorer", "artist", "merchant"
- "bg_prompt": vibrant 2D cartoon science/geometry studio background prompt (max 14 words, no text)
- "beats": list of 4 to 5 objects, each with:
  - "heading": short punchy label (max 4 words)
  - "formula": short plain formula (max 26 chars)
  - "shape": one of "parabola", "linear", "sine", "circle"
  - "mood": one of "excited", "shocked", "thinking", "cheering"
  - "vfx": one of "sparks", "shockwave", "rays", "confetti", "ripples"
  - "start_val": number
  - "end_val": number
"""
    else:
        prompt = f"""
Write a 35-50 second animated cartoon story YouTube Short script about: {cfg["topic_hint"]}.
Style: {cfg["style_rule"]}
Avoid repeating recent titles: {used_titles[-75:]}.
Make THIS story, its characters, setting, prop, color palette, and VFX unique to the plot.

Return ONLY valid JSON with keys:
- "title": compelling story title under 70 chars (include #Shorts)
- "description": two short sentences summarizing the story and moral + 3 hashtags
- "narration": spoken story (~95-130 words) with an immediate hook, rising tension, turning point, and clear moral lesson
- "palette": one of {palette_names}
- "char_archetype": one of "scholar", "explorer", "artist", "merchant"
- "prop_type": one of "lantern", "scroll", "boulder", "compass", "coins"
- "beats": list of 4 to 5 objects, each with:
  - "tag": short beat badge (max 3 words)
  - "caption": short on-screen beat line (max 6 words)
  - "scene_prompt": vivid 2D cartoon illustration prompt matching this story beat (max 16 words, expressive characters, vibrant colors, no text in image)
  - "mood": one of "excited", "shocked", "thinking", "cheering"
  - "vfx": one of "sparks", "shockwave", "rays", "confetti", "ripples"
"""

    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
    res = None
    last_err = None

    for model_name in models_to_try:
        for attempt in range(4):
            try:
                res = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                break
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                    wait_sec = 2 * (2 ** attempt)
                    print(f"{model_name} busy ({exc}), retrying in {wait_sec}s...")
                    time.sleep(wait_sec)
                    continue
                raise
        if res is not None:
            break

    if res is None:
        raise RuntimeError(f"All Gemini models busy after retries: {last_err}")

    data = json.loads(res.text)
    data["niche"] = niche_key
    data["voice"] = cfg["voice"]
    data["is_kids"] = False
    if data.get("palette") not in PALETTES:
        data["palette"] = palette_names[(slot + len(used_titles)) % len(palette_names)]
    return data


def generate_ai_cartoon_image(prompt_text, out_path):
    full_prompt = (
        "Vibrant 2D animated cartoon illustration, expressive Pixar and classic anime inspired lighting, "
        "clean line art, rich jewel colors, vertical composition, no text, no letters, no watermarks: "
        f"{prompt_text}"
    )

    if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN:
        cf_url = (
            f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}"
            "/ai/run/@cf/black-forest-labs/flux-1-schnell"
        )
        headers = {
            "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
            "Content-Type": "application/json",
        }
        try:
            resp = requests.post(
                cf_url,
                headers=headers,
                json={"prompt": full_prompt, "steps": 4},
                timeout=60,
            )
            if resp.status_code == 200:
                ctype = resp.headers.get("Content-Type", "")
                if "application/json" in ctype:
                    b64_img = resp.json().get("result", {}).get("image")
                    if b64_img:
                        with open(out_path, "wb") as f:
                            f.write(base64.b64decode(b64_img))
                        return out_path
                elif resp.content and len(resp.content) > 1000:
                    with open(out_path, "wb") as f:
                        f.write(resp.content)
                    return out_path
        except Exception as exc:
            print(f"Cloudflare image skipped: {exc}")

    if HF_TOKEN:
        hf_url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
        headers = {"Authorization": f"Bearer {HF_TOKEN}"}
        try:
            resp = requests.post(
                hf_url,
                headers=headers,
                json={"inputs": full_prompt},
                timeout=60,
            )
            if resp.status_code == 200 and resp.content and len(resp.content) > 1000:
                with open(out_path, "wb") as f:
                    f.write(resp.content)
                return out_path
        except Exception as exc:
            print(f"Hugging Face image skipped: {exc}")

    return None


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


def draw_elegant_bg(ax, t_global, beat_idx, pal):
    ax.set_xlim(-10, 10)
    ax.set_ylim(-18, 18)

    for k in range(7):
        frac = k / 6.0
        y_pos = -18.0 + frac * 34.0 + 0.9 * np.sin(t_global * 1.6 + k)
        band = FancyBboxPatch(
            (-10.5, y_pos),
            21.0,
            5.5,
            boxstyle="round,pad=0.2",
            facecolor=pal["panel"] if k % 2 == 0 else pal["bg_top"],
            edgecolor="none",
            alpha=0.35,
            zorder=0,
        )
        ax.add_patch(band)

    for r_scale, alpha in [(7.5, 0.08), (5.0, 0.14), (2.8, 0.22)]:
        halo = Circle((0, -1.5), radius=r_scale + 0.35 * np.sin(t_global * 4.0), facecolor=pal["accent"], edgecolor="none", alpha=alpha, zorder=1)
        ax.add_patch(halo)


def draw_vfx_layer(ax, local_t, beat_idx, vfx_type, pal):
    ax.set_xlim(-10, 10)
    ax.set_ylim(-18, 18)
    rng = np.random.default_rng(beat_idx * 131 + 19)
    burst_t = min(local_t * 2.4, 1.0)

    if vfx_type == "shockwave":
        for ring_i in range(3):
            p = float(np.clip((local_t * 1.6 - ring_i * 0.22) % 1.0, 0.0, 1.0))
            rad = 0.9 + p * 7.8
            ring = Circle((0, 0.5), radius=rad, fill=False, edgecolor=pal["accent"] if ring_i % 2 == 0 else pal["secondary"], lw=3.8 * (1.0 - p) + 1.0, alpha=(1.0 - p) * 0.8, zorder=7)
            ax.add_patch(ring)

    elif vfx_type == "rays":
        for i in range(14):
            ang = -np.pi * 0.9 + (np.pi * 0.8 * i / 13.0) + 0.07 * np.sin(local_t * 5.0 + i)
            length = 7.5 + 3.0 * np.sin(local_t * 7.0 + i * 1.4)
            ax.plot([0, np.cos(ang) * length], [3.5, 3.5 + np.sin(ang) * length], color=pal["accent"], alpha=0.25, lw=3.0, zorder=2)

    elif vfx_type == "confetti":
        for idx in range(26):
            px = float(rng.uniform(-8.5, 8.5)) + 0.85 * np.sin(local_t * 6.5 + idx)
            py = 15.5 - ((local_t * 21.0 + float(rng.uniform(0, 14))) % 31.0)
            sz = float(rng.uniform(0.28, 0.55))
            col = [pal["accent"], pal["primary"], pal["secondary"], "#ffffff"][idx % 4]
            patch = FancyBboxPatch((px - sz / 2, py - sz / 2), sz, sz * 0.65, boxstyle="round,pad=0.05", facecolor=col, edgecolor="none", alpha=0.9, zorder=7)
            ax.add_patch(patch)

    elif vfx_type == "ripples":
        for r_i in range(4):
            p = float(np.clip((local_t * 1.4 + r_i * 0.25) % 1.0, 0.0, 1.0))
            wave = Ellipse((0, -11.5), width=4.0 + p * 14.0, height=0.8 + p * 2.5, fill=False, edgecolor=pal["secondary"], lw=2.5 * (1.0 - p) + 0.8, alpha=(1.0 - p) * 0.7, zorder=4)
            ax.add_patch(wave)

    else:
        for idx in range(22):
            ang = (2 * np.pi * idx / 22) + 0.3 * beat_idx
            dist = 0.8 + burst_t * (3.6 + 2.4 * float(rng.uniform(0.3, 1.0)))
            fade = max(0.0, 1.0 - local_t * 1.1)
            ax.scatter([np.cos(ang) * dist], [1.5 + np.sin(ang) * dist], s=95 * fade + 15, color=pal["accent"] if idx % 2 == 0 else pal["primary"], alpha=fade, zorder=7)


def draw_styled_character(ax, cx, cy, scale, t_anim, archetype, mood, pal, facing=1):
    outfit_map = {
        "scholar": ("#0ea5e9", "#fef3c7", "turban"),
        "explorer": ("#16a34a", "#fde68a", "hood"),
        "artist": ("#e11d48", "#fed7aa", "beret"),
        "merchant": ("#d97706", "#fef08a", "cap"),
    }
    robe_col, skin_col, headwear = outfit_map.get(str(archetype).lower(), ("#10b981", "#fde68a", "turban"))
    mood = str(mood).lower()

    bounce = abs(np.sin(t_anim * 6.5)) * 0.42 * scale
    if mood == "shocked":
        bounce = abs(np.sin(t_anim * 17.0)) * 0.32 * scale

    foot_y = cy - 2.55 * scale + bounce
    leg_swing = 0.55 * np.sin(t_anim * 7.5) * scale * facing
    ax.plot([cx - 0.5 * scale, cx - 0.6 * scale + leg_swing], [cy - 1.1 * scale + bounce, foot_y], color="#1e293b", lw=6 * scale, solid_capstyle="round", zorder=5)
    ax.plot([cx + 0.5 * scale, cx + 0.6 * scale - leg_swing], [cy - 1.1 * scale + bounce, foot_y], color="#1e293b", lw=6 * scale, solid_capstyle="round", zorder=5)

    for lx, s_dir in [(cx - 0.6 * scale + leg_swing, 1), (cx + 0.6 * scale - leg_swing, -1)]:
        shoe = Ellipse((lx + 0.22 * scale * s_dir, foot_y - 0.1 * scale), 0.85 * scale, 0.42 * scale, facecolor="#0f172a", edgecolor=pal["accent"], lw=1.4, zorder=6)
        ax.add_patch(shoe)

    body = FancyBboxPatch(
        (cx - 1.15 * scale, cy - 1.35 * scale + bounce),
        2.3 * scale,
        1.75 * scale,
        boxstyle=f"round,pad={0.18 * scale}",
        facecolor=robe_col,
        edgecolor="#0f172a",
        lw=2.5,
        zorder=5,
    )
    ax.add_patch(body)

    sash = FancyBboxPatch(
        (cx - 1.1 * scale, cy - 0.55 * scale + bounce),
        2.2 * scale,
        0.32 * scale,
        boxstyle=f"round,pad={0.05 * scale}",
        facecolor=pal["accent"],
        edgecolor="#0f172a",
        lw=1.5,
        zorder=6,
    )
    ax.add_patch(sash)

    arm_wave = np.sin(t_anim * 8.5) * 0.65 * scale
    arm_top_y = cy + 0.95 * scale + bounce if mood in ("cheering", "shocked") else cy - 0.75 * scale + bounce + arm_wave * 0.35
    ax.plot([cx - 1.1 * scale, cx - 1.75 * scale], [cy - 0.25 * scale + bounce, arm_top_y], color=skin_col, lw=5.5 * scale, solid_capstyle="round", zorder=5)
    ax.plot([cx + 1.1 * scale, cx + 1.75 * scale], [cy - 0.25 * scale + bounce, arm_top_y - arm_wave * 0.25], color=skin_col, lw=5.5 * scale, solid_capstyle="round", zorder=5)

    squash = 1.0 + 0.07 * np.sin(t_anim * 9.5)
    head_y = cy + 1.35 * scale + bounce
    head = Ellipse((cx, head_y), 2.1 * scale * squash, 2.0 * scale / squash, facecolor=skin_col, edgecolor="#0f172a", lw=2.6, zorder=6)
    ax.add_patch(head)

    if headwear == "turban":
        ax.add_patch(Ellipse((cx, head_y + 0.85 * scale), 2.35 * scale, 1.05 * scale, facecolor="#ffffff", edgecolor="#0f172a", lw=2.2, zorder=7))
        ax.add_patch(Circle((cx + 0.25 * scale * facing, head_y + 0.85 * scale), radius=0.22 * scale, facecolor=pal["accent"], edgecolor="#0f172a", lw=1.4, zorder=8))
    elif headwear == "beret":
        ax.add_patch(Ellipse((cx + 0.1 * scale * facing, head_y + 0.82 * scale), 2.4 * scale, 0.85 * scale, facecolor=pal["secondary"], edgecolor="#0f172a", lw=2.2, zorder=7))
    elif headwear == "cap":
        ax.add_patch(Wedge((cx, head_y + 0.25 * scale), 1.15 * scale, 15, 165, facecolor="#1e293b", edgecolor="#0f172a", lw=2.2, zorder=7))
    else:
        ax.add_patch(Wedge((cx, head_y + 0.1 * scale), 1.25 * scale, 0, 180, facecolor=robe_col, edgecolor="#0f172a", lw=2.2, zorder=7))

    blink = (int(t_anim * 3.0) % 10 == 0) and (mood != "shocked")
    eye_r = 0.32 * scale if mood == "shocked" else 0.23 * scale
    for side in (-1, 1):
        ex = cx + side * 0.44 * scale + 0.08 * scale * facing
        ey = head_y + 0.08 * scale
        if blink:
            ax.plot([ex - 0.22 * scale, ex + 0.22 * scale], [ey, ey], color="#0f172a", lw=2.4, zorder=8)
        else:
            ax.add_patch(Circle((ex, ey), radius=eye_r, facecolor="#ffffff", edgecolor="#0f172a", lw=1.9, zorder=7))
            ax.add_patch(Circle((ex + 0.06 * scale * facing, ey), radius=eye_r * 0.5, facecolor="#0f172a", zorder=8))

        brow_y = ey + (0.4 * scale if mood in ("shocked", "excited") else 0.26 * scale)
        tilt = side * (-0.12 if mood == "thinking" else 0.14) * scale
        ax.plot([ex - 0.24 * scale, ex + 0.24 * scale], [brow_y - tilt, brow_y + tilt], color="#0f172a", lw=2.8, solid_capstyle="round", zorder=8)

    mx = cx + 0.08 * scale * facing
    my = head_y - 0.44 * scale
    if mood == "shocked":
        ax.add_patch(Ellipse((mx, my), 0.4 * scale, 0.56 * scale, facecolor="#7f1d1d", edgecolor="#0f172a", lw=2.0, zorder=8))
    elif mood == "thinking":
        ax.plot([mx - 0.25 * scale, mx + 0.25 * scale], [my, my + 0.08 * scale], color="#0f172a", lw=2.6, solid_capstyle="round", zorder=8)
    else:
        ax.add_patch(Wedge((mx, my + 0.08 * scale), 0.44 * scale, 195, 345, facecolor="#ef4444", edgecolor="#0f172a", lw=2.0, zorder=8))


def draw_motion_header(fig, title_text, subtitle_text, pop_t, pal):
    s_anim = ease_out_back(min(pop_t * 2.2, 1.0))
    ax_h = fig.add_axes([0.07, 0.78, 0.86, 0.12])
    ax_h.set_axis_off()
    ax_h.set_xlim(0, 10)
    ax_h.set_ylim(0, 3)

    box = FancyBboxPatch(
        (0.2, 0.2),
        9.6,
        2.6,
        boxstyle="round,pad=0.18",
        facecolor=pal["panel"],
        edgecolor=pal["accent"],
        lw=2.8 * max(s_anim, 0.45),
    )
    ax_h.add_patch(box)
    ax_h.text(5.0, 1.98, title_text[:36], color="#ffffff", fontsize=23 * max(s_anim, 0.65), fontweight="bold", ha="center", va="center")
    ax_h.text(5.0, 0.92, subtitle_text[:44], color=pal["accent"], fontsize=18 * max(s_anim, 0.65), fontweight="bold", ha="center", va="center")


def render_cartoon_story_short(data, voice_mp3, srt_path, out_mp4):
    total_dur = max(get_duration(voice_mp3), 10.0)
    fps = 24
    num_frames = int(round(total_dur * fps))
    frames_dir = f"{out_mp4}_frames"
    os.makedirs(frames_dir, exist_ok=True)
    mixed_audio_path = f"{out_mp4}_mixed.m4a"

    pal = PALETTES.get(str(data.get("palette", "")), PALETTES["royal_emerald"])
    archetype = str(data.get("char_archetype", "scholar")).lower()

    beats = data.get("beats") if isinstance(data.get("beats"), list) and data.get("beats") else [
        {"tag": "BEGINNING", "caption": "A journey starts with sincerity", "scene_prompt": "Cartoon traveler walking along a glowing desert path under twilight stars", "mood": "excited", "vfx": "rays"},
        {"tag": "THE TEST", "caption": "Unexpected hardship blocks the path", "scene_prompt": "Cartoon friends facing a giant boulder blocking a mountain cave in a storm", "mood": "shocked", "vfx": "shockwave"},
        {"tag": "TURNING POINT", "caption": "Trusting Allah with pure intention", "scene_prompt": "Cartoon character praying earnestly in a dim cave as golden light peeks through", "mood": "thinking", "vfx": "sparks"},
        {"tag": "THE LESSON", "caption": "Sincere deeds light the way", "scene_prompt": "Cartoon travelers walking happily out into a bright golden sunrise valley", "mood": "cheering", "vfx": "confetti"},
    ]
    beat_count = len(beats)

    beat_images = []
    for idx, b in enumerate(beats):
        prompt_str = str(b.get("scene_prompt") or b.get("caption") or "Vibrant Islamic moral cartoon scene")
        img_path = f"{out_mp4}_ai_beat_{idx}.png"
        created = generate_ai_cartoon_image(prompt_str, img_path)
        loaded_img = None
        if created and os.path.exists(created):
            try:
                loaded_img = plt.imread(created)
            except Exception:
                loaded_img = None
            os.remove(created)
        beat_images.append(loaded_img)

    try:
        for i in range(num_frames):
            t_global = i / fps
            t_norm = i / max(num_frames - 1, 1)
            beat_idx = min(int(t_norm * beat_count), beat_count - 1)
            local_t = (t_norm * beat_count) - beat_idx

            beat = beats[beat_idx] if isinstance(beats[beat_idx], dict) else {}
            tag = str(beat.get("tag", "STORY"))[:20]
            caption = str(beat.get("caption", ""))[:38]
            mood = str(beat.get("mood", "excited")).lower()
            vfx = str(beat.get("vfx", "rays")).lower()

            fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
            fig.patch.set_facecolor(pal["bg_bot"])

            shake = max(0.0, 1.0 - local_t * 4.5) * 0.01
            jx = shake * np.sin(t_global * 60.0)
            jy = shake * np.cos(t_global * 68.0)

            ax = fig.add_axes([0.04 + jx, 0.16 + jy, 0.92, 0.58])
            ax.set_facecolor(pal["bg_top"])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(pal["primary"])
                sp.set_linewidth(2.5)

            ai_img = beat_images[beat_idx] if beat_idx < len(beat_images) else None
            if ai_img is not None:
                h_img, w_img = ai_img.shape[0], ai_img.shape[1]
                zoom = 1.06 + 0.18 * local_t
                crop_w = max(int(w_img / zoom), 10)
                crop_h = max(int(h_img / zoom), 10)
                pan_x = 0.5 + 0.16 * np.sin(np.pi * local_t) * (1 if beat_idx % 2 == 0 else -1)
                pan_y = 0.5 + 0.10 * np.cos(np.pi * local_t)
                x0 = int(np.clip((w_img - crop_w) * pan_x, 0, max(w_img - crop_w, 0)))
                y0 = int(np.clip((h_img - crop_h) * pan_y, 0, max(h_img - crop_h, 0)))
                ax.imshow(ai_img[y0:y0 + crop_h, x0:x0 + crop_w], aspect="auto", zorder=1)

                ax_vfx = fig.add_axes([0.04 + jx, 0.16 + jy, 0.92, 0.58], frameon=False)
                ax_vfx.set_axis_off()
                draw_vfx_layer(ax_vfx, local_t, beat_idx, vfx, pal)
                draw_styled_character(ax_vfx, 6.8, -11.8, scale=0.95, t_anim=t_global, archetype=archetype, mood=mood, pal=pal, facing=-1)
            else:
                draw_elegant_bg(ax, t_global, beat_idx, pal)
                draw_vfx_layer(ax, local_t, beat_idx, vfx, pal)
                floor = FancyBboxPatch((-9.6, -16.2), 19.2, 3.6, boxstyle="round,pad=0.2", facecolor=pal["panel"], edgecolor=pal["primary"], lw=2.0, zorder=3)
                ax.add_patch(floor)
                move_x = -1.6 + 2.2 * np.sin(local_t * np.pi)
                draw_styled_character(ax, move_x, -8.3, scale=1.55, t_anim=t_global, archetype=archetype, mood=mood, pal=pal, facing=1)

            draw_motion_header(fig, f"{beat_idx + 1}/{beat_count} • {tag}", caption, local_t, pal)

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

    pal = PALETTES.get(str(data.get("palette", "")), PALETTES["midnight_gold"])
    archetype = str(data.get("char_archetype", "scholar")).lower()

    bg_prompt = str(data.get("bg_prompt") or "Vibrant 2D cartoon math observatory with glowing geometric constellations")
    bg_file = f"{out_mp4}_ai_math_bg.png"
    created_bg = generate_ai_cartoon_image(bg_prompt, bg_file)
    ai_bg_img = None
    if created_bg and os.path.exists(created_bg):
        try:
            ai_bg_img = plt.imread(created_bg)
        except Exception:
            ai_bg_img = None
        os.remove(created_bg)

    beats = data.get("beats") if isinstance(data.get("beats"), list) and data.get("beats") else [
        {"heading": "Curve Intuition", "formula": "y = a(x - h)^2 + k", "shape": "parabola", "mood": "excited", "vfx": "sparks", "start_val": 0.5, "end_val": 2.8},
        {"heading": "Rate of Change", "formula": "y = mx + b", "shape": "linear", "mood": "thinking", "vfx": "rays", "start_val": -2.2, "end_val": 2.4},
        {"heading": "Wave Rhythm", "formula": "y = A sin(kx)", "shape": "sine", "mood": "shocked", "vfx": "ripples", "start_val": 0.8, "end_val": 3.8},
        {"heading": "Radius Growth", "formula": "x^2 + y^2 = r^2", "shape": "circle", "mood": "cheering", "vfx": "confetti", "start_val": 1.0, "end_val": 4.4},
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
            vfx = str(beat.get("vfx", "sparks")).lower()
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
            fig.patch.set_facecolor(pal["bg_bot"])

            ax_bg = fig.add_axes([0.04, 0.16, 0.92, 0.58])
            ax_bg.set_facecolor(pal["bg_top"])
            ax_bg.set_xticks([])
            ax_bg.set_yticks([])
            for sp in ax_bg.spines.values():
                sp.set_edgecolor(pal["primary"])
                sp.set_linewidth(2.5)

            if ai_bg_img is not None:
                h_img, w_img = ai_bg_img.shape[0], ai_bg_img.shape[1]
                zoom = 1.08 + 0.14 * np.sin(2 * np.pi * t_norm)
                crop_w = max(int(w_img / zoom), 10)
                crop_h = max(int(h_img / zoom), 10)
                x0 = int((w_img - crop_w) * 0.5)
                y0 = int((h_img - crop_h) * 0.5)
                ax_bg.imshow(ai_bg_img[y0:y0 + crop_h, x0:x0 + crop_w], aspect="auto", zorder=1)
                ax_bg.add_patch(FancyBboxPatch((0, 0), w_img, h_img, facecolor=pal["bg_bot"], alpha=0.45, zorder=2))
            else:
                draw_elegant_bg(ax_bg, t_global, beat_idx, pal)

            ax_ov = fig.add_axes([0.04, 0.16, 0.92, 0.58], frameon=False)
            ax_ov.set_axis_off()
            draw_vfx_layer(ax_ov, local_t, beat_idx, vfx, pal)
            draw_styled_character(ax_ov, 6.8, -11.6, scale=1.02, t_anim=t_global, archetype=archetype, mood=mood, pal=pal, facing=-1)

            draw_motion_header(fig, f"{beat_idx + 1}/{beat_count} • {heading}", formula, local_t, pal)

            ax = fig.add_axes([0.13, 0.34, 0.65, 0.35])
            ax.set_facecolor(pal["bg_bot"])
            ax.set_xlim(-6, 6)
            ax.set_ylim(-6, 6)
            ax.axhline(0, color=pal["primary"], lw=1.2, alpha=0.65)
            ax.axvline(0, color=pal["primary"], lw=1.2, alpha=0.65)
            ax.grid(True, color=pal["panel"], linestyle="--", lw=0.9, alpha=0.85)
            ax.tick_params(colors="#e2e8f0", labelsize=11)

            if shape == "linear":
                y = np.clip(val * x + 0.8 * np.sin(local_t * np.pi), -6, 6)
                ax.plot(x, y, color=pal["secondary"], lw=5)
            elif shape == "sine":
                amp = np.clip(abs(val), 0.6, 4.5)
                y = amp * np.sin(1.5 * x + local_t * 4.5)
                ax.plot(x, y, color=pal["secondary"], lw=5)
            elif shape == "circle":
                r = np.clip(abs(val), 0.8, 5.0)
                theta = np.linspace(0, 2 * np.pi * (0.2 + 0.8 * local_t), 350)
                ax.plot(r * np.cos(theta), r * np.sin(theta), color=pal["primary"], lw=5)
            else:
                a = val if abs(val) >= 0.25 else 0.6
                h = 1.4 * np.sin(local_t * np.pi)
                y = np.clip(a * ((x - h) ** 2) - 2.0, -6, 6)
                ax.plot(x, y, color=pal["accent"], lw=5)
                ax.scatter([np.clip(h, -5.5, 5.5)], [-2.0], color=pal["secondary"], s=130, zorder=6)

            fig.text(
                0.45, 0.29, f"value = {val:.2f}",
                color=pal["accent"], fontsize=21, fontweight="bold", ha="center", va="center"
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
