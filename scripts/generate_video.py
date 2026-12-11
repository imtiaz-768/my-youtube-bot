import asyncio
import json
import os
import subprocess
import sys
import edge_tts
import requests
from google import genai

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
    "kids": {
        "voice": "en-US-AnaNeural",
        "is_kids": True,
        "topic_hint": "Fun, gentle kids learning (animals, counting, colors, shapes for young kids)",
        "style_rule": "Warm, cheerful, simple words. Zero scary or dark topics.",
        "fallback_queries": ["cute puppy", "colorful balloons", "baby elephant"],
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
    key = "mystery_space" if slot % 2 == 0 else "kids"
    return key, NICHES[key]


def build_script(slot, used_titles):
    niche_key, cfg = get_niche_for_slot(slot)
    client = genai.Client(api_key=GEMINI_API_KEY)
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
    data["is_kids"] = cfg["is_kids"]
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
        t_start = idx - 1
        t_start_sec = (idx - 1) * step
        t_end_sec = max(idx * step, t_start_sec + 0.4)
        _ = t_start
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

    asyncio.run(synth_voice_and_srt(data["narration"], data["voice"], voice_mp3, srt_path))
    clips = fetch_clips(data["queries"], cfg["fallback_queries"], f"s{slot}")
    render_final(clips, voice_mp3, srt_path, final_mp4)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "title": data["title"],
            "description": data["description"],
            "video_path": final_mp4,
            "niche": data["niche"],
            "is_kids": data["is_kids"],
        }, f)

    history.append(data["title"])
    save_history(history)
    print(f"Created {final_mp4} ({data['niche']}): {data['title']}")


if __name__ == "__main__":
    main()
