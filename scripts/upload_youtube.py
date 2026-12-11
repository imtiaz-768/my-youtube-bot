import json
import os
import sys
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload


def main():
    meta_path = sys.argv[1]
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    is_kids = bool(meta.get("is_kids", False))
    category_id = "27" if is_kids else "28"  # 27 = Education, 28 = Science & Technology

    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    youtube = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": meta["title"][:100],
            "description": meta["description"],
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": is_kids,
        },
    }

    media = MediaFileUpload(meta["video_path"], mimetype="video/mp4", resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    res = None
    while res is None:
        _, res = req.next_chunk()

    print(f"Uploaded video ID: {res['id']} | is_kids={is_kids}")


if __name__ == "__main__":
    main()
