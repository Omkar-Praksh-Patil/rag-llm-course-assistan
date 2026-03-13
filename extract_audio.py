"""
Convert MP4 videos to MP3 audio files using FFmpeg.
Skips files that have already been converted.
"""

import os
import subprocess
import sys

input_folder = "MP4_Videos"
output_folder = "MP3_Videos"

os.makedirs(output_folder, exist_ok=True)

# Validate input folder exists
if not os.path.exists(input_folder):
    print(f"❌ Input folder '{input_folder}' not found!")
    print("   Place your MP4 videos in this folder and try again.")
    sys.exit(1)

files = [f for f in os.listdir(input_folder) if f.lower().endswith(".mp4")]

if not files:
    print(f"❌ No MP4 files found in '{input_folder}'")
    sys.exit(1)

print(f"🎬 Found {len(files)} MP4 file(s) to process\n")

converted = 0
skipped = 0

for file in files:
    input_path = os.path.join(input_folder, file)
    output_name = file.rsplit(".", 1)[0] + ".mp3"
    output_path = os.path.join(output_folder, output_name)

    # Skip if already converted
    if os.path.exists(output_path):
        print(f"⏭️  Skipping (already exists): {output_name}")
        skipped += 1
        continue

    print(f"🔄 Converting ({converted + skipped + 1}/{len(files)}): {file}")
    
    try:
        result = subprocess.run(
            ["ffmpeg", "-i", input_path, "-y", output_path],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"❌ FFmpeg error for {file}: {result.stderr[:200]}")
            continue
        converted += 1
        print(f"✅ Done: {output_name}")
    except FileNotFoundError:
        print("❌ FFmpeg not found! Install FFmpeg and add it to PATH.")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error converting {file}: {e}")

print(f"\nExtraction complete. Converted: {converted}, Skipped: {skipped}, Total: {len(files)}")
