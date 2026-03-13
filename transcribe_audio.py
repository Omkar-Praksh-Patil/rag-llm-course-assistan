"""
Transcribe MP3 audio files to JSON using Whisper large-v2.
Creates chunked transcripts with timestamps for each audio file.
Skips files that have already been transcribed.
"""

import whisper
import json
import os
import sys

print("[*] Script Started")

# Load model once
print("[*] Loading Whisper large-v2 model (this may take a minute)...")
model = whisper.load_model("large-v2")
print("[*] Model Loaded\n")

# Use relative paths (works on any machine)
audio_folder = "MP3_Videos"
output_folder = "Transcripts_JSON"

# Validate input folder
if not os.path.exists(audio_folder):
    print(f"❌ Audio folder '{audio_folder}' not found!")
    print("   Run step 1 first to convert videos to MP3.")
    sys.exit(1)

# Create JSON folder
os.makedirs(output_folder, exist_ok=True)

# List all mp3 files
audios = [a for a in os.listdir(audio_folder) if a.endswith(".mp3")]

if not audios:
    print(f"❌ No MP3 files found in '{audio_folder}'")
    sys.exit(1)

print(f"🎵 Found {len(audios)} MP3 file(s) to process\n")

transcribed = 0
skipped = 0

# Process each file
for i, audio in enumerate(audios, 1):
    json_name = audio.replace(".mp3", ".json")
    json_path = os.path.join(output_folder, json_name)

    # Skip if already transcribed
    if os.path.exists(json_path):
        print(f"⏭️  Skipping ({i}/{len(audios)}): {audio} (already transcribed)")
        skipped += 1
        continue

    print(f"🎧 Processing ({i}/{len(audios)}): {audio}")

    audio_path = os.path.join(audio_folder, audio)

    try:
        # Transcribe
        result = model.transcribe(
            audio=audio_path,
            language="hi",
            task="translate",
            word_timestamps=False
        )

        # Build chunks
        chunks = []
        for segment in result["segments"]:
            chunks.append({
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"]
            })

        # Save JSON
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "filename": audio,
                "text": result["text"],
                "chunks": chunks
            }, f, indent=4, ensure_ascii=False)

        transcribed += 1
        print(f"[*] Saved -> {json_path} ({len(chunks)} chunks)\n")

    except Exception as e:
        print(f"[!] Error processing {audio}: {e}\n")

print(f"Done! Transcribed: {transcribed}, Skipped: {skipped}, Total: {len(audios)}")
