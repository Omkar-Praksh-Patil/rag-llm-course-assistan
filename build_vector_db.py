"""
Create embeddings for transcript chunks and save as a DataFrame.
Uses BGE-M3 model via Ollama for multilingual embeddings.
"""

import os
import json
import sys
import pandas as pd
import numpy as np
import joblib
from utils import create_embedding

json_folder = "Transcripts_JSON"

# Validate
if not os.path.exists(json_folder):
    print(f"[!] Folder '{json_folder}' not found!")
    print("    Run transcription first to create transcripts.")
    sys.exit(1)

jsons = [f for f in os.listdir(json_folder) if f.endswith(".json")]

if not jsons:
    print(f"[!] No JSON files found in '{json_folder}'")
    sys.exit(1)

print(f"[*] Found {len(jsons)} JSON file(s) to process\n")

my_lst = []
chunk_id = 0

for i, json_file in enumerate(jsons, 1):
    # Extract video number & title from filename
    # Example filename: "1 -Understanding Large Language Models (LLMs).json"
    base = json_file.replace(".json", "")
    parts = base.split(" ", 1)

    video_number = parts[0]
    video_title = parts[1].lstrip("- ")

    # Load JSON content
    with open(os.path.join(json_folder, json_file), encoding="utf-8") as f:
        content = json.load(f)

    num_chunks = len(content['chunks'])
    print(f"[*] ({i}/{len(jsons)}) Creating embeddings for: {json_file} ({num_chunks} chunks)")

    try:
        # Create embeddings for all chunk texts
        embedding = create_embedding([c['text'] for c in content['chunks']])

        # Add metadata to each chunk
        for j, chunk in enumerate(content['chunks']):
            chunk['chunk_id'] = chunk_id
            chunk['embedding'] = embedding[j]
            chunk['video_number'] = video_number
            chunk['video_title'] = video_title
            chunk_id += 1
            my_lst.append(chunk)

        print(f"[*] Done ({num_chunks} chunks embedded)\n")

    except Exception as e:
        print(f"[!] Error processing {json_file}: {e}")
        print("    Is Ollama running? Start with: ollama serve\n")

# Create and save DataFrame
if my_lst:
    df = pd.DataFrame.from_records(my_lst)
    joblib.dump(df, 'embeddings.joblib')
    print(f"[*] Saved embeddings.joblib with {len(df)} total chunks from {len(jsons)} videos.")
else:
    print("[!] No chunks were processed. Check errors above.")
