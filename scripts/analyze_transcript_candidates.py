import os
import re
import json
import csv
from collections import defaultdict
from datasets import load_from_disk
from transformers import AutoProcessor

DATASET_PATH = "Hindi_Marathi_ASR_Dataset"
TRANSCRIPT_DIR = "transcripts"
OUTPUT_FILE = "transcript_candidate_analysis.csv"


def clean_text(text):
    chars_to_ignore_regex = r'[।॥\.,\?!:;\-\(\)\[\]\{\}\"\' ]'
    text = re.sub(chars_to_ignore_regex, ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


print("Loading dataset...")
dataset = load_from_disk(DATASET_PATH)

print("Loading original tokenizer...")
processor = AutoProcessor.from_pretrained(
    "theainerd/Wav2Vec2-large-xlsr-hindi"
)
tokenizer = processor.tokenizer

candidate_map = defaultdict(list)

print("Reading transcript files...")

for filename in os.listdir(TRANSCRIPT_DIR):
    if not filename.endswith(".json"):
        continue

    filepath = os.path.join(TRANSCRIPT_DIR, filename)

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    transcripts = data["Transcripts"]

    for sample_id, item in list(transcripts.items())[:4000]:
        original_text = item["Transcript"]
        cleaned_text = clean_text(original_text)
        key = tuple(tokenizer(cleaned_text).input_ids)

        candidate_map[key].append({
            "sample_id": sample_id,
            "source_file": filename,
            "transcript": original_text
        })

results = []

for split in ["train", "validation"]:
    print(f"Analyzing {split}...")

    for index, row in enumerate(dataset[split]):
        key = tuple(int(x) for x in row["labels"])
        candidates = candidate_map.get(key, [])

        texts = set(c["transcript"] for c in candidates)

        if len(candidates) == 0:
            status = "UNMATCHED"
        elif len(candidates) == 1:
            status = "UNIQUE_MATCH"
        elif len(texts) == 1:
            status = "DUPLICATE_TEXT"
        else:
            status = "CONFLICTING_TEXT"

        results.append({
            "split": split,
            "dataset_index": index,
            "status": status,
            "number_of_candidates": len(candidates),
            "number_of_unique_transcripts": len(texts),
            "candidates_json": json.dumps(
                candidates, ensure_ascii=False
            )
        })

with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n========== ANALYSIS RESULTS ==========")

for status in [
    "UNIQUE_MATCH",
    "DUPLICATE_TEXT",
    "CONFLICTING_TEXT",
    "UNMATCHED"
]:
    count = sum(r["status"] == status for r in results)
    print(f"{status}: {count}")

print("\nSaved:", OUTPUT_FILE)