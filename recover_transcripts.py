import os
import re
import json
import csv
from collections import defaultdict
from datasets import load_from_disk
from transformers import AutoProcessor

DATASET_PATH = "Hindi_Marathi_ASR_Dataset"
TRANSCRIPT_DIR = "transcripts"
OUTPUT_FILE = "recovered_transcript_mapping.csv"

print("Loading existing dataset...")
dataset = load_from_disk(DATASET_PATH)

print("Loading tokenizer...")
processor = AutoProcessor.from_pretrained(
    "theainerd/Wav2Vec2-large-xlsr-hindi"
)
tokenizer = processor.tokenizer

def clean_text(text):
    chars_to_ignore_regex = r'[।॥\.,\?!:;\-\(\)\[\]\{\}\"\' ]'
    text = re.sub(chars_to_ignore_regex, ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("Reading transcript JSON files...")
candidate_map = defaultdict(list)

json_files = [
    f for f in os.listdir(TRANSCRIPT_DIR)
    if f.endswith(".json")
]

for filename in json_files:
    filepath = os.path.join(TRANSCRIPT_DIR, filename)

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    transcripts = data["Transcripts"]

    # Match the original preprocessing limit: first 4000 entries.
    for sample_id, item in list(transcripts.items())[:4000]:
        original_text = item["Transcript"]
        cleaned_text = clean_text(original_text)

        token_ids = tokenizer(cleaned_text).input_ids
        key = tuple(token_ids)

        candidate_map[key].append({
            "sample_id": sample_id,
            "source_file": filename,
            "transcript": original_text
        })

print("Transcript candidates loaded:", sum(len(v) for v in candidate_map.values()))

results = []
total_matched = 0
total_ambiguous = 0
total_unmatched = 0

for split in ["train", "validation"]:
    print(f"\nMatching {split} samples...")

    for index, row in enumerate(dataset[split]):
        label_key = tuple(int(x) for x in row["labels"])
        matches = candidate_map.get(label_key, [])

        if len(matches) == 1:
            match = matches[0]
            status = "MATCHED"
            total_matched += 1
            sample_id = match["sample_id"]
            source_file = match["source_file"]
            transcript = match["transcript"]

        elif len(matches) > 1:
            match = matches[0]
            status = "AMBIGUOUS"
            total_ambiguous += 1
            sample_id = match["sample_id"]
            source_file = match["source_file"]
            transcript = match["transcript"]

        else:
            status = "UNMATCHED"
            total_unmatched += 1
            sample_id = ""
            source_file = ""
            transcript = ""

        results.append({
            "split": split,
            "dataset_index": index,
            "status": status,
            "sample_id": sample_id,
            "source_file": source_file,
            "transcript": transcript,
            "number_of_matches": len(matches)
        })

with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n========== MATCHING RESULTS ==========")
print("Total dataset samples:", len(results))
print("Unique matches:", total_matched)
print("Ambiguous matches:", total_ambiguous)
print("Unmatched samples:", total_unmatched)
print("Mapping saved to:", OUTPUT_FILE)
