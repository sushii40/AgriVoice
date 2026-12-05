import re
import pandas as pd
from datasets import load_from_disk
from transformers import AutoProcessor

DATASET_PATH = "Hindi_Marathi_ASR_Dataset"
MAPPING_FILE = "clean_transcript_mapping.csv"

print("Loading dataset...")
dataset = load_from_disk(DATASET_PATH)

print("Loading tokenizer...")
processor = AutoProcessor.from_pretrained(
    "theainerd/Wav2Vec2-large-xlsr-hindi"
)
tokenizer = processor.tokenizer

print("Loading clean transcript mapping...")
mapping = pd.read_csv(MAPPING_FILE)

def clean_text(text):
    text = re.sub(
        r'[।॥\.,\?!:;\-\(\)\[\]\{\}\"\' ]',
        ' ',
        text
    )
    return re.sub(r'\s+', ' ', text).strip()

total = 0
matched = 0
mismatched = 0
examples = []

for split in ["train", "validation"]:

    split_mapping = mapping[mapping["split"] == split]

    for _, row in split_mapping.iterrows():

        index = int(row["dataset_index"])
        transcript = clean_text(row["transcript"])

        expected_ids = dataset[split][index]["labels"]
        actual_ids = tokenizer(transcript).input_ids

        total += 1

        if actual_ids == expected_ids:
            matched += 1
        else:
            mismatched += 1

            if len(examples) < 5:
                examples.append({
                    "split": split,
                    "index": index,
                    "transcript": transcript,
                    "expected_ids": expected_ids[:20],
                    "actual_ids": actual_ids[:20]
                })

print("\n========== ALIGNMENT RESULTS ==========")
print("Total samples:", total)
print("Exact matches:", matched)
print("Mismatches:", mismatched)

if examples:
    print("\nFirst mismatch examples:")
    for example in examples:
        print(example)

if mismatched == 0:
    print("\nSUCCESS: All transcripts match the original labels!")
else:
    print("\nWARNING: Investigate mismatched samples before training.")