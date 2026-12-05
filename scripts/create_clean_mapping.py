import pandas as pd
import json
import re

INPUT_FILE = "transcript_candidate_analysis.csv"
OUTPUT_FILE = "clean_transcript_mapping.csv"


def clean_text(text):
    text = re.sub(
        r'[।॥\.,\?!:;\-\(\)\[\]\{\}\"\' ]',
        ' ',
        text
    )
    return re.sub(r'\s+', ' ', text).strip()


df = pd.read_csv(INPUT_FILE)
results = []

for _, row in df.iterrows():

    candidates = json.loads(row["candidates_json"])

    if not candidates:
        raise ValueError(
            f"No transcript candidates for {row['split']} index "
            f"{row['dataset_index']}"
        )

    cleaned_texts = {
        clean_text(candidate["transcript"])
        for candidate in candidates
    }

    if len(cleaned_texts) != 1:
        raise ValueError(
            f"Unresolved transcript conflict at "
            f"{row['split']} index {row['dataset_index']}"
        )

    results.append({
        "split": row["split"],
        "dataset_index": row["dataset_index"],
        "transcript": cleaned_texts.pop(),
        "original_status": row["status"],
        "number_of_candidates": len(candidates),
        "candidate_sample_ids": json.dumps(
            [c["sample_id"] for c in candidates],
            ensure_ascii=False
        )
    })


output = pd.DataFrame(results)

output.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== CLEAN MAPPING RESULTS ==========")
print("Total samples:", len(output))
print("Train samples:", (output["split"] == "train").sum())
print("Validation samples:", (output["split"] == "validation").sum())
print("Missing transcripts:", output["transcript"].isna().sum())
print("Empty transcripts:", (output["transcript"].str.strip() == "").sum())

print("\nSaved:", OUTPUT_FILE)