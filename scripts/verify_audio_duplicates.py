import numpy as np
import pandas as pd
from datasets import load_from_disk

print("Loading dataset...")
dataset = load_from_disk("Hindi_Marathi_ASR_Dataset")

print("Loading cross-split records...")
df = pd.read_csv("cross_split_review.csv")

results = []

for sample_id, group in df.groupby("sample_id"):

    train_row = group[group["split"] == "train"].iloc[0]
    val_row = group[group["split"] == "validation"].iloc[0]

    train_audio = np.asarray(
        dataset["train"][int(train_row["dataset_index"])]["input_values"]
    )

    val_audio = np.asarray(
        dataset["validation"][int(val_row["dataset_index"])]["input_values"]
    )

    same_length = len(train_audio) == len(val_audio)

    identical_audio = (
        same_length and np.array_equal(train_audio, val_audio)
    )

    results.append({
        "sample_id": sample_id,
        "train_index": int(train_row["dataset_index"]),
        "validation_index": int(val_row["dataset_index"]),
        "train_length": len(train_audio),
        "validation_length": len(val_audio),
        "same_length": same_length,
        "identical_audio": identical_audio
    })

report = pd.DataFrame(results)

report.to_csv(
    "audio_duplicate_verification.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== AUDIO VERIFICATION ==========")
print("Total sample IDs:", len(report))
print("\nIdentical audio:", report["identical_audio"].sum())
print("Different audio:", (~report["identical_audio"]).sum())

print("\nFirst 15 results:")
print(report.head(15).to_string(index=False))

print("\nSaved: audio_duplicate_verification.csv")