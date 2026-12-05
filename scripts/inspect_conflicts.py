import pandas as pd
import json

df = pd.read_csv("transcript_candidate_analysis.csv")

conflicts = df[df["status"] == "CONFLICTING_TEXT"]

print("Total conflicting samples:", len(conflicts))

for _, row in conflicts.head(10).iterrows():
    print("\n" + "=" * 70)
    print("Split:", row["split"])
    print("Dataset index:", row["dataset_index"])

    candidates = json.loads(row["candidates_json"])

    for i, candidate in enumerate(candidates, 1):
        print(f"\nCandidate {i}")
        print("Sample ID:", candidate["sample_id"])
        print("Source:", candidate["source_file"])
        print("Transcript:", candidate["transcript"])