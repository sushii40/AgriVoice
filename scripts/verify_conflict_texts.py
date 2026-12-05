import pandas as pd
import json
import re

df = pd.read_csv("transcript_candidate_analysis.csv")
conflicts = df[df["status"] == "CONFLICTING_TEXT"]

def clean_text(text):
    text = re.sub(r'[।॥\.,\?!:;\-\(\)\[\]\{\}\"\'|]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

same_after_cleaning = 0
still_different = 0

for _, row in conflicts.iterrows():
    candidates = json.loads(row["candidates_json"])

    cleaned = set(
        clean_text(candidate["transcript"])
        for candidate in candidates
    )

    if len(cleaned) == 1:
        same_after_cleaning += 1
    else:
        still_different += 1

print("\n========== CONFLICT VERIFICATION ==========")
print("Total conflicts:", len(conflicts))
print("Same after cleaning:", same_after_cleaning)
print("Still different:", still_different)