import pandas as pd

df = pd.read_csv("recovered_transcript_mapping.csv")

amb = df[df["status"] == "AMBIGUOUS"].copy()

results = []

for sample_id, group in amb.groupby("sample_id"):

    transcript_count = group["transcript"].nunique()
    split_count = group["split"].nunique()

    if transcript_count > 1:
        category = "TRANSCRIPT_CONFLICT"

    elif split_count > 1:
        category = "CROSS_SPLIT_DUPLICATE"

    else:
        category = "EXACT_DUPLICATE"

    results.append({
        "sample_id": sample_id,
        "language": sample_id.split("_")[2],
        "number_of_rows": len(group),
        "number_of_transcripts": transcript_count,
        "number_of_splits": split_count,
        "category": category,
        "transcript": group.iloc[0]["transcript"]
    })

report = pd.DataFrame(results)

report.to_csv(
    "ambiguity_categories.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nAmbiguity category summary:")
print(report["category"].value_counts())

print("\nLanguage-wise summary:")
print(pd.crosstab(report["language"], report["category"]))

print("\nSaved: ambiguity_categories.csv")

