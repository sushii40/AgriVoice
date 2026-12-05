import pandas as pd

df = pd.read_csv("recovered_transcript_mapping.csv")

ambiguous = df[df["status"] == "AMBIGUOUS"].copy()

print("Total ambiguous records:", len(ambiguous))

print("\nAmbiguous records by language:")
ambiguous["language"] = ambiguous["sample_id"].str.extract(r"_(mr|hi)_")
print(ambiguous["language"].value_counts())

print("\nNumber of different transcript strings:")
print(ambiguous["transcript"].nunique())

print("\nFirst 10 ambiguous records:")
for _, row in ambiguous.head(10).iterrows():
    print("\nSample ID:", row["sample_id"])
    print("Split:", row["split"])
    print("Number of matches:", row["number_of_matches"])
    print("Transcript:", row["transcript"])

ambiguous.to_csv(
    "ambiguous_transcripts_review.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved: ambiguous_transcripts_review.csv")