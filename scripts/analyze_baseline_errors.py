import pandas as pd
import re
import unicodedata
from jiwer import wer, cer

INPUT_FILE = r"D:\EDI_project_data\baseline_results.csv"

OUTPUT_FILE = r"D:\EDI_project_data\baseline_error_analysis.csv"


def normalize_text(text):

    text = unicodedata.normalize("NFC", str(text))
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


print("Loading baseline predictions...")

df = pd.read_csv(INPUT_FILE)

df["normalized_reference"] = df["reference"].apply(normalize_text)

df["normalized_prediction"] = df["prediction"].apply(normalize_text)

df["sample_wer"] = df.apply(
    lambda row: wer(
        row["normalized_reference"],
        row["normalized_prediction"]
    ),
    axis=1
)

df["sample_cer"] = df.apply(
    lambda row: cer(
        row["normalized_reference"],
        row["normalized_prediction"]
    ),
    axis=1
)

for language in ["Hindi", "Marathi"]:

    subset = df[df["language"] == language]

    print("\n" + "=" * 50)
    print(language.upper(), "ERROR ANALYSIS")
    print("=" * 50)

    print("Samples:", len(subset))

    print(
        "Average sample WER:",
        round(subset["sample_wer"].mean() * 100, 2),
        "%"
    )

    print(
        "Average sample CER:",
        round(subset["sample_cer"].mean() * 100, 2),
        "%"
    )

    print("\nTOP 10 HIGH-ERROR SAMPLES")

    top_errors = subset.sort_values(
        "sample_wer",
        ascending=False
    ).head(10)

    for _, row in top_errors.iterrows():

        print("\nOriginal index:", row["original_index"])

        print("WER:", round(row["sample_wer"] * 100, 2), "%")

        print("Reference:", row["reference"])

        print("Prediction:", row["prediction"])

        print("-" * 40)


df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nError analysis saved to:")
print(OUTPUT_FILE)