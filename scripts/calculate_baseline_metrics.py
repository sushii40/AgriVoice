import pandas as pd
from jiwer import wer, cer

FILE_PATH = r"D:\EDI_project_data\baseline_results.csv"

df = pd.read_csv(FILE_PATH)

print("\nBASELINE EVALUATION RESULTS")
print("=" * 45)

for language in ["Hindi", "Marathi"]:

    data = df[df["language"] == language]

    references = data["reference"].fillna("").tolist()
    predictions = data["prediction"].fillna("").tolist()

    language_wer = wer(references, predictions)
    language_cer = cer(references, predictions)

    print(f"\nLanguage: {language}")
    print(f"Samples: {len(data)}")
    print(f"WER: {language_wer:.4f} ({language_wer * 100:.2f}%)")
    print(f"CER: {language_cer:.4f} ({language_cer * 100:.2f}%)")

print("\nEvaluation completed.")