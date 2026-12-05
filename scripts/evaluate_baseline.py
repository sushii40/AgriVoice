import os
import gc
import re
import csv
import torch
import unicodedata

from jiwer import wer, cer
from datasets import load_from_disk
from transformers import (
    WhisperForConditionalGeneration,
    AutoProcessor
)

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_PATH = r"D:\EDI_project_data\IndicWhisper_Processed"

OUTPUT_PATH = r"D:\EDI_project_data\baseline_results_v2.csv"

LIMIT_PER_LANGUAGE = 50

MODELS = {
    "Hindi": {
        "path": r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\hindi\whisper-medium-hi_alldata_multigpu",
        "language": "hindi"
    },

    "Marathi": {
        "path": r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\marathi\whisper-medium-mr_alldata_multigpu",
        "language": "marathi"
    }
}


# ==========================================
# TEXT NORMALIZATION
# ==========================================

def normalize_text(text):

    text = unicodedata.normalize("NFC", text)

    text = text.lower()

    text = re.sub(r"[^\w\s]", "", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# LOAD DATASET
# ==========================================

print("Loading validation dataset...")

dataset = load_from_disk(DATASET_PATH)["validation"]

print("Total validation samples:", len(dataset))


all_results = []


# ==========================================
# EVALUATE EACH LANGUAGE
# ==========================================

for language, config in MODELS.items():

    print("\n" + "=" * 55)
    print("EVALUATING:", language.upper())
    print("=" * 55)

    processor = AutoProcessor.from_pretrained(
        config["path"]
    )

    processor.tokenizer.set_prefix_tokens(
        language=config["language"],
        task="transcribe"
    )

    print("Loading model...")

    model = WhisperForConditionalGeneration.from_pretrained(
        config["path"],
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model.to("cpu")
    model.eval()

    samples = [
        row for row in dataset
        if row["language"] == language
    ][:LIMIT_PER_LANGUAGE]

    references = []
    predictions = []

    for number, sample in enumerate(samples, start=1):

        input_features = torch.tensor(
            sample["input_features"],
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.inference_mode():

            predicted_ids = model.generate(
                input_features,
                language=config["language"],
                task="transcribe",
                max_new_tokens=256
            )

        prediction = processor.tokenizer.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]

        reference = sample["transcript"]

        references.append(normalize_text(reference))
        predictions.append(normalize_text(prediction))

        all_results.append({
            "language": language,
            "original_index": sample["original_index"],
            "reference": reference,
            "prediction": prediction
        })

        if number % 10 == 0:

            print(
                f"Processed {number}/{len(samples)} samples"
            )

    # Calculate metrics on the complete language subset.
    language_wer = wer(references, predictions)

    language_cer = cer(references, predictions)

    print("\nRESULTS:", language)

    print("Samples evaluated:", len(samples))

    print(f"WER: {language_wer:.4f} ({language_wer * 100:.2f}%)")

    print(f"CER: {language_cer:.4f} ({language_cer * 100:.2f}%)")

    del model
    del processor

    gc.collect()


# ==========================================
# SAVE PREDICTIONS
# ==========================================

with open(
    OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "language",
            "original_index",
            "reference",
            "prediction"
        ]
    )

    writer.writeheader()

    writer.writerows(all_results)


print("\n" + "=" * 55)
print("BASELINE EVALUATION COMPLETED")
print("=" * 55)

print("Total evaluated:", len(all_results))

print("Results saved to:", OUTPUT_PATH)