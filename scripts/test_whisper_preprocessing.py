from datasets import load_from_disk
from transformers import AutoProcessor
import pandas as pd
import json

DATASET_PATH = "Hindi_Marathi_ASR_Dataset"
MAPPING_FILE = "clean_transcript_mapping.csv"

models = {
    "Hindi": r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\hindi\whisper-medium-hi_alldata_multigpu",
    "Marathi": r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\marathi\whisper-medium-mr_alldata_multigpu"
}

print("Loading dataset...")
dataset = load_from_disk(DATASET_PATH)

mapping = pd.read_csv(MAPPING_FILE)

for language, model_path in models.items():

    print("\n" + "=" * 60)
    print(language, "PREPROCESSING TEST")
    print("=" * 60)

    processor = AutoProcessor.from_pretrained(model_path)

    prefix = "hi_" if language == "Hindi" else "mr_"

    selected = None

    for _, row in mapping.iterrows():
        candidate_ids = json.loads(row["candidate_sample_ids"])

        if any(prefix in sample_id for sample_id in candidate_ids):
            selected = row
            break

    if selected is None:
        raise ValueError(f"No {language} sample found!")

    split = selected["split"]
    index = int(selected["dataset_index"])

    sample = dataset[split][index]
    audio = sample["input_values"]
    transcript = selected["transcript"]

    candidate_ids = json.loads(selected["candidate_sample_ids"])

    print("Split:", split)
    print("Dataset index:", index)
    print("Candidate IDs:", candidate_ids)
    print("Duration:", sample["duration"])
    print("Transcript:", transcript)

    features = processor.feature_extractor(
        audio,
        sampling_rate=16000,
        return_tensors="pt"
    )

    labels = processor.tokenizer(transcript).input_ids

    print("Audio feature shape:", features.input_features.shape)
    print("Label token count:", len(labels))

    for code in ["hindi", "marathi"]:
        prompt = processor.tokenizer.get_decoder_prompt_ids(
            language=code,
            task="transcribe"
        )
        print(code, "prompt:", prompt)

print("\nBoth language-specific tests completed!")