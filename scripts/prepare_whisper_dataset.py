import os
import json
import shutil
import numpy as np
import pandas as pd

from datasets import load_from_disk
from transformers import AutoProcessor


# ==========================================
# PATHS
# ==========================================

SOURCE_DATASET = r"D:\EDI_project_data\Hindi_Marathi_ASR_Dataset"

MAPPING_FILE = r"C:\Users\Snehal Bandgar\EDI_project\clean_transcript_mapping.csv"

OUTPUT_DIR = r"D:\EDI_project_data\IndicWhisper_Processed"

TEMP_DIR = r"D:\EDI_project_data\whisper_preprocessing_cache"


# ==========================================
# MODEL PATHS
# ==========================================

MODELS = {
    "Hindi": r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\hindi\whisper-medium-hi_alldata_multigpu",

    "Marathi": r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\marathi\whisper-medium-mr_alldata_multigpu"
}


LANGUAGE_PREFIXES = {
    "hi_": "Hindi",
    "mr_": "Marathi"
}


# ==========================================
# LANGUAGE DETECTION
# ==========================================

def detect_language(candidate_ids):

    ids = json.loads(candidate_ids)

    languages = set()

    for sample_id in ids:

        for prefix, language in LANGUAGE_PREFIXES.items():

            if prefix in sample_id:
                languages.add(language)

    if len(languages) != 1:

        raise ValueError(
            f"Cannot determine unique language: {ids}"
        )

    return languages.pop()


# ==========================================
# INITIAL SETUP
# ==========================================

print("========================================")
print("INDICWHISPER DATASET PREPROCESSING")
print("========================================")

if os.path.exists(OUTPUT_DIR):

    raise FileExistsError(
        f"Output folder already exists: {OUTPUT_DIR}. "
        "Rename or move it before running again."
    )

if os.path.exists(TEMP_DIR):
    shutil.rmtree(TEMP_DIR)

os.makedirs(TEMP_DIR, exist_ok=True)


print("\nLoading source dataset...")

source = load_from_disk(SOURCE_DATASET)

print(source)


print("\nLoading transcript mapping...")

mapping = pd.read_csv(MAPPING_FILE)

mapping["language"] = mapping[
    "candidate_sample_ids"
].apply(detect_language)


# ==========================================
# LOAD PROCESSORS
# ==========================================

processors = {}

for language, model_path in MODELS.items():

    print(f"\nLoading {language} processor...")

    processors[language] = AutoProcessor.from_pretrained(
        model_path
    )


# ==========================================
# BATCH PREPROCESSING FUNCTION
# ==========================================

def preprocess_batch(batch):

    features_list = []
    labels_list = []

    for i in range(len(batch["input_values"])):

        audio = batch["input_values"][i]

        transcript = batch["transcript"][i]

        language = batch["language"][i]

        processor = processors[language]

        # Set language-specific Whisper tokens.
        processor.tokenizer.set_prefix_tokens(
            language=(
                "hindi"
                if language == "Hindi"
                else "marathi"
            ),
            task="transcribe"
        )

        # Convert audio into Whisper log-Mel features.
        audio_features = processor.feature_extractor(
            audio,
            sampling_rate=16000,
            return_tensors="np"
        ).input_features[0]

        features_list.append(
            np.asarray(
                audio_features,
                dtype=np.float32
            ).tolist()
        )

        # Convert transcript into Whisper token IDs.
        labels = processor.tokenizer(
            transcript
        ).input_ids

        labels_list.append(labels)

    return {
        "input_features": features_list,
        "labels": labels_list,
        "language": batch["language"],
        "transcript": batch["transcript"],
        "original_index": batch["original_index"],
        "duration": batch["duration"]
    }


# ==========================================
# PROCESS TRAIN AND VALIDATION
# ==========================================

processed_splits = {}

for split in ["train", "validation"]:

    print("\n========================================")
    print(f"PROCESSING {split.upper()}")
    print("========================================")

    split_mapping = (
        mapping[mapping["split"] == split]
        .sort_values("dataset_index")
    )

    dataset_split = source[split]

    if len(split_mapping) != len(dataset_split):

        raise ValueError(
            f"Mapping count mismatch in {split}"
        )

    indices = split_mapping[
        "dataset_index"
    ].astype(int).tolist()

    if indices != list(range(len(dataset_split))):

        raise ValueError(
            f"Dataset index mismatch in {split}"
        )

    # Attach the verified transcript information.
    dataset_split = dataset_split.add_column(
        "transcript",
        split_mapping["transcript"].astype(str).tolist()
    )

    dataset_split = dataset_split.add_column(
        "language",
        split_mapping["language"].tolist()
    )

    dataset_split = dataset_split.add_column(
        "original_index",
        indices
    )

    print("Samples:", len(dataset_split))
    print("Batch size: 4")

    # Process only four samples per batch.
    processed = dataset_split.map(
        preprocess_batch,
        batched=True,
        batch_size=4,
        writer_batch_size=4,
        remove_columns=dataset_split.column_names,
        load_from_cache_file=False,
        cache_file_name=os.path.join(
            TEMP_DIR,
            f"{split}_processed.arrow"
        ),
        desc=f"Processing {split}"
    )

    processed_splits[split] = processed

    print(f"\nCompleted {split}: {len(processed)} samples")


# ==========================================
# SAVE PROCESSED DATASET
# ==========================================

print("\n========================================")
print("SAVING PROCESSED DATASET")
print("========================================")

from datasets import DatasetDict

processed_dataset = DatasetDict(processed_splits)

processed_dataset.save_to_disk(
    OUTPUT_DIR,
    max_shard_size="500MB"
)


# ==========================================
# FINAL VERIFICATION
# ==========================================

print("\n========================================")
print("PREPROCESSING COMPLETE")
print("========================================")

print(processed_dataset)

print("\nTrain samples:", len(processed_dataset["train"]))

print(
    "Validation samples:",
    len(processed_dataset["validation"])
)

print(
    "\nFeature shape:",
    np.array(
        processed_dataset["train"][0]["input_features"]
    ).shape
)

print("\nSaved successfully at:")
print(OUTPUT_DIR)