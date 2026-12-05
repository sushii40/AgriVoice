import torch
import gc
from datasets import load_from_disk
from transformers import (
    WhisperForConditionalGeneration,
    AutoProcessor
)

DATASET_PATH = r"D:\EDI_project_data\IndicWhisper_Processed"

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

print("Loading validation dataset...")

dataset = load_from_disk(DATASET_PATH)["validation"]

print("Validation samples:", len(dataset))

device = "cpu"

for language, config in MODELS.items():

    print("\n" + "=" * 50)
    print(f"TESTING {language.upper()} MODEL")
    print("=" * 50)

    print("Loading processor...")

    processor = AutoProcessor.from_pretrained(
        config["path"]
    )

    processor.tokenizer.set_prefix_tokens(
        language=config["language"],
        task="transcribe"
    )

    print("Loading Whisper model...")

    model = WhisperForConditionalGeneration.from_pretrained(
        config["path"],
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model.to(device)
    model.eval()

    samples = [
        row for row in dataset
        if row["language"] == language
    ][:3]

    for number, sample in enumerate(samples, start=1):

        print(f"\nSample {number}")

        input_features = torch.tensor(
            sample["input_features"],
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.inference_mode():

            predicted_ids = model.generate(
                input_features,
                language=config["language"],
                task="transcribe",
                max_new_tokens=128
            )

        prediction = processor.tokenizer.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]

        print("REFERENCE:")
        print(sample["transcript"])

        print("\nPREDICTION:")
        print(prediction)

    del model
    del processor

    gc.collect()

    print(f"\n{language} testing completed.")

print("\nBASELINE INFERENCE TEST COMPLETED")
