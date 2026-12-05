from datasets import load_from_disk

DATASET_PATH = r"D:\EDI_project_data\IndicWhisper_Processed"

print("Loading dataset...")
dataset = load_from_disk(DATASET_PATH)

print("\nDataset splits:", dataset.keys())
print("\nTrain columns:", dataset["train"].column_names)

print("\nFirst training sample:")
sample = dataset["train"][0]

for key, value in sample.items():
    if key == "input_features":
        print(key, "shape:", getattr(value, "shape", None))
    elif key == "labels":
        print(key, "length:", len(value))
    else:
        print(key, "=", repr(value)[:200])

if "language" in dataset["train"].column_names:
    print("\nUnique language values:")
    print(set(dataset["train"]["language"]))