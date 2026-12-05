from datasets import load_from_disk
import numpy as np

PATH = r"D:\EDI_project_data\IndicWhisper_Processed"

print("Loading processed dataset...")

dataset = load_from_disk(PATH)

print("\nDATASET INFORMATION")
print(dataset)

for split in ["train", "validation"]:

    data = dataset[split]

    print(f"\n{split.upper()}")

    print("Total samples:", len(data))

    print(
        "Hindi samples:",
        data["language"].count("Hindi")
    )

    print(
        "Marathi samples:",
        data["language"].count("Marathi")
    )

    sample = data[0]

    features = np.array(sample["input_features"])

    print("Feature shape:", features.shape)
    print("Feature dtype:", features.dtype)

    print("Transcript:", sample["transcript"])

    print("Label count:", len(sample["labels"]))

    print("Original index:", sample["original_index"])

    print("Duration:", sample["duration"])

    print(
        "Feature contains NaN:",
        np.isnan(features).any()
    )

    print(
        "Feature contains infinity:",
        np.isinf(features).any()
    )

print("\nDATASET VERIFICATION COMPLETE")