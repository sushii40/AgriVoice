from datasets import load_dataset

print("Starting dataset download...")

ds = load_dataset(
    "AditPakhode/Hindi-Marathi_dataset_for_asr_of_male-female"
)

print("\nDataset downloaded successfully!")
print(ds)

# Display first sample
print("\nFirst sample:")
print(ds[list(ds.keys())[0]][0])

# Save dataset locally
ds.save_to_disk("Hindi_Marathi_ASR_Dataset")

print("\nDataset saved successfully!")