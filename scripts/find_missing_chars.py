from transformers import AutoProcessor
from datasets import load_from_disk
from collections import Counter

MODEL_NAME = "theainerd/Wav2Vec2-large-xlsr-hindi"

processor = AutoProcessor.from_pretrained(MODEL_NAME)
tokenizer = processor.tokenizer

dataset = load_from_disk("Hindi_Marathi_ASR_Dataset")

missing = Counter()

for split in dataset.keys():
    for row in dataset[split]:

        labels = row["labels"]

        for token_id in labels:
            if token_id == tokenizer.unk_token_id:
                missing[token_id] += 1

print("\nUNKNOWN TOKEN COUNT:", sum(missing.values()))

print("\nUNKNOWN TOKEN EXAMPLES:")
for split in dataset.keys():
    count = 0

    for row in dataset[split]:
        if tokenizer.unk_token_id in row["labels"]:
            print(tokenizer.decode(row["labels"], skip_special_tokens=False))
            count += 1

        if count == 10:
            break