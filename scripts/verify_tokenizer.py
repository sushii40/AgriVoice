from transformers import AutoProcessor
from datasets import load_from_disk
from collections import Counter

MODEL_NAME = "theainerd/Wav2Vec2-large-xlsr-hindi"

print("Loading tokenizer...")
processor = AutoProcessor.from_pretrained(MODEL_NAME)
tokenizer = processor.tokenizer

print("Loading dataset...")
dataset = load_from_disk("Hindi_Marathi_ASR_Dataset")

unk_id = tokenizer.unk_token_id

print("\nTOKENIZER INFORMATION")
print("=====================")
print("Vocabulary size:", len(tokenizer))
print("Unknown token:", tokenizer.unk_token)
print("Unknown token ID:", unk_id)

for split_name in dataset.keys():

    total_tokens = 0
    unknown_tokens = 0
    affected_samples = 0

    for row in dataset[split_name]:
        labels = row["labels"]

        total_tokens += len(labels)
        count = labels.count(unk_id) if unk_id is not None else 0

        unknown_tokens += count

        if count > 0:
            affected_samples += 1

    print(f"\n{split_name.upper()} RESULTS")
    print("Total tokens:", total_tokens)
    print("Unknown tokens:", unknown_tokens)
    print("Samples containing unknown tokens:", affected_samples)

print("\nVERIFICATION COMPLETE")