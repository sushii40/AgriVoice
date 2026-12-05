from transformers import AutoProcessor
from datasets import load_from_disk
from collections import Counter

processor = AutoProcessor.from_pretrained(
    "theainerd/Wav2Vec2-large-xlsr-hindi"
)

ds = load_from_disk("Hindi_Marathi_ASR_Dataset")

vocab = processor.tokenizer.get_vocab()

missing_chars = Counter()

for split in ds.keys():
    for row in ds[split]:

        text = processor.tokenizer.decode(
            row["labels"],
            skip_special_tokens=True
        )

        for char in text:
            if char != " " and char not in vocab:
                missing_chars[char] += 1

print("\nUNSUPPORTED CHARACTERS")
print("======================")

if missing_chars:
    for char, count in missing_chars.most_common():
        print(repr(char), ":", count)
else:
    print("No unsupported characters found.")

print("\nAnalysis completed!")