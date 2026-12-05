import torch
from datasets import load_from_disk
from transformers import WhisperForConditionalGeneration
from peft import LoraConfig, get_peft_model

MODEL_PATH = r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\hindi\whisper-medium-hi_alldata_multigpu"

DATASET_PATH = r"D:\EDI_project_data\IndicWhisper_Processed"

print("Loading processed dataset...")

dataset = load_from_disk(DATASET_PATH)

# Select one Hindi training sample
sample = next(
    item for item in dataset["train"]
    if item["language"].strip().lower() == "hindi"
)

print("Loading Hindi Whisper model...")

model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

model.config.use_cache = False
model.gradient_checkpointing_enable()

config = LoraConfig(
    r=4,
    lora_alpha=8,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none"
)

model = get_peft_model(model, config)
model.to("cpu")
model.train()

print("Preparing real dataset sample...")

input_features = torch.tensor(
    sample["input_features"],
    dtype=torch.float32
).unsqueeze(0)

labels = torch.tensor(
    sample["labels"],
    dtype=torch.long
).unsqueeze(0)

# Replace padding token IDs with -100 for loss calculation
labels[labels == model.config.pad_token_id] = -100

print("Input shape:", input_features.shape)
print("Labels shape:", labels.shape)

print("Running forward pass...")

outputs = model(
    input_features=input_features,
    labels=labels
)

loss = outputs.loss
print("Training loss:", loss.item())

print("Running backward pass...")

loss.backward()

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=1e-4
)

optimizer.step()

print("Real dataset LoRA batch test PASSED!")