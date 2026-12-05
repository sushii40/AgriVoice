import torch
from transformers import WhisperForConditionalGeneration
from peft import LoraConfig, get_peft_model

MODEL_PATH = r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\hindi\whisper-medium-hi_alldata_multigpu"

print("Loading Hindi Whisper model...")

model = WhisperForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

model.config.use_cache = False
model.gradient_checkpointing_enable()

print("Applying LoRA...")

config = LoraConfig(
    r=4,
    lora_alpha=8,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none"
)

model = get_peft_model(model, config)
model.print_trainable_parameters()

print("Preparing a small synthetic training batch...")

device = torch.device("cpu")
model.to(device)
model.train()

input_features = torch.randn(1, 80, 3000, device=device)

decoder_input_ids = torch.tensor(
    [[50258, 50276, 50359, 50363, 1000, 2000]],
    dtype=torch.long,
    device=device
)

labels = decoder_input_ids.clone()

print("Running forward pass...")

outputs = model(
    input_features=input_features,
    decoder_input_ids=decoder_input_ids,
    labels=labels
)

loss = outputs.loss

print("Loss:", loss.item())

print("Running backward pass...")

loss.backward()

print("Backward pass successful!")

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=1e-4
)

optimizer.step()

print("Optimizer step successful!")
print("LORA FEASIBILITY TEST PASSED")