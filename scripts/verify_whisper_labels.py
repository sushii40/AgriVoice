from transformers import AutoProcessor

models = {
    "Hindi": (
        r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\hindi\whisper-medium-hi_alldata_multigpu",
        "hindi"
    ),
    "Marathi": (
        r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\marathi\whisper-medium-mr_alldata_multigpu",
        "marathi"
    )
}

sample_text = {
    "Hindi": "इस परिवर्तन की जड़ में था सूरज",
    "Marathi": "महाराष्ट्रात प्रथमच कापसाच्या सरळ वाणात प्रयोग करण्यात आला"
}

for language, (path, lang_code) in models.items():

    print("\n" + "=" * 60)
    print(language)
    print("=" * 60)

    processor = AutoProcessor.from_pretrained(path)
    tokenizer = processor.tokenizer

    print("Original tokenizer language:", tokenizer.language)
    print("Original tokenizer task:", tokenizer.task)

    print("\nOriginal tokens:")
    original = tokenizer(sample_text[language]).input_ids
    print(original[:10])

    print("\nSetting language-specific prefix...")
    tokenizer.set_prefix_tokens(
        language=lang_code,
        task="transcribe"
    )

    labels = tokenizer(sample_text[language]).input_ids

    print("Updated tokens:", labels[:10])
    print("Decoded:", tokenizer.decode(labels))
    print("Expected prompt:", tokenizer.get_decoder_prompt_ids(
        language=lang_code,
        task="transcribe"
    ))

print("\nLabel verification completed!")