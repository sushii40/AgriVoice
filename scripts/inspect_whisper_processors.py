from transformers import AutoProcessor, AutoConfig

models = {
    "Hindi": r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\hindi\whisper-medium-hi_alldata_multigpu",
    "Marathi": r"C:\Users\Snehal Bandgar\IndicWhisper_Agriculture\models\marathi\whisper-medium-mr_alldata_multigpu"
}

for language, path in models.items():

    print("\n" + "=" * 60)
    print(language, "INDICWHISPER")
    print("=" * 60)

    processor = AutoProcessor.from_pretrained(path)
    config = AutoConfig.from_pretrained(path)

    feature_extractor = processor.feature_extractor

    print("Processor:", type(processor).__name__)
    print("Sampling rate:", feature_extractor.sampling_rate)
    print("Mel feature size:", feature_extractor.feature_size)
    print("Maximum samples:", feature_extractor.n_samples)
    print("Vocabulary size:", config.vocab_size)
    print("Decoder start token:", config.decoder_start_token_id)
    print("Forced decoder IDs:", config.forced_decoder_ids)

print("\nInspection completed!")