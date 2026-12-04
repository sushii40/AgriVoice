# 🌾 AgriVoice
### Bilingual Hindi-Marathi AI Agricultural Voice Assistant

AgriVoice is an AI-powered agricultural voice assistant designed to help farmers access agricultural information through voice interactions in Hindi and Marathi.

## 🎯 Project Objectives

- Develop a bilingual Hindi-Marathi speech recognition system.
- Help farmers interact with AI through voice.
- Recognize agricultural terminology related to crops, diseases, fertilizers, pesticides and irrigation.
- Generate useful agricultural responses.
- Make agricultural information more accessible.

## 🏗️ Proposed System Architecture

```text
Farmer Voice Input
        |
        v
Automatic Speech Recognition (ASR)
        |
        v
Hindi/Marathi Text Recognition
        |
        v
NLP / LLM Processing
        |
        v
Agricultural Response Generation
        |
        v
Text-to-Speech (TTS)
        |
        v
Voice Response to Farmer
```

## 🧠 ASR Development

**Contributor: Snehal Bandgar**

**Role: Person 2 – ASR & Model Adaptation**

### Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Wav2Vec2 XLSR
- PEFT
- LoRA
- Google Colab
- JiWER

### Dataset

Hugging Face Dataset:

`AditPakhode/Hindi-Marathi_dataset_for_asr_of_male-female`

| Dataset Split | Samples |
|---|---:|
| Training | 10,860 |
| Validation | 1,202 |
| Total | 12,062 |

### Model Details

- Architecture: Wav2Vec2ForCTC
- Pretrained model: `theainerd/Wav2Vec2-large-xlsr-hindi`
- Fine-tuning: LoRA
- LoRA rank: 8
- LoRA alpha: 16
- Target modules: q_proj, v_proj
- GPU: NVIDIA Tesla T4

## 📊 Preliminary ASR Evaluation

Results from the initial 20-step pilot training and 100 validation samples.

| Metric | Original Model | Fine-tuned Model |
|---|---:|---:|
| WER | 80.61% | 79.66% |
| CER | 30.55% | 30.38% |

These are preliminary results. Further model adaptation and evaluation are in progress.

## 📂 Project Structure

```text
AgriVoice/
│
├── ASR/
│   ├── notebooks/
│   ├── models/
│   ├── scripts/
│   └── reports/
│
├── docs/
├── results/
├── README.md
├── requirements.txt
└── .gitignore
```

## 🚀 Development Progress

- [x] Dataset loading and exploration
- [x] Pretrained Wav2Vec2 model loading
- [x] LoRA configuration
- [x] Initial pilot training
- [x] Validation testing
- [x] Original vs fine-tuned model comparison
- [ ] Marathi vocabulary improvement
- [ ] Extended bilingual fine-tuning
- [ ] Separate Hindi and Marathi evaluation
- [ ] Agricultural terminology evaluation
- [ ] ASR inference pipeline
- [ ] Complete voice assistant integration

## 🔮 Future Scope

- Improved Hindi-Marathi speech recognition.
- Agricultural-domain vocabulary adaptation.
- Regional accent and dialect support.
- Noise-resistant speech recognition.
- Real-time voice interaction.
- Integration with agricultural knowledge sources.

---

*AgriVoice – Making agricultural assistance accessible through voice and AI.*