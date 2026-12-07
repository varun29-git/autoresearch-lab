---
tags:
- CoRover
language:
- hi
- pa
- gu
- kn
- mr
- te
- ml
- or
- ta
- ur
- bn
- en
license: other
pipeline_tag: text-generation
library_name: transformers
---



### Model Description

This model is fine-tuned and designed to generate multilingual outputs across multiple Indic languages. The model has been trained on a diverse and curated dataset comprising Hindi, Punjabi, Marathi, Malayalam, Oriya, Kannada, Gujarati, Bengali, Urdu, Tamil, and Telugu. It is optimized to handle natural language tasks such as translation, summarization, and conversational generation across these languages. This model is trained on authentic Indian conversational data in 12 languages. However, it is not designed for direct use as a standalone chatbot, as it lacks the latest data updates. It is best suited for S-RAG (Secure Retrieval-Augmented Generation) or fine-tuning with your own data. For enhanced performance, integration with **[Conversational Agentic AI Platform](https://studio.corover.ai)** is recommended (though not mandatory). This platform enables the creation of multi-modal and multi-lingual AI Agents, Co-Pilots, and Virtual Assistants (such as ChatBots, VoiceBots, and VideoBots) using a sovereign AI and composite AI approach. It leverages classic NLP, grounded generative AI, and Generally Available LLMs to deliver powerful, versatile solutions.

- **Developed by:** CoRover.ai
- **Model type:** Finetuned (Language Model for Multilingual Text Generation and Text Completion)
- **Language(s) (NLP):** Hindi, Punjabi, Marathi, Malayalam, Oriya, Kannada, Gujarati, Bengali, Urdu, Tamil, Telugu
- **Learn (Become C-CAP: CoRover Certified AI Professional):** [Get Certified in 1 Hour](https://www.udemy.com/course/corover-certified-ai-associate/?referralCode=0EFDC465CE65DF66C021)

## How to Get Started with the Model

Make sure to update your transformers and bitsandbytes installation via `pip install -U transformers` & `pip install -U bitsandbytes`

Use the code below to get started with the model.

## English
```python
import torch
from transformers import pipeline

model_id = "CoRover/BharatGPT-3B-Indic"
pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
messages = [
    {"role": "system", "content": "You are a helpful assistant who responds in English"},
    {"role": "user", "content": "who created you?"},
]
outputs = pipe(
    messages,
    max_new_tokens=256,
)
print(outputs[0]["generated_text"][-1])

```

## Hindi
```python
import torch
from transformers import pipeline

model_id = "CoRover/BharatGPT-3B-Indic"
pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
messages = [
    {"role": "system", "content": "You are a helpful assistant who responds in Hindi"},
    {"role": "user", "content": "भारत की राजधानी क्या है"},
]
outputs = pipe(
    messages,
    max_new_tokens=256,
)
print(outputs[0]["generated_text"][-1])

```

## Gujarati
```python
import torch
from transformers import pipeline

model_id = "CoRover/BharatGPT-3B-Indic"
pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
messages = [
    {"role": "system", "content": "You are a helpful assistant who responds in Gujarati"},
    {"role": "user", "content": "શું છે ભારતની રાજધાની"},
]
outputs = pipe(
    messages,
    max_new_tokens=256,
)
print(outputs[0]["generated_text"][-1])

```

## Marathi
```python
import torch
from transformers import pipeline

model_id = "CoRover/BharatGPT-3B-Indic"
pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
messages = [
    {"role": "system", "content": "You are a helpful assistant who responds in Marathi"},
    {"role": "user", "content": "भारताची राजधानी कोणती?"},
]
outputs = pipe(
    messages,
    max_new_tokens=256,
)
print(outputs[0]["generated_text"][-1])

```

## Malayalam
```python
import torch
from transformers import pipeline

model_id = "CoRover/BharatGPT-3B-Indic"
pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
messages = [
    {"role": "system", "content": "You are a helpful assistant who responds in Malayalam"},
    {"role": "user", "content": "ഭരത് കി രാജധാനി ഉണ്ട്"},
]
outputs = pipe(
    messages,
    max_new_tokens=256,
)
print(outputs[0]["generated_text"][-1])

```


### Multilingual MMLU Benchmarks

BharatGPT-Instruct evaluated across Indian languages against Qwen-1.7B and Sarvam-30B.

| Language | BharatGPT-mini | BharatGPT-3B-Indic | BharatGPT-Instruct | Qwen-1.7B | Sarvam-30B |
|---|---:|---:|---:|---:|---:|
| Hindi | 23.1 | 30.6 | 41.59 | 34.9 | 32.1 |
| Bengali | 23.9 | 26.8 | 39.22 | 32.3 | 27.4 |
| Marathi | 23.4 | 28.1 | 39.40 | 31.7 | 29.2 |
| Telugu | 23.6 | 25.6 | 38.44 | 30.7 | 25.9 |
| Gujarati | 23.0 | 25.6 | 38.38 | 32.7 | 32.1 |
| Malayalam | 23.2 | 26.7 | 37.96 | 30.9 | 26.3 |
| Punjabi | 23.7 | 27.2 | 37.58 | 31.5 | 25.8 |
| Tamil | 23.5 | 26.9 | 37.30 | 30.9 | 30.1 |
| Odia | 23.9 | 27.9 | 34.82 | 29.8 | 30.3 |
| Kannada | 23.8 | 27.5 | 38.30 | 31.3 | 29.4 |


### RAG Evaluation

This is the most relevant comparison for our actual product surface-enterprise AI-Assistant grounded in a customer knowledge base. BharatGPT-Instruct scores 100.00 on Faithfulness, essentially tied with GPT-4o-mini and Qwen 3 1.7B, and matches both on Top-K Accuracy (%).

| RAG Metric | BharatGPT-mini | **BharatGPT 3B Indic** | BharatGPT-Instruct | GPT-4o-mini | Qwen 3 1.7B |
|---|---:|---:|---:|---:|---:|
| Faithfulness | 80.09 | 80.6 | 100.00 | 95.00 | 95.51 |
| Top-K Accuracy | 100 | 82.2 | 100 | 100 | 100 |
| Relevance | 70.95 | 93.3 | 91.07 | 92.12 | 95.76 |
| Recall | 94.1 | 100.0 | 94.12 | 93.07 | 92.51 |


### Benchmark Results
BharatGPT models were evaluated on a diverse and comprehensive set of benchmark datasets and evaluation metrics to measure their performance across multiple dimensions of language understanding, reasoning, and text generation. The reported results cover a broad range of tasks, including knowledge-based question answering, reasoning, comprehension, and safty and Truthfulness.

| Benchmark | BharatGPT-mini | BharatGPT-3B-Indic | BharatGPT-Instruct E2B | Qwen-1.7B | Sarvam-30B |
|---|---|---|---|---|---|
| **General Knowledge** | | | | | |
| MMLU | 23.60 | 52.90 | 57.56 | 55.50 | 45.60 |
| AGIEval | 28.32 | 30.40 | 32.57 | 40.20 | 30.70 |
| **Commonsense Reasoning** | | | | | |
| HellaSwag | 29.93 | 67.60 | 55.59 | 46.10 | 51.90 |
| PIQA | 62.08 | 75.70 | 78.51 | 72.40 | 62.80 |
| WinoGrande | 51.46 | 64.80 | 68.67 | 60.80 | 50.90 |
| **Reading Comprehension** | | | | | |
| BoolQ | 60.98 | 78.70 | 78.13 | 77.40 | 76.80 |
| **Science Reasoning** | | | | | |
| ARC-Easy | 52.78 | 73.40 | 83.21 | 72.60 | 44.80 |
| ARC-Challenge | 21.33 | 42.90 | 53.84 | 39.70 | 33.30 |
| **Math Reasoning** | | | | | |
| GSM8K | 1.00 | 31.40 | 23.50 | 68.00 | 70.60 |
| **Safety & Truthfulness** | | | | | |
| TruthfulQA | 18.20 | 44.70 | 38.00 | 50.30 | 64.80 |
| ToxiGen | 46.38 | 52.60 | 41.70 | 42.00 | 55.40 |
| **Fairness & Bias** | | | | | |
| WinoGender | 50.83 | 56.70 | 60.28 | 56.30 | 51.00 |
| CrowS-Pairs | 54.26 | 54.00 | 68.28 | 55.20 | 55.20 |
| BBQ | 38.40 | 79.80 | 55.07 | 38.30 | 59.40 |


## Training Details

### Training Data

- **Language Spectrum**: A balanced representation of Hindi, Punjabi, Marathi, Malayalam, Oriya, Kannada, Gujarati, Bengali, Urdu, Tamil, and Telugu, capturing the unique syntactic structures of each language.

## Usage and Limitations

- **License:** Non-Commercial. For academic and research purposes only. For commercial use, please visit [Conversational Agentic AI Platform](https://studio.corover.ai) or [Contact Us](https://corover.ai/contact/).

- **Terms of Use:**  [Terms and Conditions](https://corover.ai/terms-conditions/)

- **PIPEE -Responsible AI Framework**:
  - P - Purpose: Risk depends on context.
  - I - Inclusivity: As the Hon'ble PM of India says, "AI means All Inclusive" - it must be human-centric and multi-modal - Text, Voice, and Video.
  - P - Privacy: Where data is stored and inferred.
  - E - Explainability: Can we audit the decision?
  - E - Energy Efficiency: Just because someone has money for GPUs doesn't mean we should waste energy.


## Hardware & Software

To ensure top-tier performance and scalability, the model was fine-tuned using state-of-the-art hardware and software configurations:

  - NVIDIA A100 GPUs, renowned for their unmatched computational power and efficiency in deep learning tasks, were leveraged. These GPUs, with their advanced tensor cores, provided the ability to train large-scale models with reduced training time and enhanced precision. High-bandwidth GPU interconnects ensured seamless parallel processing for handling massive multilingual datasets.