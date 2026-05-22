# Image Captioning

A mini project for generating Vietnamese image captions using **DenseNet121** as the encoder and a **Transformer-based Decoder**.

---

## Author

**Pham Ngoc Hao**  
Student ID: **23110146**

Faculty of Mathematics and Computer Science  
University of Science, Vietnam National University Ho Chi Minh City (VNU-HCM)

---

## Project Overview

This project implements an **Image Captioning** system that automatically generates Vietnamese descriptions for input images.

### Model Architecture

```text
Input Image
     ↓
DenseNet121 (Encoder)
     ↓
Visual Features
     ↓
Transformer Decoder
     ↓
Generated Caption
```

### Main Features

- DenseNet121-based image feature extraction
- Transformer Decoder for sequence generation
- Beam Search for inference
- Evaluation using standard captioning metrics:
  - BLEU-1
  - BLEU-4
  - METEOR
  - ROUGE-L
  - CIDEr

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd image-caption-densenet-transformer
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Dataset Preparation

This project uses the **KTVIC dataset**  
(**Knowledge Technology Lab's Vietnamese Image Captioning Dataset**).

Download dataset:

[KTVIC Dataset](https://drive.google.com/drive/folders/16e8cd3AKusPS1H-h55JModiINM0og-ke)

After downloading and extracting, organize the data as follows:

```text
project-home/
│
├── data/
│   └── raw/
│       ├── train_data.json
│       ├── test_data.json
│       │
│       ├── train_images/
│       │   ├── 00000000002.jpg
│       │   └── ...
│       │
│       └── test_images/
│           ├── 00000000001.jpg
│           └── ...
```

---

## Training

The best model checkpoint will be saved to:

```text
./data/output/checkpoints/
```

Training configuration:

| Component | Architecture |
|----------|-------------|
| Encoder | DenseNet121 |
| Decoder | Transformer |
| Framework | TensorFlow |

Run training:

```bash
bash train.sh
```

---

## Evaluation

The model is evaluated using commonly used metrics in Image Captioning and Natural Language Processing:

- BLEU-1
- BLEU-4
- METEOR
- ROUGE-L
- CIDEr

Run evaluation:

```bash
bash eval.sh
```

Example output:

```text
BLEU-1 : 65.3
BLEU-2 : 51.5
BLEU-3 : 39.8
BLEU-4 : 31.5

METEOR : 31.6
ROUGE-L: 42.1
CIDEr  : 77.7
```

---

## Inference

Inference uses **Beam Search** to generate captions.

Generated results will be saved to:

```text
./data/output/caption_images/
```

Run inference:

```bash
bash caption.sh
```

---

## Project Structure

```text
project-home/
│
├── data/
├── src/
│   ├── data/
│   ├── models/
│   ├── caption.py
│   ├── train.py
│   └── eval.py
│
├── train.sh
├── eval.sh
├── caption.sh
├── requirements.txt
└── README.md
```

---

## Future Improvements

- Replace DenseNet121 with ViT / Swin Transformer
- Improve decoding strategy
- Hyperparameter tuning
- Add experiment tracking
- Support multilingual captioning

---

## License

This project is developed for educational and research purposes.