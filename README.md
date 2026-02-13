# 🧠 Neural Storyteller — Image Captioning with Deep Learning

> **Teaching machines to describe what they see** — An end-to-end image captioning system powered by ResNet-50 and LSTM, trained on 31,000+ real-world images.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🌟 Overview

**Neural Storyteller** is a deep learning project that generates natural language captions for images. Upload any image, and the model will describe what it sees — just like a human would.

```
📸 Input: An image of a dog running on a beach
📝 Output: "A brown dog is running along the sandy beach near the ocean."
```

This project was built as part of the **Generative AI** course at **FAST National University** by Muhammad Ahmad (22F-3333) & Muhammad Tayyab (22F-3419).

---

## ✨ Key Features

- 🔍 **Encoder-Decoder Architecture** — ResNet-50 (CNN) for vision + LSTM (RNN) for language generation
- 🎯 **Dual Decoding Strategies** — Greedy Search (fast) and Beam Search (higher quality)
- 🌐 **Interactive Web App** — Upload images via a polished Streamlit interface
- 📊 **Quantitative Evaluation** — Benchmarked with BLEU-4, Precision, Recall, and F1-Score
- ⚡ **Pre-extracted Features** — Cached ResNet-50 features for lightning-fast training

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    NEURAL STORYTELLER                        │
├──────────────────────┬──────────────────────────────────────┤
│      ENCODER         │              DECODER                  │
│                      │                                       │
│  Image (224×224)     │  Image Features (512-dim)             │
│       ↓              │       ↓                               │
│  ResNet-50 (frozen)  │  Initialize LSTM Hidden State         │
│       ↓              │       ↓                               │
│  2048-dim features   │  <start> → Embedding(256)             │
│       ↓              │       ↓                               │
│  Linear(2048→512)    │  LSTM(256, 512)                       │
│       ↓              │       ↓                               │
│  ReLU activation     │  Linear(512, vocab_size)              │
│       ↓              │       ↓                               │
│  512-dim vector ─────→  Generate words until <end>           │
└──────────────────────┴──────────────────────────────────────┘
```

| Component | Details | Parameters |
|-----------|---------|------------|
| **Encoder** | ResNet-50 (frozen) → Linear(2048, 512) → ReLU | ~1.05M |
| **Decoder** | Embedding(vocab, 256) → LSTM(256, 512) → Linear(512, vocab) | ~7.52M |
| **Total** | Seq2Seq (Encoder + Decoder) | **~8.57M** |

---

## 📊 Results

Evaluated on a held-out test set from Flickr30k:

| Metric | Greedy Search | Beam Search (k=3) | Improvement |
|--------|:---:|:---:|:---:|
| **BLEU-4** | 0.1493 | **0.1648** | ✅ +10.4% |
| **Precision** | 0.5608 | **0.5859** | ✅ +4.5% |
| **Recall** | 0.1578 | 0.1546 | — |
| **F1-Score** | 0.2463 | 0.2446 | — |

> 💡 Beam Search outperforms Greedy Search by **10.4%** on BLEU-4, confirming that exploring multiple caption paths leads to better results.

---

## 📂 Project Structure

```
Neural-Storyteller-Image-Captioning/
├── 📓 Assignment1_Generative_AI_22F-3333_22F-3419.ipynb   # Training notebook (Kaggle)
├── 🚀 app.py                                              # Streamlit web application
├── 📁 model/
│   └── 🧠 best_model.pth                                  # Trained model checkpoint (~103MB, Git LFS)
├── 📝 Medium_Blog_Post.md                                 # Detailed blog post write-up
├── 📋 requirements.txt                                    # Python dependencies
└── 📖 README.md                                           # You are here!
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- [Git LFS](https://git-lfs.com/) (required for downloading the model file)

### Installation

```bash
# 1. Install Git LFS (if not already installed)
git lfs install

# 2. Clone the repository
git clone https://github.com/discoverthegithub/Neural-Storyteller-Image-Captioning.git
cd Neural-Storyteller-Image-Captioning

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
```

The app will open at `http://localhost:8501` — upload any image and watch the model generate a caption! 🎉

---

## 🖥️ Web App Features

The Streamlit app provides a polished, interactive interface:

- **📤 Drag-and-drop image upload** — Supports JPG, JPEG, PNG, BMP, and WebP
- **🔀 Choose decoding method** — Greedy Search, Beam Search, or compare both side-by-side
- **⚙️ Adjustable parameters** — Set beam width (2–10) and max caption length (10–40 words)
- **🎨 Clean, responsive UI** — Custom CSS styling for a polished experience

---

## 📚 Dataset

We used the **Flickr30k** dataset:

| Property | Details |
|----------|---------|
| Total Images | 31,783 |
| Captions per Image | 5 (human-written) |
| Total Captions | ~158,000 |
| Source | Real-world photos from Flickr |

---

## ⚙️ Training Details

| Setting | Value |
|---------|-------|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss (ignoring `<pad>` tokens) |
| Batch Size | 64 |
| Epochs | 15 (early stopping, patience=5) |
| Embedding Dimension | 256 |
| LSTM Hidden Size | 512 |
| Data Split | 80% train / 10% val / 10% test |
| Best Validation Loss | **3.0251** |
| Training Platform | Kaggle (GPU) |

---

## 🛠️ Tech Stack

| Technology | Role |
|------------|------|
| **PyTorch** | Deep learning framework |
| **ResNet-50** | Pre-trained CNN for feature extraction |
| **LSTM** | Recurrent decoder for caption generation |
| **Flickr30k** | Training & evaluation dataset |
| **Streamlit** | Interactive web application |
| **Kaggle** | Cloud GPU for training |
| **Git LFS** | Large file storage for model checkpoint |

---

## 🔮 Future Improvements

- **Attention Mechanisms** — Let the decoder focus on specific image regions per word
- **Transformer Decoder** — Replace LSTM for better long-range dependencies
- **Larger Datasets** — Train on MS COCO (330K+ images) for better generalization
- **CNN Fine-tuning** — Unfreeze ResNet-50 layers for task-specific features

---

## 📝 Blog Post

Read our detailed blog post about the project: [Neural Storyteller: Teaching Machines to Describe What They See](Medium_Blog_Post.md)

---

## 👥 Authors

| Name | Roll Number |
|------|------------|
| **Muhammad Ahmad** | 22F-3333 |
| **Muhammad Tayyab** | 22F-3419 |

**Course:** Generative AI — BCS-8C, FAST National University

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  ⭐ If you found this project useful, please give it a star! ⭐
</p>
