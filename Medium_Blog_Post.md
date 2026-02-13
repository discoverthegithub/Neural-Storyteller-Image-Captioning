# Neural Storyteller: Teaching Machines to Describe What They See

**A deep dive into how we built an image captioning system using ResNet-50 and LSTM — trained on 31,000+ real-world images and deployed as a live web app.**

*By Muhammad Ahmad (22F-3333) & Muhammad Tayyab (22F-3419) — BCS-8C, FAST National University*

---

## Introduction

> "A picture is worth a thousand words — but what if a machine could write those words for you?"

Imagine uploading a photo and having a computer describe it in plain English: *"A dog is running across a grassy field."* That's exactly what **image captioning** does — and in this blog, we'll show you how we built one from scratch.

As part of our **Generative AI** course at FAST National University, we developed **Neural Storyteller** — an end-to-end deep learning system that looks at an image and generates a natural language caption describing it. We trained it on over 31,000 real-world photos, evaluated it against standard benchmarks, and wrapped it all up in an interactive web app.

Here's the full story of how we did it — the architecture decisions, the challenges, and the results.

---

## The Problem: Why Is Image Captioning Hard?

At first glance, describing an image sounds simple. Humans do it effortlessly. But for a machine, this task sits at the intersection of two massive AI challenges:

1. **Computer Vision** — The model needs to *see* and understand what's in the image: objects, their attributes, spatial relationships, and actions.
2. **Natural Language Processing** — It then needs to *express* that understanding as a grammatically correct, coherent sentence.

Neither task is easy on its own. Combining them is where things get really interesting.

For example, given a photo of a beach scene, the model needs to:
- Detect the **dog**, the **sand**, and the **ocean**
- Understand the dog is **running** (not standing)
- Generate: *"A brown dog is running along the sandy beach near the ocean."*

This requires both **perception** and **language generation** — working together.

---

## Our Dataset: Flickr30k

We used the **Flickr30k** dataset, a well-known benchmark in the image captioning community:

| Property | Details |
|---|---|
| Total Images | 31,783 |
| Captions per Image | 5 (human-written) |
| Total Captions | ~158,000 |
| Source | Real-world photos from Flickr |

Having 5 captions per image is a big deal — it teaches the model that the *same* image can be described in multiple valid ways. For instance, a picture of a man cooking might be described as:

- *"A chef prepares a meal in a kitchen."*
- *"A man wearing an apron is cooking food."*
- *"Someone is stirring a pot on the stove."*

This diversity helps the model learn flexible, varied language.

### Preprocessing the Captions

Raw text can't be fed directly into a neural network. We needed to convert captions into numbers:

**Step 1 — Tokenization:** Split each caption into individual words.

**Step 2 — Vocabulary Building:** We counted word frequencies across all captions and kept only words appearing **5 or more times**. Rare words were replaced with a special `<unk>` (unknown) token. This gave us a manageable vocabulary size without losing too much meaning.

**Step 3 — Special Tokens:** We added four special tokens:
- `<start>` — signals the beginning of a caption
- `<end>` — signals the end
- `<pad>` — pads shorter captions to a uniform length
- `<unk>` — replaces rare words

**Step 4 — Numericalization:** Each word was mapped to a unique integer index, creating sequences of numbers the model can process.

---

## Model Architecture: Encoder-Decoder

Our system follows the classic **Encoder-Decoder** paradigm — a two-part architecture where one component *understands* the image and the other *generates* the caption.

### The Encoder: ResNet-50 (Seeing the Image)

The encoder's job is to look at a raw image and compress it into a dense numerical representation — a **feature vector** that captures what's in the image.

We used **ResNet-50**, a powerful convolutional neural network pre-trained on ImageNet (1.2 million images, 1,000 categories). Instead of training a vision model from scratch, we leveraged ResNet's already-learned ability to recognize objects, textures, and patterns. This is called **transfer learning**.

Here's what we did:

```
Raw Image (224×224) → ResNet-50 (pre-trained, frozen) → 2048-dim features → Linear Layer → 512-dim vector
```

- The original ResNet-50 outputs a **2048-dimensional** feature vector
- We added a **linear projection layer** (2048 → 512) followed by **ReLU** activation to compress the features
- We **froze** all ResNet-50 weights — only the projection layer was trained

This means our encoder extracts rich visual features without needing millions of labeled images or days of training.

### The Decoder: LSTM (Writing the Caption)

The decoder receives the image features and generates a caption **one word at a time**, using a Long Short-Term Memory (LSTM) network:

```
Image Features (512-dim) → Initialize LSTM Hidden State
                            ↓
<start> token → Embedding(256) → LSTM(256, 512) → Linear(512, vocab_size) → "A"
"A"           → Embedding(256) → LSTM(256, 512) → Linear(512, vocab_size) → "dog"
"dog"         → Embedding(256) → LSTM(256, 512) → Linear(512, vocab_size) → "is"
...continues until <end> token is generated
```

Each word gets converted into a **256-dimensional embedding**, fed into the LSTM along with the previous hidden state, and the LSTM's output is projected onto the full vocabulary to predict the next word.

The key insight: the **image features initialize the LSTM's memory**, so every word the decoder generates is conditioned on what the encoder saw in the image.

### Architecture at a Glance

| Component | Architecture | Trainable Parameters |
|---|---|---|
| Encoder | ResNet-50 (frozen) → Linear(2048, 512) → ReLU | ~1.05M |
| Decoder | Embedding(vocab, 256) → LSTM(256, 512) → Linear(512, vocab) | ~7.52M |
| **Total** | **Seq2Seq (Encoder + Decoder)** | **~8.57M** |

---

## Training: How We Taught the Model

### Pre-Extracting Features (A Smart Shortcut)

Passing every image through ResNet-50 during every training epoch would be extremely slow. Instead, we **pre-extracted** all 31,783 image features once and saved them to disk. During training, the model only needed to load these cached feature vectors — no CNN computation required. This made each epoch significantly faster.

### Training Setup

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss (ignoring `<pad>` tokens) |
| Batch Size | 64 |
| Epochs | 15 |
| Early Stopping | Patience of 5 epochs |
| Embedding Dimension | 256 |
| LSTM Hidden Size | 512 |
| Data Split | 80% train / 10% validation / 10% test |

We trained on **Kaggle** using GPU acceleration. We implemented **early stopping** — if the validation loss didn't improve for 5 consecutive epochs, training stopped automatically. This prevents the model from memorizing the training data (overfitting) while still learning useful patterns.

Our **best validation loss: 3.0251**.

---

## Generating Captions: Greedy vs. Beam Search

Once the model is trained, how do we actually generate captions? We implemented two strategies:

### Greedy Search — Fast but Simplistic

At each time step, greedy search picks the **single most probable word** and moves on:

```
Step 1: P("A") = 0.35, P("The") = 0.30, P("Two") = 0.20 → Pick "A"
Step 2: P("dog") = 0.40, P("man") = 0.25, P("cat") = 0.15 → Pick "dog"
...and so on
```

- ✅ **Fast** — only one path to explore
- ❌ **Short-sighted** — a locally optimal choice at one step may lead to a worse overall caption

### Beam Search — Smarter, More Thorough

Beam search keeps track of the **top-k** most promising partial captions at each step (we used k=3):

```
Step 1 Beams: ["A" (0.35), "The" (0.30), "Two" (0.20)]
Step 2 Beams: ["A dog" (0.14), "A man" (0.09), "The dog" (0.12)]
...continues, always keeping the top 3 candidates
```

- ✅ **Better captions** — considers multiple possibilities before committing
- ❌ **Slower** — 3× more computation (with beam width 3)

The tradeoff is worth it, as our results below show.

---

## Results: How Well Does It Work?

We evaluated on the held-out test set using standard captioning metrics:

| Metric | Greedy Search | Beam Search (k=3) | Improvement |
|---|:---:|:---:|:---:|
| **BLEU-4** | 0.1493 | **0.1648** | +10.4% |
| **Precision** | 0.5608 | **0.5859** | +4.5% |
| **Recall** | 0.1578 | 0.1546 | — |
| **F1-Score** | 0.2463 | 0.2446 | — |

### What Do These Numbers Mean?

- **BLEU-4** measures how much the generated caption overlaps with the human-written references (using 4-word phrases). A score of 0.1648 is solid for a model trained from scratch on Flickr30k — state-of-the-art attention-based models typically score around 0.20–0.30 on this dataset.
- **Precision of 58.6%** means that when our model generates a word, it's correct about 59% of the time.
- **Beam Search clearly wins on BLEU-4** (+10.4% improvement), confirming that exploring multiple caption paths leads to better results.

---

## The Web App: Making It Interactive

A model sitting in a Jupyter notebook isn't very useful to anyone. So we built a **Streamlit web application** that lets anyone upload an image and get a caption in real-time.

### Features

- **Drag-and-drop image upload** — supports JPG, JPEG, PNG, BMP, and WebP
- **Choose your decoding method** — Greedy Search, Beam Search, or compare both side-by-side
- **Adjustable parameters** — set beam width (2–10) and maximum caption length (10–40 words)
- **Clean, responsive UI** — custom CSS styling for a polished experience

### How It Works Under the Hood

```
User uploads image
        ↓
Image is resized to 224×224
        ↓
ResNet-50 extracts a 2048-dim feature vector
        ↓
Linear projection compresses it to 512-dim
        ↓
LSTM decoder generates caption word by word
        ↓
Caption displayed on screen
```

The entire pipeline runs in seconds — upload a photo and get your caption almost instantly.

---

## Lessons Learned

### What Worked Well

- **Transfer learning is powerful.** Using pre-trained ResNet-50 features meant we didn't need to train a vision model from scratch. The features it extracts are already highly descriptive.
- **Beam search is worth the extra computation.** A 10.4% BLEU-4 improvement for just 3× more decoding cost is a great tradeoff.
- **Pre-extracting features saves enormous time.** Caching CNN features to disk made training iterations much faster and let us experiment more freely.
- **Streamlit makes demos easy.** Going from a trained model to a live web app took surprisingly little effort.

### Challenges We Faced

- **Vocabulary threshold matters.** Setting the minimum word frequency too high loses meaningful rare words; too low creates a bloated vocabulary with noise. We found 5 to be a good balance.
- **Generic captions.** Our model sometimes defaults to safe, generic descriptions like *"a man in a black shirt"* instead of capturing more specific details. This is a known limitation of models without attention mechanisms.
- **Large model files.** The trained checkpoint needed **Git LFS** for version control — standard Git can't handle files that large.
- **GPU requirement.** Training this model on CPU would take an impractical amount of time. We relied on Kaggle's free GPU resources.

---

## What's Next? Future Improvements

If we were to take this project further, here's what we'd explore:

1. **Attention Mechanisms** — Let the decoder *focus* on specific regions of the image when generating each word (e.g., look at the dog when saying "dog"). This is the single biggest improvement we could make.
2. **Transformer-based Decoder** — Replace the LSTM with a Transformer architecture for better handling of long-range dependencies and parallelized training.
3. **Larger Datasets** — Train on MS COCO (330K+ images, 2.5M captions) for better generalization and diversity.
4. **Fine-tuning the CNN** — Unfreeze some of ResNet-50's deeper layers and train them end-to-end with the decoder for task-specific visual features.

---

## Try It Yourself

Want to run Neural Storyteller on your own machine? Here's how:

```bash
# Clone the repository
git lfs install
git clone https://github.com/Ahmad-211/Neural-Storyteller-Image-Captioning-with-Seq2Seq.git
cd Neural-Storyteller-Image-Captioning-with-Seq2Seq

# Install dependencies
pip install -r requirements.txt

# Run the web app
streamlit run app.py
```

The app will open at `http://localhost:8501`. Upload any image and watch the model generate a caption for it.

> **Note:** The model file (`best_model.pth`) is stored via Git LFS. Make sure you have Git LFS installed before cloning, or the model file won't download correctly.

---

## Tech Stack

| Technology | Role |
|---|---|
| PyTorch | Deep learning framework for model training and inference |
| ResNet-50 | Pre-trained CNN for visual feature extraction |
| LSTM | Recurrent decoder for sequential caption generation |
| Flickr30k | Training and evaluation dataset |
| Streamlit | Interactive web application framework |
| Kaggle | Cloud GPU for model training |
| Git LFS | Large file storage for the model checkpoint |

---

## Wrapping Up

Building Neural Storyteller taught us that bridging vision and language is both challenging and rewarding. The encoder-decoder framework, combined with transfer learning and thoughtful decoding strategies, can produce surprisingly coherent image descriptions — even with a relatively modest model.

If you found this interesting, check out our [GitHub repository](https://github.com/Ahmad-211/Neural-Storyteller-Image-Captioning-with-Seq2Seq), give it a ⭐, and feel free to reach out with questions or ideas!

---

*Thanks for reading! If you enjoyed this, drop a 👏 on Medium and follow us for more deep learning content.*

**Tags:** `#DeepLearning` `#ImageCaptioning` `#ComputerVision` `#NLP` `#PyTorch` `#LSTM` `#ResNet` `#GenerativeAI` `#Streamlit` `#MachineLearning`
