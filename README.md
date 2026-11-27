# Teaching Machines to See: Deep Learning & CNNs from Scratch

**WiDS 6.0 Mentorship Project | Computer Vision & Deep Learning**  
**Mentor:** Vatsal Shah (Environmental Science and Engineering, IIT Bombay)

---

## Project Overview

How does a computer look at a grid of raw numbers and recognize a cat, a car, or an airplane—and what happens when the human labels teaching it are wrong?

Designed specifically for beginners stepping into **Computer Vision** and **Deep Learning**, this 4-week guided project takes you from zero deep learning knowledge to building, training, and debugging modern Convolutional Neural Networks (**CNNs**) and **ResNet-18** in **PyTorch**. Beyond standard classification, you will explore **Data-Centric AI**: observing how neural networks initially learn true visual patterns before memorizing noisy human annotations on **CIFAR-10N**, and building an automated pipeline to detect and filter corrupted labels without peeking at clean ground-truth labels.

---

## Prerequisites & Weekly Commitment

* **Prerequisites:** Only basic Python familiarity (variables, loops, lists, functions). **No prior Computer Vision, Deep Learning, PyTorch, or NumPy experience is required**—everything will be taught from scratch using free Google Colab T4 GPUs.
* **Mentee Time Commitment:** **6.5 – 7.5 hours/week** (~2–3 hours of curated video lectures + ~4–5 hours of hands-on coding and GPU experiments).

---

## Repository Structure

```text
wids-teaching-machines-to-see/
├── README.md                          # Complete 4-week syllabus, video links, timeline & deliverables
├── week-1-foundations/
│   └── 01_cifar10_setup.ipynb         # Starter Colab notebook (PyTorch tensors + image grid)
├── week-2-cnn-basics/
│   └── 02_baseline_cnn.ipynb          # Clean CIFAR-10 CNN template
├── week-3-resnet-noise/
│   └── 03_resnet_cifar10n.ipynb       # CIFAR-10N loader + epoch-wise prediction logger
└── week-4-pruning-retrain/
    └── 04_disagreement_filter.ipynb   # Disagreement scoring + AUROC + fresh retraining skeleton
```

---

## 4-Week Curriculum & Curated Video Roadmap

### Week 1: Foundations of Computer Vision, Neural Networks & Backpropagation
* **Time Commitment:** ~6.5 hours (3.0 hrs videos + 3.5 hrs hands-on coding)
* **Video Lectures:**
  1. **Stanford CS231n (Spring 2025) — Lecture 1: Introduction to Computer Vision** (~1 hr 15 min)  
     https://www.youtube.com/watch?v=2fq9wYslV0A
  2. **3Blue1Brown — Neural Networks & Gradient Descent (Chapters 1–3)** (~55 min)  
     https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi
  3. **Andrej Karpathy — The Spelled-Out Intro to Neural Networks & Backpropagation (Micrograd)** *(First 55 mins)*  
     https://www.youtube.com/watch?v=VMj-3S1tku0
* **Hands-On Lab (`week-1-foundations/01_cifar10_setup.ipynb`):**
  * Configure Google Colab with a free T4 GPU.
  * Understand image tensor dimensions (`[Batch, Channels, Height, Width]`).
  * Load CIFAR-10 in PyTorch and plot an $8 \times 8$ grid of sample images with class labels.

---

### Week 2: Convolutional Neural Networks (CNNs) & Training Dynamics
* **Time Commitment:** ~7.0 hours (2.5 hrs videos + 4.5 hrs coding & training)
* **Video Lectures:**
  1. **Brandon Rohrer — How Convolutional Neural Networks Work** (~26 min)  
     https://www.youtube.com/watch?v=FmpDIaiMIeA
  2. **Stanford CS231n — Lecture 5: Convolutional Neural Networks (CNNs)** (~1 hr 15 min)  
     https://www.youtube.com/watch?v=bNb2fEVKeEo
  3. **Patrick Loeber — PyTorch Tutorial 14: CNN on CIFAR-10** (~25 min)  
     https://www.youtube.com/watch?v=pDdP0TFzsoQ
  4. **Shreyas — CIFAR-10 Image Classification with CNN** *(Reference walkthrough for normalization & curve plotting)*  
     https://www.youtube.com/watch?v=OgriaU-OXdI
* **Hands-On Lab (`week-2-cnn-basics/02_baseline_cnn.ipynb`):**
  * Build a custom `nn.Module` CNN from scratch in PyTorch.
  * Train on clean CIFAR-10, experiment with Batch Normalization and Dropout, and diagnose underfitting vs. overfitting from loss/accuracy curves.

---

### Week 3: Deep CNN Architectures (ResNet-18) & The Memorization Phenomenon
* **Time Commitment:** ~7.0 hours (2.0 hrs videos/paper + 5.0 hrs ResNet & CIFAR-10N experiments)
* **Video Lectures & Reading:**
  1. **Stanford CS231n — Lecture 9: CNN Architectures (AlexNet, VGG, ResNet)** (~1 hr 10 min)  
     https://www.youtube.com/watch?v=DAOcjicFr1Y
  2. **Aladdin Persson — Build ResNet from Scratch in PyTorch** (~25 min)  
     https://www.youtube.com/watch?v=DkNIBBBvcPs
  3. **Benchmark Paper & Dataset:** *Learning with Noisy Labels Revisited: A Study Using Real-World Human Annotations* (Wei et al. — https://arxiv.org/abs/2110.12088 | Official Dataset Repo: https://github.com/UCSC-REAL/cifar-10-100n)
* **Hands-On Lab (`week-3-resnet-noise/03_resnet_cifar10n.ipynb`):**
  * Adapt ResNet-18's initial stem ($3 \times 3$ conv, stride 1) for $32 \times 32$ CIFAR images.
  * Swap in the **CIFAR-10N** `worse_label` split (40.24% real-world human labeling errors).
  * Hold out a 10% noisy validation set (45k noisy train / 5k noisy val), train for 60 epochs *without* early stopping, log every sample's prediction at every epoch, and empirically identify your model's optimal pre-memorization turning point:
    $$T^* = \arg\max_t (\text{ValAcc}_t)$$

---

### Week 4: Data-Centric AI, Disagreement Filtering & Retraining
* **Time Commitment:** ~7.5 hours (1.5 hrs videos + 6.0 hrs filtering, retraining & final benchmarking)
* **Video Lectures:**
  1. **Stanford CS231n — Lecture 7: Training Neural Networks II (Optimizers, LR Schedules & Regularization)** (~1 hr 15 min)  
     https://www.youtube.com/watch?v=_JB0AO7QxSA
  2. **Cleanlab in Python: Find Label Errors Before Training Your Model** (~15 min)  
     https://www.youtube.com/watch?v=i-A7qm9NHBI
* **Hands-On Lab (`week-4-pruning-retrain/04_disagreement_filter.ipynb`):**
  * Compute per-sample **Disagreement Scores** strictly over your pre-memorization window ($1 \dots T^*$):
    $$D_i = \frac{1}{T^*} \sum_{t=1}^{T^*} \mathbb{I}(\hat{y}_{i,t} \neq \tilde{y}_i)$$
  * Tune your pruning cutoff threshold (e.g., $D_i > 0.5$) strictly using noisy validation metrics—**without peeking at clean ground-truth labels**.
  * Filter out flagged noisy samples (dropping residual label noise from 40.24% down to ~7%) and retrain a **brand-new ResNet-18** from scratch on the cleaned subset.

---

## Final Deliverables (Due After Week 4)

At the end of Week 4, every mentee must submit the following four deliverables:

### 1. Reproducible GitHub Repository
A clean, well-documented repository containing modular notebooks/scripts covering the entire pipeline:
* `01_cnn_basics.ipynb` — CIFAR-10 tensor exploration, visualization, and clean CNN baseline.
* `02_resnet_memorization.ipynb` — ResNet-18 training on CIFAR-10N (`worse_label`), epoch-wise prediction logger, and empirical $T^*$ peak-epoch detection.
* `03_disagreement_pruning.ipynb` — Disagreement score calculation, leak-free threshold selection, AUROC evaluation, and fresh ResNet-18 retraining.
* `README.md` — Clear setup instructions, architecture summary, methodology explanation, and final benchmark results.

### 2. Four Mandatory Diagnostic Visualizations
* **Plot 1 — The Memorization Curve:** Training vs. validation/test accuracy across 60 epochs clearly annotating your discovered early-learning peak ($T^*$) and the post-$T^*$ memorization crash.
* **Plot 2 — Disagreement Score Distribution:** Overlapping histogram showing how clean labels cluster near `0.0–0.2` while corrupted human labels cluster near `0.7–1.0`.
* **Plot 3 — Noise Detection ROC Curve:** True Positive Rate vs. False Positive Rate for detecting mislabeled samples, reporting exact **AUROC** (target benchmark: **~0.95**).
* **Plot 4 — Mislabelled Image Gallery:** A $4 \times 4$ visual grid of flagged CIFAR-10N images displaying: *Image | Given Noisy Label | Model Consensus Prediction*.

### 3. Quantitative Ablation Comparison Table
Populate and analyze this exact benchmark comparison evaluated on the clean 10,000-image CIFAR-10 test set:

| Experiment Setup | Training Data & Noise Rate | Expected Clean Test Accuracy |
| :--- | :--- | :--- |
| **1. Naive Full Training (60 epochs)** | All 50k images (40.24% noisy) | ~47.9% *(overfits to label noise)* |
| **2. Early Stopping Only (stopped at $T^*$)** | All 50k images (40.24% noisy) | ~55.5% *(halts before memorization)* |
| **3. Disagreement-Pruned + Retrained ResNet-18** | Filtered subset (~7.0% residual noise) | **~56.7%+** *(clean convergence)* |

### 4. Final Technical Presentation (6–8 Slides)
A concise slide deck summarizing:
1. **Problem Motivation:** Why real-world crowdsourced datasets contain label noise and why standard CNNs memorize it.
2. **Architecture & Methodology:** ResNet-18 adaptations for $32 \times 32$ images, empirical $T^*$ discovery, and disagreement scoring.
3. **Key Results & Diagnostics:** Your 4 diagnostic plots and ablation table.
4. **Error Analysis & Future Work:** Which CIFAR-10 classes suffer the highest human confusion (e.g., *cat vs. dog*, *automobile vs. truck*) and potential next steps (such as pseudo-labeling pruned samples instead of discarding them).
