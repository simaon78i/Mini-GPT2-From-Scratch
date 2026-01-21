# Shakespeare GPT-2: Character-Level Transformer

A character-level generative language model based on the **GPT-2 Transformer** architecture, trained on the complete works of William Shakespeare. This project explores the implementation of self-attention mechanisms and generative inference strategies.

## 🚀 Project Overview
This repository contains a from-scratch implementation of a Transformer-based model using **PyTorch**. The goal was to bridge the gap between theoretical deep learning and practical software engineering by building a system capable of learning stylistic linguistic patterns and generating coherent text.

### Key Technical Features
* **Architecture**: 6-layer Transformer decoder using **Causal Self-Attention**.
* **Numerical Stability**: Optimized using the **Log-Sum-Exp trick** and log-transformed variances to ensure stable gradient flow.
* **Autoregressive Generation**: Designed to preserve the sequence property, where each character prediction depends strictly on the preceding context.
* **Inference Optimization**: Implemented **Top-k Sampling** ($k=5$) to significantly enhance linguistic coherence compared to standard multinomial sampling.

## 📊 Training & Performance

The model was trained for 10 epochs using **Stochastic Gradient Descent (SGD)**. The training process showed a steady decline in cross-entropy loss, indicating effective convergence without signs of significant overfitting.

### Loss Convergence
![Training Loss](assets/loss_curve.png)
> *Note: Place your training loss graph in the `assets/` folder and name it `loss_curve.png`.*

## 🧠 Text Generation Analysis
The project highlights the critical impact of sampling strategies on the quality of Generative AI. By restricting the "tail" of the probability distribution, we achieved more human-readable results.

| Sampling Method | Sample Output | Quality Observation |
| :--- | :--- | :--- |
| **Standard** | *"the blood I toor head, I perforeous!..."* | Captures style but contains spelling noise. |
| **Top-k (k=5)** | *"the stand too may here h that have troing..."* | Significantly higher coherence and word structure. |

### Sampling Distribution Visualization
![Sampling Analysis](assets/sampling_results.png)
> *Note: Place your sampling visualization image in the `assets/` folder and name it `sampling_results.png`.*

## 🛠 Tech Stack
* **Language**: Python
* **Deep Learning**: PyTorch
* **Data Manipulation**: NumPy
* **Visualization**: Matplotlib

## 📈 Summary of Findings
* **Optimization**: Batch Normalization and ReLU activation were essential for successful deep network optimization.
* **Inference**: Top-k sampling is a vital "denoising" step for character-level models, preventing the selection of low-probability, nonsensical characters.

---
**Developed by Shimon Ifrach** *E2E Software Engineer & CS Student at The Hebrew University of Jerusalem*
