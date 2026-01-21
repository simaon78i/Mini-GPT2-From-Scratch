# Shakespeare GPT-2 & Generative Mixture Models

A comprehensive exploration of generative AI, featuring a from-scratch **GPT-2 Transformer** for text generation and **Gaussian Mixture Models (GMM)** for spatial density estimation.

## 🚀 Part 1: Shakespearean Transformer (GPT-2)
This project implements a character-level Transformer decoder to capture the stylistic nuances of Shakespearean prose.

### Technical Highlights
* **Architecture**: 6-layer Transformer with **Causal Self-Attention**.
* **Numerical Stability**: Optimized using the **Log-Sum-Exp trick** to prevent underflow.
* **Inference**: Implemented **Top-k Sampling** ($k=5$), which significantly improved coherence by filtering low-probability noise.

### Training Progress
The model was trained for 10 epochs, showing a stable decline in cross-entropy loss and strong generalization.

![Training Loss](assets/transformer_loss_plot.png)

---

## 🌍 Part 2: Spatial Density Estimation (GMM)
Beyond text, this project explores generative modeling for spatial data using **Gaussian Mixture Models** to estimate population distributions across Europe.

### Key Features
* **Optimization**: Parameters (means, variances, and mixture weights) were optimized via SGD.
* **Stability**: Variances were optimized in logarithmic form to ensure positivity.
* **Results**: The GMM successfully captured complex clusters, providing a continuous probability density across the dataset.

### Visual Results (GMM vs. Original Data)
The following plot demonstrates the model's ability to generate new coordinates that mirror the original dataset's distribution.

![GMM Scatter Plot](assets/gmm_scatter.png)

---

## 🧠 Comparison & Insights
* **Deep Learning vs. Statistical Modeling**: While the Transformer excels at sequential logic (text), the GMM provides an efficient way to model continuous spatial distributions.
* **Sampling Impact**: In both models, the method of sampling (Top-k in Transformer vs. Gaussian sampling in GMM) was crucial for the quality of the generated output.

## 🛠 Tech Stack
* **Language**: Python
* **Libraries**: PyTorch (Deep Learning), NumPy (Data Processing), Matplotlib (Visualization).

---
**Developed by Shimon Ifrach**
*E2E Software Engineer & CS Student at The Hebrew University of Jerusalem*
