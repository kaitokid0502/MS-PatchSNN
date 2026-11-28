# MS-PatchSNN: Resolving the Time-Step Scaling Paradox in Spiking Neural Networks for Long-Term Time-Series Forecasting

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/Edge%20Deployment-ONNX%20Runtime-green.svg)](https://onnxruntime.ai/)
[![Hardware Verified](https://img.shields.io/badge/Raspberry%20Pi%204-1.106%20ms%20Latency-red.svg)](https://www.raspberrypi.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official PyTorch and Edge-Deployment implementation of **MS-PatchSNN** (*Multi-Scale Patching Spiking Neural Network*), a lightweight, neuromorphic-friendly architecture designed to resolve the **Time-Step Scaling Paradox (TSP)** in Long-Term Time-Series Forecasting (LTSF) while enabling sub-2ms real-time inference on resource-constrained edge hardware (**Raspberry Pi 4**).

---

## 🔬 Key Research Findings: The Time-Step Scaling Paradox (TSP)

In conventional SNNs applied to LTSF, extending the simulation time-steps $T$ to capture long-horizon dependencies paradoxically **degrades forecasting accuracy** beyond a critical threshold ($T=16 \rightarrow 32$ on `ETTh1`, $H=720$, where MSE rebounds from `0.5323` to `0.5443`) while linearly inflating synaptic energy consumption and training latency (`16.3s` $\rightarrow$ `269.8s`).

Through empirical diagnostics, we isolate two underlying mathematical mechanisms driving TSP:
1. **Accumulated Surrogate Gradient Explosion:** Backpropagation Through Time (BPTT) across large $T$ accumulates surrogate gradient approximations ($\Psi'$), inflating the encoder L2 gradient norm by **44.2×** (from `0.07105` at $T=1$ to `3.14515` at $T=32$) and destabilizing optimization convergence.
2. **Temporal Representation Drift:** Repeated integrate-leak-reset cycles cause membrane state phase drift, reducing cosine similarity between initial ($S[0]$) and terminal ($S[T-1]$) spike trains from `0.4364` ($T=2$) to `0.2536` ($T=32$).

**MS-PatchSNN** resolves TSP by decoupling sequence horizon length ($L$) from spiking simulation steps ($T$), achieving peak forecasting accuracy at **$T = 4$** (`MSE = 0.4772` on `ETTh1`, $H=720$) with virtually zero performance degradation up to $T = 32$ (`TSP_Gap = +0.0033`).

---

## 🏗️ Model Architecture

```mermaid
graph TD
    A["Input Time-Series X (B, L, C)"] --> B["RevIN Normalization"]
    B --> C["Channel-Independence Reshape (B*C, L)"]
    
    C --> D1["Temporal Patching (Conv1D, P=16)"]
    D1 --> E1["Linear Encoder + GELU + LayerNorm"]
    E1 --> F1["Time-Step Amplitude Scaling (T^-0.25)"]
    F1 --> G1["Block 1: Linear + Multi-Scale PLIF (β_k ∈ [0.5, 0.99])"]
    G1 --> H1["Block 2: Linear + Multi-Scale PLIF"]
    G1 -- "Spike Residual Shortcut" --> I1["Element-wise Spike Addition (S1 + S2)"]
    H1 --> I1
    I1 --> J1["Learnable Temporal Attention Aggregation (Softmax w_t)"]
    J1 --> K1["Linear Forecast Head"]
    
    C --> D2["Low-Rank Trend Bottleneck (Rank r=16)"]
    
    K1 --> L["Addition (+)"]
    D2 --> L
    L --> M["RevIN Denormalization"]
    M --> N["Forecast Output Ŷ (B, H, C)"]