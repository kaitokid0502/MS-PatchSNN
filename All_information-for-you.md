**Repository Structure**

MS-PatchSNN-Edge/
├── mspatchsnn/                  # Dependency-free Pure PyTorch core package
│   ├── __init__.py
│   ├── layers.py                # RevIN, SurrogateHeaviside, & MultiScalePLIF
│   └── model.py                 # MS_PatchSNN architecture & deployment freezing
├── experiments/                 # Reproducible scientific experiment scripts
│   ├── run_tsp_experiment.py    # Stage 1: Reproducing TSP on ETTh1
│   ├── diagnose_tsp.py          # Stage 2: Gradient norm & temporal drift diagnosis
│   ├── run_ablation_study.py    # Stage 4: Component ablation & low-rank optimization
│   └── run_exp5_benchmark.py    # Stage 5: Multi-dataset & multi-horizon benchmark
├── export_and_benchmark.py      # Export trained weights to ONNX/PyTorch (.pt2)
├── rpi4_inference_demo.py       # Standalone edge inference script for Raspberry Pi 
├── requirements.txt             # Full development dependencies
├── requirements_edge.txt        # Minimal dependencies for Raspberry Pi 4
└── README.md


 **Installation & Usage**
1. Local Development & Training (PC / Workstation)

git clone [https://github.com/kaitokid0502/MS-PatchSNN.git](https://github.com/kaitokid0502/MS-PatchSNN.git)
cd MS-PatchSNN

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt

**Quick Model Usage:**
import torch
from mspatchsnn import MS_PatchSNN
model = MS_PatchSNN(seq_len=96, pred_len=720, num_channels=7, hidden_dim=128, patch_len=16, T=4, skip_rank=16)
x = torch.randn(32, 96, 7)  # [Batch, Seq_Len, Channels]
y_hat = model(x)            # [32, 720, 7]

**Reproduce Benchmark Experiments:**

python experiments/run_exp5_benchmark.py



2. Real-World Deployment on Raspberry Pi 4

**Step 1: Export to ONNX on Host PC**

python export_and_benchmark.py

**Step 2: Run on Raspberry Pi 4 (ARM Cortex-A72, 64-bit OS) maybe use OS-lite(no desktop)**

pip install -r requirements_edge.txt

python3 rpi4_inference_demo.py






**Citation**

**@misc{mspatchsnn2026,**
author       = {kaitokid0502},
title        = {MS-PatchSNN: Resolving the Time-Step Scaling Paradox in Spiking Neural Networks for Long-Term Time-Series Forecasting},
year         = {2026},
publisher    = {GitHub},
journal      = {GitHub repository},
howpublished = {\url{[https://github.com/kaitokid0502/MS-PatchSNN](https://github.com/kaitokid0502/MS-PatchSNN)}}
}


