# Experiment 8: GPU Profiling and Mixed Precision Training (FP32 vs AMP) on MNIST

[![Course](https://img.shields.io/badge/Course-Parallel%20and%20Graphical%20Computing-0052CC?style=for-the-badge)](https://github.com/ADITYAGAVIMATH)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/Acceleration-NVIDIA%20CUDA%20AMP-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Python](https://img.shields.io/badge/Language-Python%203-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

---

## Table of Contents
- [1. Overview](#1-overview)
- [2. Repository Structure](#2-repository-structure)
- [3. Experimental Workflow](#3-experimental-workflow)
- [4. Benchmark Results](#4-benchmark-results)
- [5. How to Run](#5-how-to-run)
- [6. Author](#6-author)

---

## 1. Overview

This experiment evaluates **Full Precision (FP32)** against **Automatic Mixed Precision (AMP)** training using PyTorch on an NVIDIA CUDA-enabled GPU with the MNIST dataset.

### Objectives
- Measure per-epoch and total training execution time across FP32 and AMP.
- Compare peak GPU memory consumption (`MB`) across precision modes.
- Verify model accuracy retention under mixed-precision training.
- Analyze batch-size scaling behavior (`32` to `2048`) and GPU utilization.

---

## 2. Repository Structure

```text
EXP8/
├── README.md                 # Documentation and benchmark summary
├── .gitignore                # Ignores dataset downloads and Python cache
├── lab_common.py             # Shared CNN model, data loader, and timing utilities
├── step0_check.py            # CUDA device and environment verification
├── step2_fp32.py             # FP32 baseline training script
├── step3_amp.py              # AMP mixed-precision training script
├── step3_see_autocast.py     # Inspects tensor dtypes inside torch.amp.autocast
├── step4_batch_sweep.py      # Batch size sweep across FP32 and AMP
├── step5_compare.py          # Generates comparison plots from results.csv
├── results.csv               # Recorded training time, accuracy, and peak memory
├── comparison.png            # Visual comparison of FP32 vs AMP metrics
└── screenshots/              # Execution and GPU profiling screenshots
```

---

## 3. Experimental Workflow

1. **Environment Check (`step0_check.py`)**: Verifies PyTorch CUDA availability and GPU device properties.
2. **FP32 Baseline (`step2_fp32.py`)**: Trains the CNN for 5 epochs using standard 32-bit floating-point arithmetic.
3. **Mixed Precision (`step3_amp.py`)**: Uses `torch.amp.autocast` and `GradScaler` to execute eligible layers in FP16 while maintaining numerical stability.
4. **Autocast Inspection (`step3_see_autocast.py`)**: Prints layer-level tensor precision transitions under autocast.
5. **Batch Sweep (`step4_batch_sweep.py`)**: Benchmarks batch sizes `32, 64, 128, 256, 512, 1024, 2048` for both FP32 and AMP.
6. **Comparison (`step5_compare.py`)**: Plots execution time, peak memory, and accuracy into `comparison.png`.

---

## 4. Benchmark Results

Summary of recorded batch-sweep runs (5 epochs each, from `results.csv`):

| Mode | Batch Size | Avg Epoch Time (s) | Final Accuracy (%) | Peak GPU Memory (MB) |
| :--- | :---: | :---: | :---: | :---: |
| FP32 | 128 | 1.0541 | 98.73 | 857.16 |
| AMP | 128 | 1.1217 | 98.33 | 354.30 |
| FP32 | 256 | 1.2229 | 98.36 | 1211.85 |
| AMP | 256 | 0.7321 | 98.51 | 618.89 |
| FP32 | 512 | 1.3840 | 98.48 | 1922.24 |
| AMP | 512 | 0.7463 | 98.13 | 602.00 |
| FP32 | 1024 | 1.4887 | 97.13 | 3342.01 |
| AMP | 1024 | 0.8083 | 97.38 | 1335.91 |
| FP32 | 2048 | 1.4634 | 95.20 | 6177.55 |
| AMP | 2048 | 0.8411 | 95.80 | 2293.19 |

**Key Takeaway:** At larger batch sizes (`256`–`2048`), AMP reduces peak GPU memory by **49% to 63%** and speeds up epoch execution by up to **1.85x**, while preserving comparable classification accuracy.

---

## 5. How to Run

```bash
# 1. Verify CUDA setup
python step0_check.py

# 2. Run FP32 and AMP training
python step2_fp32.py
python step3_amp.py

# 3. Run full batch-size sweep and generate comparison chart
python step4_batch_sweep.py
python step5_compare.py
```

---

## 6. Author

**Aditya Gavimath**
Parallel and Graphical Computing — 5th Semester
GitHub: [ADITYAGAVIMATH](https://github.com/ADITYAGAVIMATH)
