# PGCD: Prototype-Guided Conditional Diffusion Model for Multivariate Time Series Anomaly Detection

Official PyTorch implementation of the core model architecture for **"PGCD: Prototype-Guided Conditional Diffusion Model for Multivariate Time Series Anomaly Detection"**.

## Repository Structure

```text
├── README.md
└── src/
    └── pgcd/
        ├── __init__.py      # Package exports (Model, ModelConfig)
        ├── diffusion.py     # Linear noise schedule & Condition Guided Diffusion (CGD)
        ├── layers.py        # Time-Channel Mixer & Transformer denoiser
        └── model.py         # Prototype Condition Generator (PCG) & PGCD model wrapper
```

## Requirements

- Python >= 3.9
- PyTorch >= 2.0 (uses `torch.nn.functional.scaled_dot_product_attention`)

```bash
pip install "torch>=2.0.0"
```


## Benchmark Datasets & Reproducibility

Experiments in the paper are conducted on public multivariate time series benchmarks (PSM, SMAP, SMD, SWaT, MSDS and Exathlon). Complete training and evaluation pipelines are being organized and will be updated in this repository upon paper acceptance.
