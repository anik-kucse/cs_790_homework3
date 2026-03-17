# Homework 3: JIT Compilation and Tracing for ML on GPUs

This repository contains my solutions for **Homework 3** in CS 790. The assignment covers JIT compilation, tracing, graph capture, and performance analysis in **JAX** and **PyTorch**. The submission includes two Jupyter notebooks, a PDF report, and supporting plots/analysis. The homework requires a single PDF report, both notebooks with clear explanations, a README with run instructions, and a GitHub repository link. fileciteturn5file1 fileciteturn5file2

## Repository Contents

- `jax jit analysis.ipynb`  
  JAX experiments for:
  - compilation overhead
  - shape specialization and retracing
  - operator fusion analysis
  - profiling notes using Nsight Systems / Nsight Compute

- `torch compile analysis.ipynb`  
  PyTorch experiments for:
  - backend comparison with `torch.compile`
  - debugging compilation failures with `torch._dynamo.explain()`
  - graph capture and FX graph inspection

- `README.md`  
  Instructions for running the notebooks

- `report.pdf`  
  Final report for submission

## Environment Requirements

The homework handout lists the following core packages: `jax`, `jaxlib`, `torch`, `torchvision`, and `matplotlib`. fileciteturn5file1

Recommended environment:
- Python 3.10+
- Jupyter Notebook or JupyterLab
- NVIDIA GPU with CUDA support
- JAX with GPU-enabled `jaxlib`
- PyTorch with CUDA support
- Matplotlib
- Optional NVIDIA profiling tools:
  - Nsight Systems (`nsys`)
  - Nsight Compute (`ncu`)

Example installation:

```bash
pip install jax jaxlib torch torchvision matplotlib notebook
```

Depending on your CUDA setup, you may need to install CUDA-specific wheels for JAX and PyTorch separately.

## How to Run

Open Jupyter and run the notebooks from top to bottom.

```bash
jupyter notebook
```

Then open:

1. `jax jit analysis.ipynb`
2. `torch compile analysis.ipynb`

## Notebook Overview

### 1. `jax jit analysis.ipynb`

This notebook is organized into three parts matching the homework:

#### Part 1: Measuring Compilation Overhead
Measures execution time for:
- eager execution
- first JIT call
- second JIT call

across multiple matrix sizes, and plots execution time versus input size.

#### Part 2: Shape Specialization
Tests a JIT-compiled row-mean function on matrices of different shapes, uses `jax.make_jaxpr`, and analyzes retracing and timing differences.

#### Part 3: Operator Fusion Analysis
Compares:
- Version A: eager loop with separate operations
- Version B: JIT/fused version

This section also includes profiling notes for capturing kernel launches and timing with NVIDIA profiling tools.

### 2. `torch compile analysis.ipynb`

This notebook is also organized into three parts:

#### Part 1: Comparing Backends
Benchmarks the following backends:
- `eager`
- `aot_eager`
- `inductor`
- `cudagraphs`

using a 3-layer MLP with forward and backward passes, and visualizes average runtime.

#### Part 2: Debugging Compilation Failures
Investigates three functions with `torch.compile` and `torch._dynamo.explain()`, then shows efficient fixes and discusses why some cases graph-break or compile suboptimally.

#### Part 3: Graph Capture and Inspection
Builds a function containing:
- two matrix multiplications
- ReLU
- residual add
- layer normalization
- Python `print`
- Python list mutation

and inspects what is captured in the graph using `torch.compile(..., fullgraph=True)`, `torch._dynamo.explain()`, and `torch.fx.symbolic_trace`.

## Notes on Profiling

Some parts of the homework require kernel-level profiling. In this repository:

- **Nsight Systems (`nsys`)** is used for:
  - kernel launch counts
  - total GPU execution time
  - timeline analysis

- **Nsight Compute (`ncu`)** is recommended for:
  - memory throughput
  - kernel-level performance metrics

If you want to profile inside Jupyter, you may need to enable Nsight integration and restart the kernel before rerunning the relevant cells.

## Reproducibility Notes

- Results may vary depending on:
  - GPU model
  - CUDA version
  - JAX / PyTorch version
  - whether TF32 is enabled
  - whether profiling tools are available

- Some `torch.compile` behaviors are version-dependent. For example, certain problematic functions may graph-break in one PyTorch version but compile successfully in another.

- The profiling sections are intended to be rerun on a CUDA-enabled machine. CPU-only environments will not reproduce the same timings or kernel traces.

## Submission Mapping

This repository is organized to match the homework submission requirements:

- **PDF Report**: conceptual answers, code snippets, plots, and analysis
- **Code**: both Jupyter notebooks with markdown explanations
- **README**: this file
- **Repository**: GitHub link with all files

## Author

J M Ashfiqur Rahman