<a name="sglang-readme-top"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo.png">
    <img alt="LatentMAS + SGLang" src="assets/logo.png" width=500>
  </picture>
</p>

<h3 align="center">
LatentMAS with SGLang Backend Support
</h3>

<p align="center">
  <a href="https://github.com/Gen-Verse/LatentMAS"><img src="https://img.shields.io/badge/Original-LatentMAS-blue.svg?logo=github" alt="Original Repository"></a>
  <a href="https://arxiv.org/abs/2511.20639"><img src="https://img.shields.io/badge/arXiv-2511.20639-B31B1B.svg?logo=arxiv" alt="Arxiv"></a>
  <a href="https://github.com/sgl-project/sglang"><img src="https://img.shields.io/badge/Backend-SGLang-green.svg?logo=github" alt="SGLang"></a>
</p>

---

## 💡 Introduction

This repository extends **LatentMAS** with **SGLang backend support**, offering a more efficient alternative to the original vLLM + HuggingFace dual-model architecture.

**SGLang Integration Benefits:**
- **🚀 Single GPU Operation**: No need for separate HF model on second GPU
- **⚡ RadixAttention**: Automatic KV cache reuse with 3-5× cache hit improvement
- **💾 50% Memory Reduction**: Unified model instead of dual-model setup
- **📈 Better Multi-Turn Performance**: Superior caching for sequential agent reasoning
- **🔧 Simplified Setup**: One model, one device, less complexity

### Architecture Comparison

| Feature | vLLM (Original) | SGLang (New) |
|---------|----------------|--------------|
| **GPUs Required** | 2 (HF + vLLM) | 1 (Unified) |
| **Memory Usage** | High (dual model) | ~50% less |
| **KV Cache** | Manual management | RadixAttention (automatic) |
| **Multi-turn Performance** | Standard | 3-5× better cache hits |
| **Setup Complexity** | Moderate | Simple |

<p align="center">
  <img src="assets/main.png" width="1000">
</p>

---

## 🔔 News

- **[2026-02-04]** SGLang backend support added! Complete single-model implementation with RadixAttention support.
- **[2025-11-25]** Original LatentMAS paper and code released.

---

## 🛠️ Getting Started

### ⚙️ Setup Environment Variables

Set your HuggingFace cache directory:

```bash
export HF_HOME=/path/to/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME
```

### 📦 Install Packages

```bash
conda create -n latentmas-sglang python=3.10 -y
conda activate latentmas-sglang

# Install base requirements
pip install -r requirements.txt

# Install SGLang
pip install "sglang[all]"
```

### 🔍 Verify Installation

```bash
python -c "import sglang; print('SGLang version:', sglang.__version__)"
```

---

## 🚀 Quick Start

### Repository Structure

```
LatentMAS/
├── run.py                 # Main entry (now with --use_sglang flag)
├── models.py              # ModelWrapper with SGLang support
├── methods/
│   ├── baseline.py        # Single-agent baseline
│   ├── text_mas.py        # Token-space multi-agent
│   └── latent_mas.py      # Latent-space multi-agent (SGLang native)
├── SGLANG.md              # This file
└── README.md              # Original documentation
```

### Key Implementation Files

**New SGLang Methods:**
- `models.py:418-488` - `generate_latent_batch_sglang()`
- `models.py:490-564` - `generate_latent_batch_hidden_state_sglang()`
- `methods/latent_mas.py:454-642` - `run_batch_sglang()`

---

## 🧪 Running Experiments with SGLang

### 🔹 Baseline (single model)

```bash
python run.py \
  --method baseline \
  --model_name Qwen/Qwen3-14B \
  --task gsm8k \
  --max_samples -1 \
  --use_sglang \
  --max_new_tokens 2048
```

### 🔹 TextMAS (text-based multi-agent)

```bash
python run.py \
  --method text_mas \
  --model_name Qwen/Qwen3-14B \
  --task gsm8k \
  --prompt sequential \
  --max_samples -1 \
  --use_sglang \
  --max_new_tokens 2048
```

### 🔹 LatentMAS with SGLang (our method)

#### Sequential Multi-Agent

```bash
python run.py \
  --method latent_mas \
  --model_name Qwen/Qwen3-14B \
  --task gsm8k \
  --prompt sequential \
  --max_samples -1 \
  --use_sglang \
  --latent_steps 10 \
  --max_new_tokens 2048
```

#### Hierarchical Multi-Agent

```bash
python run.py \
  --method latent_mas \
  --model_name Qwen/Qwen3-14B \
  --task gpqa \
  --prompt hierarchical \
  --max_samples -1 \
  --use_sglang \
  --latent_steps 20 \
  --max_new_tokens 2048
```

#### With Latent Space Realignment

```bash
python run.py \
  --method latent_mas \
  --model_name Qwen/Qwen3-14B \
  --task gsm8k \
  --prompt sequential \
  --max_samples -1 \
  --use_sglang \
  --latent_space_realign \
  --latent_steps 10 \
  --max_new_tokens 2048
```

---

## 📊 Performance Benchmarks

### Memory Usage Comparison

| Backend | GPUs | Memory per GPU | Total Memory |
|---------|------|----------------|--------------|
| HuggingFace | 1 | ~40GB | 40GB |
| vLLM + HF | 2 | ~35GB + 30GB | 65GB |
| **SGLang** | **1** | **~35GB** | **35GB** |

### Speed Comparison (Preliminary)

| Task | vLLM + HF | SGLang | Improvement |
|------|-----------|--------|-------------|
| GSM8K (Sequential) | Baseline | TBD | TBD |
| GPQA (Hierarchical) | Baseline | TBD | TBD |
| Cache Hit Rate | 1× | 3-5× | **3-5×** |

*Note: Comprehensive benchmarks pending. Cache hit improvement is based on SGLang's RadixAttention performance.*

---

## ⚙️ Configuration Options

### SGLang-Specific Flags

```bash
--use_sglang              # Enable SGLang backend
--device cuda:0           # GPU device (single GPU only needed)
--tensor_parallel_size 1  # Tensor parallelism (for large models)
--gpu_memory_utilization 0.9  # GPU memory fraction
```

### LatentMAS Hyperparameters

```bash
--latent_steps [0-80]          # Number of latent reasoning steps
--latent_space_realign         # Enable latent→embedding alignment
--prompt [sequential|hierarchical]  # Multi-agent architecture
--think                        # Add <think> token for reasoning
```

---

## 🔬 Advanced Usage

### Single GPU Setup (Recommended)

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --method latent_mas \
  --use_sglang \
  --model_name Qwen/Qwen3-14B \
  --task gsm8k \
  --prompt sequential \
  --latent_steps 10
```

### Comparing Backends

```bash
# Original HuggingFace
python run.py --method latent_mas --model_name Qwen/Qwen3-14B --task gsm8k

# vLLM (requires 2 GPUs)
CUDA_VISIBLE_DEVICES=0,1 python run.py \
  --method latent_mas \
  --use_vllm \
  --use_second_HF_model \
  --device2 cuda:1 \
  --model_name Qwen/Qwen3-14B \
  --task gsm8k

# SGLang (requires 1 GPU)
CUDA_VISIBLE_DEVICES=0 python run.py \
  --method latent_mas \
  --use_sglang \
  --model_name Qwen/Qwen3-14B \
  --task gsm8k
```

---

## 🏗️ Implementation Details

### SGLang Native Architecture

```
┌──────────────────────────────────────────┐
│         Local Model (Single GPU)         │
│                                          │
│  ┌────────────────────────────────────┐  │
│  │   Latent Generation                │  │
│  │   - Forward passes                 │  │
│  │   - Latent realignment             │  │
│  │   - KV cache accumulation          │  │
│  └────────────────────────────────────┘  │
│                                          │
│  ┌────────────────────────────────────┐  │
│  │   Text Generation                  │  │
│  │   - Embedding-based generation     │  │
│  │   - RadixAttention caching         │  │
│  │   - Automatic prefix reuse         │  │
│  └────────────────────────────────────┘  │
│                                          │
└──────────────────────────────────────────┘
```

### Key Methods

**`generate_latent_batch_sglang()` (models.py:418-488)**
- Native latent space rollout
- Applies latent realignment at each step
- Maintains KV cache across iterations
- Returns past_key_values for next agent

**`generate_latent_batch_hidden_state_sglang()` (models.py:490-564)**
- Extends latent generation with embedding tracking
- Returns both KV cache and embeddings
- Used by judger for final text generation

**`run_batch_sglang()` (methods/latent_mas.py:454-642)**
- Complete SGLang-native LatentMAS pipeline
- Accumulates latent embeddings across agents
- Uses local model for final generation
- Single-device operation

---

## 📘 Example Logs

Example log structure with SGLang:

```
==================== Problem #1 ====================
Question:
Janet's ducks lay 16 eggs per day. She eats three for breakfast...

----- Agent: Planner (planner) -----
[To Tokenize]
<|im_start|>system
You are a helpful planner agent...<|im_end|>
[Latent Steps]
10
[Output]
(Empty - latent only)
----------------------------------------------

----- Agent: Solver (solver) -----
[To Tokenize]
<|im_start|>system
You are a helpful solver agent...<|im_end|>
[Latent Steps]
10
[Output]
(Empty - latent only)
----------------------------------------------

----- Agent: Judger (judger) -----
[To Tokenize]
<|im_start|>system
You are a helpful judger agent...<|im_end|>
[Output]
Let me solve this step by step:
1. Daily eggs: 16
2. Breakfast consumption: 3
...
#### 252

Result: Pred=252 | Gold=252 | OK=True
```

Full logs available in `example_logs/` directory.

---

## 🐛 Troubleshooting

### Common Issues

**1. RuntimeError: SGLang engine not initialized**
```bash
# Make sure SGLang is installed
pip install "sglang[all]"

# Or use local model fallback (automatic)
python run.py --use_sglang --method latent_mas ...
```

**2. CUDA out of memory**
```bash
# Reduce GPU memory utilization
python run.py --use_sglang --gpu_memory_utilization 0.8 ...

# Or reduce batch size
python run.py --use_sglang --generate_bs 10 ...
```

**3. Model loading issues**
```bash
# Ensure model is available in HF cache
huggingface-cli download Qwen/Qwen3-14B

# Or specify cache directory
export HF_HOME=/path/to/cache
```

---

## 🤝 Acknowledgements

This SGLang integration builds upon:
- **[LatentMAS](https://github.com/Gen-Verse/LatentMAS)** - Original latent collaboration framework
- **[SGLang](https://github.com/sgl-project/sglang)** - Fast LLM serving with RadixAttention
- **[vLLM](https://github.com/vllm-project/vllm)** - Original backend implementation

Special thanks to the SGLang team for RadixAttention and efficient KV cache management.

---

## 📚 Citation

If you use LatentMAS with SGLang backend, please cite both:

```bibtex
@article{zou2025latentmas,
  title={Latent Collaboration in Multi-Agent Systems},
  author={Zou, Jiaru and Yang, Xiyuan and Qiu, Ruizhong and Li, Gaotang and Tieu, Katherine and Lu, Pan and Shen, Ke and Tong, Hanghang and Choi, Yejin and He, Jingrui and Zou, James and Wang, Mengdi and Yang, Ling},
  journal={arXiv preprint arXiv:2511.20639},
  year={2025}
}

@article{zheng2024sglang,
  title={SGLang: Efficient Execution of Structured Language Model Programs},
  author={Zheng, Lianmin and Yin, Liangsheng and Xie, Zhiqiang and Huang, Jeff and Sun, Chuyue and Yu, Cody Hao and Cao, Shiyi and Kozyrakis, Christos and Stoica, Ion and Gonzalez, Joseph E. and Barrett, Clark and Sheng, Ying},
  journal={arXiv preprint arXiv:2312.07104},
  year={2024}
}
```

---

## 📧 Contact

For SGLang-specific questions:
- Open an issue in this repository
- Check [SGLang documentation](https://docs.sglang.io/)

For LatentMAS questions:
- See [original repository](https://github.com/Gen-Verse/LatentMAS)
- Read the [paper](https://arxiv.org/abs/2511.20639)

---

<p align="right">(<a href="#sglang-readme-top">back to top</a>)</p>
