# SOTA Local LLM Decode Speed (`B=1` tok/s) Without Sacrificing Intelligence

> **Scope:** Single-user, interactive local inference (`B=1` decode) on consumer and prosumer hardware—discrete NVIDIA GPUs (RTX 3090/4090/5090), unified-memory workstations (Apple Silicon M4/M5 Max, M3 Ultra, AMD Strix Halo, NVIDIA DGX Spark GB10), and hybrid GPU + DDR5 RAM boxes. Every claim is anchored on hardware roofline physics, primary quantization/ablation data, and what has survived real local runtimes (`llama.cpp`, `ik_llama.cpp`, `mlx-lm`, `ExLlamaV3`, `ktransformers`).

---

## 1. Local Hardware Physics & The Single-Stream (`B=1`) Roofline

### The Governing Equation

During interactive generation (`B=1`), every emitted token requires streaming all **active model weights** plus the **live KV cache** from memory into the compute units, performing roughly $2$ FLOPs per weight byte (at 1 byte/param) or ~4 FLOPs/byte (at 4-bit). Compare that arithmetic intensity ($I \approx 2\text{–}4\text{ FLOPs/byte}$) to a modern GPU's compute-to-bandwidth ridge point (e.g., an RTX 5090 FP16/BF16 Tensor Core ridge is $>100\text{ FLOPs/byte}$; FP4 is $>400\text{ FLOPs/byte}$).

**Consequence:** `B=1` decode is overwhelmingly **memory-bandwidth bound**, whereas prompt processing (`prefill`) is **compute bound**. Your hard physical ceiling for token generation (`tg`) is:

$$\text{tok/s}_{\text{max}}(B=1) \;=\; \frac{\text{BW}_{\text{eff}}}{\text{Bytes}_{\text{active\_weights}} + \text{Bytes}_{\text{KV}}(L) + \text{Bytes}_{\text{overhead}}} \;\times\; \tau_{\text{step}}$$

Where:
* $\text{BW}_{\text{eff}} = \text{BW}_{\text{peak}} \times \text{MBU}$ (Memory Bandwidth Utilization: typically **75–85%** for well-fused dense CUDA/Metal kernels, dropping to **45–65%** on ultra-sparse MoEs due to scatter-gather routing and kernel launch latency).
* $\text{Bytes}_{\text{active\_weights}} = N_{\text{active}} \times \frac{\text{bpw}}{8}$ (active parameters per token—not total parameters).
* $\text{Bytes}_{\text{KV}}(L) = L \times \text{KV\_bytes\_per\_token}$ (grows linearly with context length $L$ on full-attention layers; constant on recurrent/SSM layers).
* $\tau_{\text{step}}$ = mean accepted tokens generated per target forward pass ($1.0$ for standard autoregressive decoding; $>1.0$ for speculative/MTP/n-gram decoding).

**Every legitimate local speedup shrinks the denominator or increases $\tau_{\text{step}}$ without triggering the VRAM capacity cliff.**

---

### Consumer & Prosumer Hardware Roofline Map (2025–2026)

| Hardware Platform | Memory Pool & Type | Peak BW (GB/s) | 8B Dense Q4 (~4.9 GB)<br>Peak / ~80% MBU | 32B Dense Q4 (~19.8 GB)<br>Peak / ~80% MBU | 80B-A3B Hybrid MoE Q4<br>(50 GB tot / ~2.3 GB act)* | 235B-A22B MoE Q4<br>(142 GB tot / ~13.5 GB act)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA RTX 5090** | 32 GB GDDR7 (512-bit, `sm_120`) | **1,792** | 366 / **293** tok/s | 91 / **72** tok/s | *OOM/Offload* | *OOM/Offload* |
| **NVIDIA RTX 4090** | 24 GB GDDR6X (384-bit, `sm_89`) | **1,008** | 206 / **165** tok/s | 51 / **41** tok/s | *OOM/Offload* | *OOM/Offload* |
| **NVIDIA RTX 3090** | 24 GB GDDR6X (384-bit, `sm_86`) | **936** | 191 / **153** tok/s | 47 / **38** tok/s | *OOM/Offload* | *OOM/Offload* |
| **Apple M3 Ultra** | Up to 512 GB Unified | **819** | 167 / **134** tok/s | 41 / **33** tok/s | 356 peak / **~180–230** | 61 peak / **~35–48** |
| **Apple M5 Max (40c)** | Up to 128 GB Unified | **614** | 125 / **100** tok/s | 31 / **25** tok/s | 267 peak / **~135–175** | *OOM (128 GB)* |
| **Apple M4 Max (40c)** | Up to 128 GB Unified | **546** | 111 / **89** tok/s | 28 / **22** tok/s | 237 peak / **~120–155** | *OOM (128 GB)* |
| **DGX Spark GB10 / AMD Strix Halo** | 128 GB Unified LPDDR5X (256-bit) | **256–273** | 56 / **45** tok/s | 14 / **11** tok/s | 119 peak / **~60–80** | *OOM (128 GB)* |
| **Dual-Ch DDR5-6000 (Hybrid Floor)** | 64–192 GB System RAM | **~85** | 17 / **14** tok/s | 4.3 / **3.4** tok/s | 37 peak / **~20–28** | *Needs >160 GB RAM* |

*\*Note on ultra-sparse MoE realism: At ~2.3 GB active weights, kernel launch overhead, non-contiguous expert gathers, and recurrent layer dispatch reduce effective MBU from ~80% down to ~50–65%. Even with that penalty, an 80B-A3B MoE outruns a 32B dense model by **5–7×** on the same unified-memory box.*

---

### The Three Local Hardware Regimes (What Works Where)

1. **Discrete NVIDIA Consumer GPUs (16–32 GB VRAM, 500–1,792 GB/s):**
   * **Superpower:** Blistering memory bandwidth and Tensor Core prefill (`pp`). Unmatched for models that fit 100% resident in VRAM (up to ~32B at 4-bit on an RTX 5090, or ~24B–32B tight on a 4090/3090).
   * **The Cliff:** PCIe 4.0 x16 (~25–32 GB/s) and PCIe 5.0 x16 (~50–64 GB/s) are **15×–50× slower** than GDDR6X/GDDR7. Spilling even 20% of dense layers onto CPU RAM collapses `tg` tok/s by an order of magnitude.
   * **Winning Stack:** `ExLlamaV3` (EXL3 trellis quants + FlashAttention + low-bit KV) or `llama.cpp` CUDA (`Q4_K_M` / Unsloth Dynamic 2.0 / `IQ4_XS` / NVFP4) + EAGLE-3 / MTP / n-gram speculative decoding + Q8/Hadamard KV cache to prevent long-context VRAM spill.

2. **Unified Memory Workstations (Apple M4/M5 Max, M3 Ultra, Strix Halo, DGX Spark — 64–512 GB, 256–819 GB/s):**
   * **Superpower:** No VRAM cliff. Can hold 50–400 GB sparse MoE models *entirely in GPU-accessible memory*.
   * **Weakness:** Lower peak bandwidth than an RTX 5090 (making large *dense* models slow—a 32B dense Q4 runs ~22–25 tok/s on M4/M5 Max and ~11 tok/s on Strix Halo) and slower long-context prefill on weaker GPUs (especially Strix Halo / older Metal chips).
   * **Winning Stack:** **Sparse MoE + Hybrid Linear Attention architectures** (e.g., `Qwen3-Next-80B-A3B`, `gpt-oss-120b`, `Qwen3-235B-A22B` on Ultra) running in `mlx-lm` (with `mx.compile`, MXFP4 weights, quantized KV, speculative decoding) or `llama.cpp` Metal/Vulkan.

3. **Hybrid GPU + System RAM Offloading (1× 16–32 GB GPU + 64–256 GB DDR5):**
   * **Rule #1:** Never hybrid-offload a *dense* model if you care about speed—DDR5 caps a 32B dense model at ~3.4 tok/s.
   * **Rule #2:** Hybrid offloading is **only viable for sparse MoE models** where you pin **dense layers, embeddings, attention/MLA projections, shared experts, and the entire KV cache** on the GPU while streaming only the *active routed experts* on CPU RAM via AVX-512 / AMX / VNNI kernels.
   * **Winning Stack:** `ik_llama.cpp` (`-fmoe` fused MoE + `-ot` regex tensor overrides pinning `.ffn_.*_exps` to CPU) or `ktransformers` (Marlin CUDA attention + AMX/AVX-512 `CPUInfer` async expert scheduler). Real-world speeds: **4–10 tok/s** on DeepSeek-R1 671B (37B active) on high-channel/fast RAM, **7–15+ tok/s** on Qwen3-235B-A22B, and **20–28 tok/s** on 80B-A3B.

---

## 2. SOTA Optimization Levers Ranked by Quality-Preservation Guarantee

### Tier 1: Mathematically Lossless (Exact Output Distribution)

These methods preserve the target model’s exact next-token probability distribution (up to standard floating-point associativity). Zero intelligence degradation by construction.

| Technique | Roofline Term Improved | Realistic Local Gain (`B=1`) | Best Local Runtime Support | Key Constraint / Caveat |
| :--- | :--- | :---: | :--- | :--- |
| **EAGLE-3 Speculative Decoding** | Increases $\tau_{\text{step}}$ | **1.4× – 2.3×** (chat/code/JSON) | `llama.cpp` (`--spec-type draft-eagle3`) | Needs model-specific 1-layer EAGLE-3 head (~100–400 MB); reads target hidden states. |
| **Native Multi-Token Prediction (MTP)** | Increases $\tau_{\text{step}}$ | **1.5× – 2.0×** (e.g., 27B: ~63 $\to$ >105 tok/s) | `llama.cpp`, `SGLang`, `vLLM` | Must be pre-trained into model (DeepSeek-V3/R1, Qwen3-Next, GLM-4.5+). Zero separate draft overhead. |
| **Small Same-Family Draft Speculation** | Increases $\tau_{\text{step}}$ | **1.3× – 2.0×** | `llama.cpp` (`-md`), `mlx-lm` (`--draft-model`), `ExLlamaV3` | Draft must be $\ge 10\times$ smaller & same tokenizer/family (e.g., 0.6B–1.7B drafting 32B). |
| **N-Gram / Prompt-Lookup Drafting** | Increases $\tau_{\text{step}}$ (0 VRAM) | **1.5× – 6.0×** (code edits/RAG)<br>**0.95× – 1.0×** (creative prose) | `llama.cpp` (`--spec-type ngram-cache` / `ngram-mod`) | Zero extra VRAM; only works when output overlaps context. Slight drag if acceptance < 50%. |
| **Fused Decode Graph (`mx.compile` / CUDA Graphs) & FlashAttention** | Increases MBU%, eliminates launch latency & quadratic prefill memory | **1.2× – 1.75×** over uncompiled/unfused baselines | `mlx-lm` (`mx.compile`), `llama.cpp` (`-fa on`), `ExLlamaV3` | Essential baseline hygiene; `mx.compile` removes Python/Metal dispatch stalls in `mlx-lm`. |
| **Prefix Caching (KV Reuse)** | Eliminates redundant prefill (`TTFT`), not `tg` | **5× – 50× faster TTFT** on multi-turn/agent loops | `llama.cpp` (`llama-server` slot cache), `mlx-lm`, `ExLlamaV3` | Trivial on pure attention; requires explicit state checkpointing on hybrid SSM/DeltaNet. |

**Why Speculative Decoding Is Stronger Locally Than in Datacenters:**
At $B=1$, verifying $k=4\text{–}8$ draft tokens in parallel uses the exact same weight-memory fetch as verifying 1 token (for dense models), turning idle Tensor Cores / Metal ALUs into free tokens. At datacenter batch sizes ($B=64+$), compute is already saturated, so speculative verification costs real compute and shrinks net gains.

---

### Tier 2: Architecture-Native Speed (Co-Designed Efficiency)

These change the model architecture itself at pre-training time—giving permanent speedups with frontier intelligence-per-active-parameter.

#### A. Ultra-Sparse Fine-Grained MoE
* **Mechanism:** Decouple knowledge capacity (total parameters) from per-token memory traffic (active parameters).
* **Primary Local Exemplars (2025–2026):**
  * **Qwen3-Next-80B-A3B:** 80B total / **3B active** (3.75% active; 10 of 512 experts + shared expert). Fits in 64 GB+ unified memory (~50 GB at Q4_K_M) with **~2.3 GB active read per token**—faster than a 4B dense model while carrying 80B-class knowledge.
  * **gpt-oss-20b / gpt-oss-120b:** Sparse MoE co-designed with native MXFP4 weights; `gpt-oss-20b` fits in a single 16 GB consumer GPU while `gpt-oss-120b` fits comfortably in 96–128 GB unified memory.
  * **Qwen3-235B-A22B / DeepSeek-V3 & R1 (671B-A37B):** Prosumer Ultra (256–512 GB) or hybrid CPU+GPU offload targets.

#### B. KV-Cache Shrinking Architectures: GQA vs. MLA vs. Hybrid Linear/SSM (Gated DeltaNet)
At long context ($32\text{K}\text{–}128\text{K}$), the KV cache stops being a minor side-car and becomes both a **VRAM killer** and a **decode-bandwidth killer**. Compare exact FP16 KV-cache math:

| Model Architecture | Attention Mechanism | FP16 KV Size / Token | KV Footprint @ 32K Ctx | KV Footprint @ 128K Ctx | Bandwidth Tax @ 64K vs. 32B Q4 Weights |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Llama-3.1-8B** | GQA (32L, 8 KV heads, $d=128$) | `128.0 KiB` | `4.00 GB` | `16.00 GB` | KV > 3× weight size at 128K |
| **Qwen3-32B Dense** | GQA (64L, 8 KV heads, $d=128$) | `256.0 KiB` | `8.00 GB` | `32.00 GB` | **16 GB KV @ 64K** (OOMs RTX 5090!) |
| **Llama-3.1-70B Dense** | GQA (80L, 8 KV heads, $d=128$) | `320.0 KiB` | `10.00 GB` | `40.00 GB` | Massive bandwidth drag |
| **DeepSeek-V3 (671B)** | **MLA** (61L, $512+64$ compressed latent) | **`68.6 KiB`** | **`2.14 GB`** | **`8.58 GB`** | **3.7× smaller KV** than 32B GQA |
| **Qwen3-Next-80B-A3B** | **3:1 Gated DeltaNet + Gated GQA** (12 full-attn L, 2 KV heads, $d=256$) | **`24.0 KiB`** (+ fixed recurrent state) | **`0.75 GB`** | **`3.00 GB`** | **10.7× smaller KV** than 32B GQA; $O(N)$ prefill |

* **Why 3:1 Hybrid Linear Attention (Gated DeltaNet / Mamba-2 / Nemotron-H / Kimi Linear) Wins Locally:** 75% of layers maintain a **fixed-size recurrent state matrix** updated via data-dependent gating + delta-rule error correction (preventing memory saturation while keeping $O(N)$ prefill and $O(1)$ cache memory), while every 4th layer retains full softmax attention for sharp associative recall and exact needle retrieval.
* **Concrete Impact on RTX 5090 (32 GB, 1,792 GB/s) Running 32B Dense Q4 (19.8 GB) @ 80% MBU:**
  * `0K ctx`: **72.4 tok/s**
  * `32K ctx` (FP16 KV = 8.0 GB): drops **-29%** to **51.6 tok/s** (and OOMs a 24 GB RTX 4090)
  * `64K ctx` (FP16 KV = 16.0 GB): **OOMs even an RTX 5090** (35.8 GB > 32 GB)

---

### Tier 3: Near-Lossless Compression (Distribution-Preserving Within Tolerance)

#### A. Weight Quantization SOTA (2025–2026)

1. **Trellis-Coded Quantization — `EXL3` (ExLlamaV3 / QTIP):**
   * **Mechanics:** Applies **Hadamard rotations** (smearing outlier activations evenly across channels), full second-order **Hessian calibration (LDLQ)**, and **stateful Viterbi trellis decoding** over procedural algebraic codebooks (`mul1` / `3INST`).
   * **Primary Advantage:** Decouples codebook resolution from bit-width. Strictly dominates legacy EXL2 and uniform GGUF K-quants on NVIDIA GPUs—achieving markedly lower KLD at 4.0 bpw and remaining coherent for reasoning down to **~3.0–3.5 bpw** where standard PTQ collapses.
2. **Importance-Matrix (`imatrix`) & Dynamic Mixed-Precision GGUF (`Unsloth Dynamic 2.0`, `IQ4_XS`):**
   * **Mechanics:** Uses activation-weighted importance calibration (curated 300K–1.5M token math/code/dialogue corpora in Dynamic 2.0) to allocate bits **per-tensor and per-layer**—pinning sensitive attention projections, layer norms, embeddings, and MoE routers to `Q6_K`/`Q8_0`/`BF16` while compressing redundant FFN blocks to `IQ4_XS` / `Q4_K` / `Q3`.
   * **Empirical KLD-vs-bpw Baseline (Artefact2 `llama.cpp` study, FP16 reference):**

| GGUF Format | Avg bpw | Median KLD | 99th-Percentile (`q99`) KLD | Practical Intelligence Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Q8_0** | `~8.50` | `~0.0005` | `< 0.005` | Effectively indistinguishable from BF16; gold reference for local KLD tests. |
| **Q6_K** | `6.57` | `0.0032` | `0.0222` | Near-lossless for coding, tool-calling, and competitive math. |
| **Q5_K_M** | `5.67` | `0.0043` | `0.0368` | Strong high-fidelity sweet spot when VRAM permits. |
| **Q4_K_M** | `4.83` | `0.0075` | `0.0885` | Classic baseline; note `q99` jumps **4×** vs. `Q6_K`! |
| **IQ4_XS** | `4.32` | `0.0088` | `0.1082` | Best standard `llama.cpp` ~4-bit compression-to-quality knee (with `imatrix`). |
| **IQ3_XS** | `~3.30` | `> 0.02+` | `> 0.20+` | Danger zone for dense reasoning/coding models (triggers CoT inflation cliff). |

   *Notice the critical signal hidden by mean perplexity:* moving from `Q6_K` to `Q4_K_M` increases median KLD by 2.3× (`0.0032 → 0.0075`), but increases **`q99` tail KLD by 4.0×** (`0.0222 → 0.0885`). Those 1% high-divergence tokens are *exact* syntax delimiters, tool-call JSON keys, and critical arithmetic pivots.

3. **QAT & Native Low-Bit Formats (`Gemma 3 QAT`, `gpt-oss MXFP4`, `NVFP4`):**
   * **Gemma 3 QAT:** 5,000-step quantization-aware distillation cuts the 4-bit perplexity penalty by **>54%** vs. standard PTQ (e.g., ~0.8 vs. ~1.75 PPL delta), making `qat-q4_0` perform near-losslessly without bloated file sizes.
   * **gpt-oss Native MXFP4:** Trained/aligned natively on OCP microscaling 4-bit blocks (32 elements sharing an 8-bit exponent scale). Preserves outlier dynamic range far better than uniform INT4 grids.
   * **The RTX 5090 `NVFP4` Paradox (Prefill vs. `B=1` Decode):** On Blackwell (`sm_120`), hardware FP4 Tensor Cores crush **prefill** (**2× faster than FP8, 4× faster than BF16**, hitting 5,000–7,500+ tok/s). However, at **`B=1` decode**, block-scale lookups and kernel dimension padding (e.g., 128-token TensorRT-LLM padding) mean `NVFP4` often merely **ties or slightly trails** lean weight-only INT4 / `Q4_K_M` / `EXL3` kernels—until batch size reaches $B \ge 8$.

#### B. KV-Cache Quantization SOTA (The 2026 Inflection)

* **`Q8_0` KV Cache (`-ctk q8_0 -ctv q8_0`):** ~53% of FP16 memory (~1.9× savings). Virtually zero RULER/NIAH loss and often **faster** at 32K+ context because it halves KV memory reads (on RTX 5090 32B @ 64K ctx: makes it fit at **50.7 tok/s**). **Default safe baseline.**
* **Naive Uniform `Q4_0` KV Cache:** ~28% of FP16 memory, **but dangerous.** Keys ($K$) have sharp channel outliers that dictate attention routing; naive `Q4_0` triggers severe attention drift at 32K+ on RULER multi-hop retrieval and breaks agent tool-calling, *and* unoptimized per-token dequantization can slow `tg` decode by **30–40%** at long context.
* **Asymmetric Split (`-ctk q8_0 -ctv q4_0`):** Keeps sensitive Keys at 8-bit while compressing Values to 4-bit—recovering ~3× memory savings without catastrophic attention routing collapse when rotation kernels aren't available.
* **2026 Breakthrough — Hadamard Preconditioning & TurboQuant / PolarQuant (Google Research, ICLR/AISTATS 2026):** Applies a fast **Walsh-Hadamard random rotation** (smearing spiky KV outliers into smooth Gaussian/Beta distributions) followed by optimal Lloyd-Max vector quantization (~2.5–3.5 bits) + a 1-bit **QJL (Quantized Johnson-Lindenstrauss)** inner-product error-correction sketch. Delivers **5×–6× KV compression** with near-zero NIAH/RULER degradation and no retraining. Now landing via Hadamard-rotated low-bit KV paths in `llama.cpp`, `ExLlamaV3`, `mlx-lm`, and `vLLM`—letting a 32B dense model run **64K context at ~62.3 tok/s** on an RTX 5090 (or fit inside a 24 GB RTX 4090!).

---

## 3. Local Runtime Matrix & The Datacenter-to-Local Graveyard

### Production Local Inference Engines (2026)

| Engine | Best Hardware Target | Flagship Strengths | Weaknesses / Traps |
| :--- | :--- | :--- | :--- |
| **`llama.cpp`** | Universal (NVIDIA, Apple Silicon, AMD/Vulkan, CPU) | Native `--spec-type draft-eagle3`, MTP, `ngram-cache`, FlashAttention, Hadamard/Q8 KV, Gated DeltaNet hybrid support, `NVFP4`, Unsloth Dynamic 2.0 GGUF. | Standard `Q4_0` KV dequant overhead at long ctx; MoE hybrid offload slightly slower than `ik_llama.cpp`/`ktransformers` on CPU-bound setups. |
| **`ExLlamaV3`** | NVIDIA Consumer GPUs (100% VRAM resident) | **EXL3 (QTIP trellis)** best-in-class KLD-per-bit; blazing Marlin/CUDA prefill & decode; Hadamard/low-bit KV + FlashAttention. | NVIDIA-only; no CPU/RAM hybrid offloading for giant MoEs. |
| **`mlx-lm`** | Apple Silicon (M3/M4/M5 Max & Ultra) | `mx.compile` fused Metal decode (+75% vs uncompiled), native MXFP4 weights & quantized KV, clean speculative decoding, unified-memory zero-copy. | macOS / Apple Silicon only; long-context prefill still bounded by Metal compute on non-Ultra chips. |
| **`ik_llama.cpp`** | Hybrid GPU+CPU MoE & custom ultra-low-bit quants | `-fmoe` fused MoE kernels, `-ot` regex tensor placement, custom `IQ` repacking, strong CPU/RAM utilization. | Fork divergence from mainline `llama.cpp`; steeper flag tuning. |
| **`ktransformers`** | Single 24–48 GB GPU + High-Core AVX-512/AMX CPU | Async CPU/GPU expert deferral (`CPUInfer` + Marlin CUDA); peak hybrid throughput on 671B DeepSeek-R1/V3. | Python setup complexity; heavily dependent on multi-channel RAM + AVX-512/AMX CPU. |
| **`vLLM` / `TensorRT-LLM`** | Multi-user serving or heavy RTX 5090 prefill | Best peak prefill (TRT-LLM NVFP4), PagedAttention, continuous batching, TurboQuant KV presets. | **Slower or heavier at `B=1` local single-user** than C++/EXL3 due to scheduler/Python/padding overhead. |

### Explicitly Flagged: Datacenter Techniques & Paper-Ware That Fail Locally

1. **Continuous Batching & Disaggregated Prefill/Decode:** Solves multi-tenant queue head-of-line blocking ($B \ge 16$). At $B=1$, there is no queue—it only adds scheduler/IPC latency and VRAM fragmentation overhead.
2. **Tensor Parallelism (TP) Across Dual Consumer GPUs Over PCIe (No NVLink):** Every transformer layer requires 2 `AllReduce` syncs per token. Over consumer PCIe (without NVLink), TP latency stalls kill `B=1` speed compared to **Pipeline Parallelism / Layer Split** (unless running high batch sizes or massive MoEs where bandwidth scaling outweighs sync latency).
3. **FP8 Weight + Activation GEMM (`W8A8`) for `B=1` Decode:** In datacenters, FP8 doubles Tensor Core TFLOPS for high-batch compute-bound serving. At `B=1` local decode, `W8A8` moves **2× more bytes per weight** than `W4A16` (4-bit weight-only), making it **~2× slower** than 4-bit quantization!
4. **Unstructured Weight Pruning & "50% FLOP Reduction" Papers:** Removing 50% of weights irregularly still requires reading dense memory blocks or index bitmasks—yielding **0% or negative wall-clock `tg` speedup** on real CUDA/Metal kernels unless mapped to hardware 2:4 sparsity (which still hurts intelligence more than 4-bit EXL3/QAT).
5. **Naive Dynamic Token/KV Eviction (H2O, StreamingLLM, SnapKV) for Coding/Agents:** Impressive on chat perplexity, catastrophic for agentic coding or multi-file RAG where a single evicted variable definition or tool schema causes silent hallucination.

---

## 4. Interrogating "Maintains Intelligence" & The Composability Matrix

### Four Silent Intelligence Failure Modes (Missed by Perplexity & MMLU)

1. **Chain-of-Thought (CoT) Token Length Inflation (The Reasoning Tax):**
   Empirical studies on DeepSeek-R1 distills, QwQ, and Qwen3 reasoning models prove that aggressive PTQ—especially **3-bit (`INT3`/AWQ/IQ3)**, or even **4-bit on smaller 1.5B–7B models**—triggers **"overthinking" loops** (*"wait"*, *"but"*, redundant verification). On MATH-500, 3-bit PTQ expanded average CoT traces from **~5K to >23K tokens (4.5×)** while also dropping accuracy.
   * **The True Speed Metric:**
     $$\text{Effective Task Speed} \;=\; \frac{\text{Measured tok/s}}{\text{Token Inflation Ratio } (N_{\text{quant}} / N_{\text{BF16}})}$$
     A 3-bit quant running 1.35× faster in `tok/s` that thinks 2.5× longer is actually **1.85× slower in wall-clock time-to-solution**.
2. **Tail-Token (`q99` KLD) Cliff in Coding & Tool Calling:** Syntax tokens (`}`, `]`, indentation, exact JSON schema keys) live in low-entropy spikes where `q99` KLD jumps 4× faster than median KLD—causing broken diffs or malformed tool arguments even when prose reads fluently.
3. **Model-Size Fragility Curve:** Redundancy buffers quantization noise. **32B–70B+ models** survive 4-bit (`EXL3 4.0` / `Dynamic 2.0 Q4` / `Q4_K_M`) with <1% reasoning drop; **1.5B–8B models** lose noticeable math/code accuracy below `Q6_K` unless trained with QAT (like Gemma 3 QAT) or native MXFP4.
4. **Long-Context Multi-Hop Collapse (RULER):** Uniform `Q4_0` KV cache looks clean on 4K perplexity but collapses at 32K–128K on multi-hop variable tracking and needle aggregation.

---

### Composability Matrix: What Stacks Cleanly vs. What Interferes

| Combination | Stacks Cleanly? | Mechanics & Real Local Behavior |
| :--- | :---: | :--- |
| **4-bit Weight Quant (`EXL3`/`Q4_K_M`/`MXFP4`) + EAGLE-3 / MTP / Draft Speculation** | **YES (Multiplicative)** | **Highest-leverage dense local stack.** Quantization shrinks bytes read (~3× vs FP16); lossless speculation multiplies $\tau_{\text{step}}$ (1.5×–2.2×) $\to$ **4.5×–6.5× net speedup**. *Caveat:* Quantize draft or verify acceptance $\alpha$ stays >70% (extreme sub-3-bit target drift lowers $\alpha$). |
| **Dense / Hybrid Model + `Q8_0` or Hadamard/TurboQuant KV + FlashAttention** | **YES (Multiplicative at Long Ctx)** | Eliminates the long-context bandwidth wall and VRAM cliff with near-zero RULER loss. |
| **Coding/RAG Workload + `ngram-cache` Prompt Lookup + Any Fast Quant** | **YES (Zero VRAM)** | Free 1.5×–6× boost on file edits and structured diffs; auto-fallback/disable on pure creative writing if acceptance drops below 50%. |
| **Ultra-Sparse MoE (e.g., top-8/128) + Naive Speculative Decoding ($K \ge 5$)** | **CONFLICT (Trap!)** | **The "Union of Experts" Trap:** Verifying $K$ candidate tokens activates the *union* of distinct experts routed across all $K$ tokens, inflating memory reads by **2×–3×** and wiping out MoE sparsity—frequently causing a **net slowdown (up to 1.5× slower)**. *Fix:* Keep draft length tiny ($K=2\text{–}3$), use native 1–2 step MTP, or routing-aware / budgeted verification (*MoE-Spec*, *EcoSpec*). |
| **Hybrid CPU/GPU MoE Offload + Naive Speculative Decoding** | **SEVERE CONFLICT** | Amplifies PCIe/DDR5 expert-fetch contention and stalls unless using speculative expert prefetching (*SP-MoE* / *MoE-SpeQ*). |
| **Hybrid SSM / Gated DeltaNet + Prefix Caching or Speculative Decoding** | **ENGINE-DEPENDENT TRAP** | Recurrent states mutate **in-place** (unlike sliceable KV caches). Speculative rejection or prefix branching requires explicit **state checkpointing & rollback** (e.g., `llama.cpp` recurrent slot tracking `n_rs_seq`). Older engines or naive wrappers suffer silent output corruption or full-prompt recompute. |
| **Naive `Q4_0` KV Cache + Long Context (32K+) + Coding/Reasoning** | **CONFLICT** | Both degrades RULER/tool-calling accuracy *and* imposes 30–40% dequant decode overhead in unoptimized paths. Use `Q8_0` KV or Hadamard/TurboQuant KV instead. |

---

## 5. Falsifiable Local Verification Protocol

Do not trust blog charts or "feels fast" impressions. Run this 4-gate protocol on your own hardware to prove a speedup is physically real and intelligence-preserving.

### Gate 1: Roofline & MBU% Sanity Check
Measure isolated `pp` and `tg` across context depths (`0` vs `32K`) using `llama-bench` (or `mlx_lm.benchmark`):

```bash
# Separate prompt processing (pp) and decode (tg) at short and deep context
llama-bench -m model-quant.gguf -fa 1 -ctk q8_0 -ctv q8_0 \
  -p 512,4096 -n 128 -d 0,8192,32768 -r 3
```

Compute your **Memory Bandwidth Utilization (MBU%)**:
$$\text{MBU\%} = \frac{\text{Measured } \texttt{tg} \text{ tok/s} \times (\text{Active Weight GB} + \text{KV GB at depth } d)}{\text{Hardware Peak BW (GB/s)}} \times 100$$

* **Pass (Dense):** **70–88% MBU** $\to$ your backend/kernels are saturated; further speed requires fewer bytes or speculative decoding.
* **Pass (Ultra-Sparse MoE):** **45–65% MBU** (due to routing/gather overhead).
* **Fail (< 40% MBU):** Something is broken—check for silent PCIe/CPU layer spill (`nvidia-smi dmon` / `powermetrics`), missing FlashAttention, uncompiled MLX loop, or thermal throttling.
* **Physics Impossible (> 100% MBU without speculation):** Your active-bytes estimate is wrong, KV cache is being evicted/truncated, or cached/speculative tokens are inflating the count.

### Gate 2: Distribution Fidelity Gate (`KLD` against `Q8_0` / `BF16`)
Perplexity alone hides tail collapse. Measure **mean and `q99` KL-Divergence** directly in `llama.cpp` against a `BF16` or `Q8_0` reference:

```bash
# 1. Generate reference logit baseline once (BF16 or Q8_0 if BF16 won't fit)
llama-perplexity -m model-Q8_0.gguf -f wiki.test.raw \
  --kl-divergence-base ref_q8.kld -c 2048

# 2. Score your candidate quant & KV cache settings against the reference
llama-perplexity -m model-candidate.gguf -fa 1 -ctk q8_0 -ctv q8_0 \
  --kl-divergence-base ref_q8.kld --kl-divergence -c 2048
```

* **Pass (Near-Lossless Tier):** Mean/Median KLD **`< 0.010`**, `q99` KLD **`< 0.10`**.
* **Warning (Acceptable for chat, risky for hard code/math):** Median KLD `0.010–0.025`, `q99` `0.10–0.18`.
* **Fail (Likely silent reasoning/syntax degradation):** Median KLD **`> 0.025`** or `q99` **`> 0.20`**.

### Gate 3: Brittle Task + Zero-Inflation A/B Gate (The Reasoning & Long-Context Check)
Run a fixed, deterministic (`temp=0`, fixed seed) 20–50 prompt local suite covering **(a)** hard coding/diff edits, **(b)** multi-step math/logic, and **(c)** 32K-context needle/multi-hop retrieval (e.g., a RULER subset) on both **Reference (`Q8_0` / `FP16` KV)** and **Optimized Candidate**:

| Verification Metric | Pass Threshold (Truly Quality-Preserving) | What a Failure Proves |
| :--- | :--- | :--- |
| **Exact-Match / Pass@1 Delta** | $\le 1\text{–}2\%$ drop (within statistical noise) | Quantization or KV compression broke multi-step reasoning or syntax. |
| **CoT Token Inflation Ratio** ($N_{\text{opt}} / N_{\text{ref}}$) | **`0.95 – 1.10`** | If $> 1.20$, quantization noise is inducing overthinking loops; compute **Wall-Clock Seconds-to-Solution**, not raw `tok/s`. |
| **32K+ Retrieval / Tool-Call Pass Rate** | **Zero drop** vs. `FP16`/`Q8_0` KV | KV cache quantization (`Q4_0`) or hybrid state rollback is corrupting long-context recall. |

### Gate 4: Speculative Acceptance & Net Wall-Clock Gate
When enabling EAGLE-3, MTP, draft-model, or `ngram-cache` speculation on `llama-server` / `mlx-lm`:
* Verify **acceptance rate $\alpha > 50\%$** (ideally $>70\%$ for EAGLE-3/MTP) and **mean accepted tokens/step $\tau_{\text{step}}$** on *your actual workload* (not synthetic repeated prompts).
* Verify **net `tg` tok/s** strictly beats the identical non-speculative baseline *at your real working context length* (e.g., 16K–32K)—specifically catching the **MoE Union-of-Experts** regression where verification cost exceeds acceptance gain.
