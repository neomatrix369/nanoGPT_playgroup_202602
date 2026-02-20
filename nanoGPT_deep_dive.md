# nanoGPT Deep Dive

A comprehensive walkthrough of the nanoGPT codebase — from core concepts to GPU-level details.

---

## Level 1: The Core and Its Layers

nanoGPT is a **minimal, from-scratch GPT-2 implementation** by Andrej Karpathy. The whole thing is remarkably small — two main files doing all the real work. Here's how it's structured:

### The Core: Next-Token Prediction

The entire project exists to do one thing: **given a sequence of tokens, predict the next one**.

```
Input:  "The cat sat on the" → [464, 3797, 3332, 319, bloc262]
Output: probability distribution over ~50,000 possible next tokens
        → "mat" has high probability, "quantum" has low probability
```

That's it. Everything else is infrastructure to make this work well.

### The Architecture (Concentric Layers)

```
┌─────────────────────────────────────────────────────────┐
│  Config Layer     config/*.py, configurator.py          │
│  ┌───────────────────────────────────────────────────┐  │
│  │  Data Layer      data/*/prepare.py                │  │
│  │  ┌─────────────────────────────────────────────┐  │  │
│  │  │  Training Loop    train.py                  │  │  │
│  │  │  ┌───────────────────────────────────────┐  │  │  │
│  │  │  │  THE MODEL     model.py               │  │  │  │
│  │  │  │                                       │  │  │  │
│  │  │  │  Token embed + Position embed         │  │  │  │
│  │  │  │       ↓                               │  │  │  │
│  │  │  │  N × [Attention → MLP] blocks         │  │  │  │
│  │  │  │       ↓                               │  │  │  │
│  │  │  │  Linear head → next token probs       │  │  │  │
│  │  │  └───────────────────────────────────────┘  │  │  │
│  │  └─────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────┘  │
│  Inference Layer    sample.py                           │
└─────────────────────────────────────────────────────────┘
```

### Layer by Layer

**1. The Model** — `model.py` (the heart)

The `GPT` class at line 118. A token goes through:

- **Embedding** (lines 127-128): convert token IDs → vectors, add position info
- **Transformer blocks** (line 130): 12 repeated layers, each doing attention + feed-forward
- **Output head** (line 133): convert final vectors → probabilities over vocabulary

The key insight: `CausalSelfAttention` (line 29) is what makes this a *language* model — each token can only look at tokens *before* it (causal mask), so it learns to predict forward.

**2. The Training Loop** — `train.py` (the engine)

A `while True` loop starting at line 255 that repeats:

- Grab a batch of text → feed it in → compute how wrong the predictions were (loss) → adjust weights
- `torch.compile(model)` at line 208 — is a PyTorch 2.0 optimization that JIT-compiles the model's Python code into fused GPU kernels for faster execution

**3. The Data Layer** — `data/*/prepare.py`

Each dataset (Shakespeare, OpenWebText, your custom math/phrack data) has a `prepare.py` that tokenizes raw text into `.bin` files of integer token IDs. The training loop reads these with `np.memmap` (line 120) — no fancy dataloader, just random slices of a binary file.

**4. The Config Layer** — `config/*.py` + `configurator.py`

Config files override defaults in train.py. The `exec(open('configurator.py').read())` at line 77 is a clever hack — it lets you override any variable from the command line or config file without argparse.

**5. Inference** — `sample.py`

Loads a trained checkpoint, feeds in a prompt, and autoregressively generates tokens one at a time using the `generate()` method at model.py line 306.

---

## Level 2: How It Actually Works

### The Forward Pass (What Happens to a Single Token)

Tracing a concrete example through `model.py`. Say you feed in `"the cat"` — 2 tokens.

```
"the cat" → tokenizer → [1169, 3797]

Step 1: Embeddings (lines 177-179)
┌──────────┐    ┌──────────┐
│ token IDs │    │ position │
│ [1169,    │    │ [0, 1]   │
│  3797]    │    │          │
└─────┬─────┘    └─────┬────┘
      ↓                ↓
  wte lookup       wpe lookup        ← both are just table lookups
  (50304×768)      (1024×768)          into learned weight matrices
      ↓                ↓
      └──── ADD ───────┘
             ↓
      [2 × 768] tensor               ← 2 tokens, each a 768-dim vector
```

The position embedding is crucial — without it, "cat the" and "the cat" would look identical to the model. The positions are *learned*, not hardcoded (unlike newer models that use rotary embeddings).

### Inside a Transformer Block

Each `Block` at model.py:94-106 does two things with **residual connections**:

```
x ──→ LayerNorm ──→ Attention ──→ ADD ──→ LayerNorm ──→ MLP ──→ ADD ──→ output
│                                  ↑    │                        ↑
└──────────────────────────────────┘    └────────────────────────┘
         skip connection                     skip connection
```

Those skip connections (the `x = x + self.attn(...)` pattern on line 104) are what let you stack 12, 24, or 48 layers deep without the gradients vanishing. The original input information has a direct highway through the network.

### Attention: The Core Mechanic

`CausalSelfAttention` at model.py:29-76 is where the actual "thinking" happens.

```python
# Line 56: One matrix multiply produces Q, K, V for ALL heads at once
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
```

This is an efficiency trick. Instead of 3 separate linear layers, it's one `(768 → 2304)` projection, then split three ways. Each of Q, K, V is then reshaped into multiple heads:

```
For GPT-2 (124M): 12 heads, each 64-dim (12 × 64 = 768)

Q, K, V each: (batch, seq_len, 768) → (batch, 12_heads, seq_len, 64)
```

Then attention computes: **"for each token, how much should I attend to every previous token?"**

```
Attention scores = Q × K^T / sqrt(64)

For "the cat sat":
              the   cat   sat
    the    [ 0.8   -inf  -inf ]    ← "the" can only see itself
    cat    [ 0.3    0.7  -inf ]    ← "cat" sees "the" and itself
    sat    [ 0.1    0.4   0.5 ]    ← "sat" sees everything before it

The -inf values (line 68) are the CAUSAL MASK — this is what makes it
autoregressive. After softmax, -inf → 0 probability.
```

The 12 heads learn different "attention patterns" — one head might learn syntax (attending to the subject), another might learn proximity (attend to recent tokens), etc. You don't control this — it emerges from training.

Line 62-64 shows the flash attention path — same math, but the CUDA kernel fuses the operations to avoid materializing the full `(seq_len × seq_len)` attention matrix in GPU memory. This is a massive speedup for long sequences.

### The MLP: Where Knowledge Lives

After attention decides *what information to gather*, the `MLP` at model.py:78-92 processes it:

```
768 → 3072 (expand 4×) → GELU activation → 3072 → 768 (project back)
```

The 4x expansion is where the model stores factual knowledge. Research suggests attention handles routing/pattern-matching, while MLPs act as key-value memories for facts.

### The Training Loop: What's Actually Happening

In `train.py`, the `while True` loop (line 255) has some non-obvious mechanics:

**Gradient accumulation** (lines 292-301): The effective batch size is `gradient_accumulation_steps × batch_size`. With defaults, that's `40 × 12 = 480` sequences per "logical step". The loss is divided by `gradient_accumulation_steps` (line 301) so gradients scale correctly. This lets you simulate huge batches on limited GPU memory.

**Mixed precision** (lines 196, 299): `torch.amp.autocast` (line 112) runs the forward pass in bfloat16/float16 for speed, while the `GradScaler` (line 196) keeps the backward pass numerically stable. The optimizer weights stay in float32 — only the compute is reduced precision.

**The learning rate schedule** (lines 231-242):

```
LR
 ↑
 │        ╱‾‾‾‾‾‾‾‾‾‾‾‾╲
 │       ╱                ╲
 │      ╱                  ╲───────── min_lr
 │     ╱
 │    ╱
 └───╱──────────────────────────────→ iterations
     warmup    cosine decay    flat
     (2000)    (to 600K)
```

Warmup prevents early instability (randomly initialized weights + large LR = divergence). Cosine decay follows the Chinchilla scaling laws — gradual cooldown helps the model settle into a good minimum.

`**torch.compile**` — line 208: PyTorch traces the Python model code and compiles it into optimized GPU kernels using TorchDynamo + TorchInductor. It fuses operations (e.g., LayerNorm + dropout become one kernel), eliminates Python overhead, and optimizes memory access patterns. The first iteration is slow (compilation), but subsequent iterations are significantly faster. The `unoptimized_model` reference on line 207 is kept so checkpointing can access the original weights.

### Key Tradeoffs in This Codebase


| Decision                            | Tradeoff                                                                                                  |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `np.memmap` data loading (line 120) | Simple + low memory, but no shuffling across epochs and no data augmentation                              |
| Weight tying (line 138)             | Fewer params + better generalization, but input/output embeddings must share the same space               |
| `vocab_size=50304` (line 111)       | Padded to multiple of 64 for GPU tensor core alignment — wastes ~47 embedding rows but matmuls are faster |
| No bias by default (line 56)        | Slightly fewer params, slightly better training — a post-GPT-2 finding                                    |


### What to Watch When Debugging

- **Loss goes to NaN**: Usually mixed precision issues. Check if `GradScaler` is helping. Try `dtype='float32'`.
- **Loss plateaus early**: Learning rate too low, or batch size too small for the data.
- **Val loss diverges from train loss**: Overfitting. Increase `dropout`, reduce model size, or get more data.
- **MFU (line 325-326)**: If below ~30% on an A100, something is bottlenecked — likely data loading or CPU-GPU sync.

---

## Level 3: The Senior Engineer Perspective

### Memory: Where Every Byte Goes

During training, GPU memory isn't just the model weights. For a GPT-2 124M model:

```
Component                          Memory
─────────────────────────────────────────────
Model weights (float32)            ~500 MB
Optimizer state (AdamW)           ~1000 MB    ← 2x model size (momentum + variance)
Gradients                          ~500 MB
Activations (per micro-batch)     ~2-8 GB     ← THIS is the bottleneck
─────────────────────────────────────────────
Total                             ~4-10 GB depending on batch/seq length
```

Activations scale with `batch_size × block_size × n_embd × n_layer`. That's why gradient accumulation exists — you run small micro-batches (keeping activations small) but accumulate gradients across many steps to simulate a large batch.

The attention layer is the worst offender. Without flash attention, it materializes an `(seq_len × seq_len)` matrix **per head, per layer, per batch element**. For block_size=1024 with 12 heads:

```
Standard attention: 1024 × 1024 × 12 × batch_size × 4 bytes × n_layer
                    = ~600 MB per batch element at float32

Flash attention:    O(seq_len) memory — never materializes the full matrix
                    Streams blocks through SRAM instead of HBM
```

This is why line 62 checks for flash attention — it's not just faster, it fundamentally changes the memory scaling from O(n²) to O(n).

### `torch.compile` — What's Actually Happening Under the Hood

When line 208 runs `torch.compile(model)`, three systems kick in:

```
Python model code
       ↓
  TorchDynamo          ← Intercepts Python bytecode, captures the
       ↓                  computation graph (which ops, what shapes)
  AOTAutograd          ← Pre-computes the backward pass graph at
       ↓                  compile time (normally done at runtime)
  TorchInductor        ← Generates optimized Triton/CUDA kernels
       ↓
  Fused GPU kernels    ← What actually runs on the GPU
```

Concrete example of what fusion does inside a `Block`:

```
BEFORE compile (7 GPU kernel launches):
  1. LayerNorm weight multiply
  2. LayerNorm bias add
  3. Linear projection (c_attn)
  4. Split into Q, K, V
  5. Attention matmul
  6. Dropout
  7. Output projection

AFTER compile (~2-3 fused kernels):
  1. [LayerNorm + Linear + Split] fused
  2. [Attention] (flash attention is already optimized)
  3. [Dropout + Output projection] fused
```

Each kernel launch has overhead (~5-10 microseconds). Across 12 layers × thousands of iterations, fusion saves substantial wall-clock time. The bigger win is **memory bandwidth** — fused ops keep intermediate values in fast SRAM (20 TB/s) instead of writing them back to HBM (2 TB/s) between operations.

The tradeoff: first iteration compiles for ~60 seconds, and `torch.compile` can be brittle with dynamic shapes or Python control flow. nanoGPT's fixed shapes make it an ideal candidate.

### Weight Initialization: Why It Matters

The initialization at model.py:141-145 looks simple but is carefully tuned:

```python
# Standard init: N(0, 0.02) for all weights
torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

# Special scaled init for residual projections:
torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))
```

That `1/sqrt(2*n_layer)` scaling on `c_proj` weights is from the GPT-2 paper. The reasoning: each block has **two** residual additions (attention + MLP). After `n_layer` blocks, the variance of activations would explode as `O(n_layer)` without this scaling. The factor of 2 accounts for the two residual paths per block. This keeps the output variance roughly constant regardless of depth.

### Weight Tying: Elegant Parameter Sharing

Line 138: `self.transformer.wte.weight = self.lm_head.weight`

```
Input:  token ID → wte → 768-dim vector    (embedding)
Output: 768-dim vector → lm_head → logits   (un-embedding)

These share the SAME weight matrix, just used in opposite directions.
```

Why this works: if "cat" maps to vector `[0.3, -0.1, ...]` in embedding space, then a hidden state near `[0.3, -0.1, ...]` should predict "cat" with high probability. The same matrix encodes both directions of the mapping. This saves ~38M parameters (768 × 50304) and acts as a regularizer — the model is forced to keep its internal representations aligned with the token embedding space.

### Weight Decay: Not What It Sounds Like

The `configure_optimizers` method at model.py:263-287 splits parameters into two groups:

```python
decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]   # matrices
nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]  # biases, LayerNorm
```

Weight decay on matrices penalizes large weights, pushing toward simpler solutions. But you don't decay biases and LayerNorm params because:

- **Biases** are shift parameters — decaying them toward zero removes the model's ability to represent offsets
- **LayerNorm** parameters control normalization scale/shift — decaying them fights the normalization itself

AdamW (not Adam) is used because it **decouples** weight decay from the gradient. Classic Adam applies decay inside the gradient update (L2 regularization), which interacts badly with adaptive learning rates. AdamW applies decay directly to weights after the Adam step — mathematically different and empirically better.

### Scaling Laws: Why Architecture Choices Matter

nanoGPT defaults map to known scaling relationships:

```
Chinchilla-optimal training:
  Tokens ≈ 20 × Parameters

  GPT-2 124M → needs ~2.5B tokens for optimal training
  OpenWebText ≈ 9B tokens → actually over-provisioned for 124M

  If you see val loss still dropping at max_iters, you have
  more data than model capacity. Scale up the model.
  If val loss diverges from train loss early, opposite problem.
```

The learning rate schedule (line 231-242) follows Chinchilla too — `lr_decay_iters ≈ max_iters` means the cosine decay covers the entire training run, reaching `min_lr ≈ learning_rate/10` at the end.

### What Modern Architectures Do Differently

nanoGPT implements GPT-2 (2019). Here's what's changed since:


| GPT-2 (this code)                      | Modern (LLaMA, etc.)             | Why                                                                                                       |
| -------------------------------------- | -------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Learned position embeddings (line 128) | RoPE (Rotary Position Embedding) | Generalizes to longer sequences than trained on                                                           |
| Pre-LayerNorm                          | RMSNorm                          | Simpler, faster, empirically equivalent                                                                   |
| GELU activation (line 83)              | SwiGLU                           | ~1% better loss for same compute                                                                          |
| Multi-head attention                   | Grouped-Query Attention (GQA)    | Shares K,V across head groups — faster inference, same quality                                            |
| No KV-cache in generate()              | KV-cache                         | `generate()` at line 306 recomputes all positions every step — O(n²) for n tokens. KV-cache makes it O(n) |


That last one is visible in the code. Look at model.py:314:

```python
idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
```

Every generation step re-processes the entire sequence. A KV-cache would store the key/value tensors from previous positions and only compute the new token. For a 1024-token generation, that's ~1024x less attention compute.

### Production Pitfalls

- **The `exec` on line 77 of train.py**: `exec(open('configurator.py').read())` is a security risk in any production context — it executes arbitrary Python. Fine for research, not for serving.
- **No data shuffling**: `get_batch` (line 116) samples random positions but recreates the memmap each call. Over long training runs, some sequences get sampled more than others. True shuffling would require an epoch-based approach.
- **Checkpoint size**: The checkpoint saves both model and optimizer state. For GPT-2 124M, that's ~1.5GB per checkpoint. The optimizer state is 2x the model — if you only need inference, strip it.
- **DDP gradient sync** (line 298): The `require_backward_grad_sync` toggle is a pragmatic hack that avoids the `model.no_sync()` context manager. It works, but it's reaching into DDP internals — could break across PyTorch versions.

---

## Key Concepts

### Block Size

The **maximum sequence length** the model can process — the "context window."

```
block_size = 1024  →  the model sees up to 1024 tokens at a time
```

It shows up in three places doing different jobs:

1. **Model architecture** — model.py:128: Creates a learned position embedding for each possible position `[0..1023]`. The model literally has no representation for position 1025, so it can't process sequences longer than `block_size`.
2. **Attention mask** — model.py:49: The causal mask is a `block_size × block_size` lower-triangular matrix. This defines the maximum "who can attend to whom" grid.
3. **Data loading** — train.py:123-125: Each training example is a slice of exactly `block_size` tokens from the dataset, with the target shifted by one:

```
data:   [The, cat, sat, on, the, mat, and, ...]
x:      [The, cat, sat, on, the, mat]      ← block_size = 6
y:      [cat, sat, on, the, mat, and]      ← shifted by 1
```

The model learns to predict every next token simultaneously across all positions in the block.

**Why 1024?** That's GPT-2's original context window. Larger = more context for the model to reason over, but memory scales quadratically with attention (`1024² ≈ 1M` vs `2048² ≈ 4M` attention entries). Char-level configs use smaller values (256) since characters carry less information per token than BPE subwords.

### Batch Size

The number of **independent sequences** processed in parallel per forward pass.

```
batch_size = 12  →  12 separate block_size-length sequences at once
```

Look at train.py:123-124:

```python
ix = torch.randint(len(data) - block_size, (batch_size,))  # 12 random starting positions
x = torch.stack([...])  # shape: (12, 1024) — 12 sequences of 1024 tokens
```

**Why not just one sequence at a time?** GPUs are massively parallel processors. Processing 1 sequence leaves 99% of the GPU idle. Batching fills the GPU's compute units. The tradeoff is memory — each sequence in the batch carries its own activations through all 12 layers.

**Effective batch size** is actually much larger. Line 48 and 101:

```
gradient_accumulation_steps = 40
effective_batch = 40 × 12 = 480 sequences
tokens_per_iter = 480 × 1024 = 491,520 tokens per weight update
```

The model does 40 forward/backward passes, accumulates the gradients, *then* updates weights once. Same math as a batch of 480, but fits in GPU memory.

**Why it matters for training dynamics**: Larger effective batch → more stable gradient estimates → you can use a higher learning rate. Too small and gradients are noisy, training is erratic. Too large and you waste compute — diminishing returns past a certain point. The 480-sequence effective batch is tuned for GPT-2 124M on OpenWebText.

---

## Training Loop Deep Dive

### Optimizer Settings (lines 57-63)

```python
learning_rate = 6e-4    # how big each weight update step is
weight_decay = 1e-1     # penalizes large weights (regularization)
beta1 = 0.9             # momentum — "remember 90% of previous gradient direction"
beta2 = 0.95            # variance — "remember 95% of previous gradient magnitude"
grad_clip = 1.0         # cap gradient norm to prevent explosions
```

`**grad_clip**` is the safety net. Occasionally a bad batch produces a massive gradient that would blow up the weights. Line 308-309 clips the total gradient norm to 1.0 — the direction is preserved, but the step size is capped. Without this, training can diverge in a single step and never recover.

`**beta1`/`beta2**` control AdamW's memory. The optimizer doesn't just look at the current gradient — it maintains a running average of recent gradients (beta1) and their magnitudes (beta2). The 0.95 for beta2 (vs the typical 0.999 default) means it adapts faster to changing gradient scales, which matters for transformer training where loss landscapes are noisy.

### The `init_from` Modes (lines 149-188)

Three ways to start training:

```
'scratch'          → Random weights, train from nothing
                     Uses your n_layer/n_head/n_embd settings

'resume'           → Load a checkpoint from out_dir, continue where you left off
                     Restores model weights + optimizer state + iter_num

'gpt2'             → Download OpenAI's pretrained GPT-2 weights
'gpt2-medium'        and fine-tune from there
'gpt2-large'         (this is what finetune_shakespeare.py does)
'gpt2-xl'
```

The resume path has a quirk at train.py:174-177 — it strips `_orig_mod.` prefixes from checkpoint keys. That's because `torch.compile` wraps the model, and if you saved a compiled model's state_dict, the keys get that prefix. This lets you resume regardless of whether the previous run used `compile`.

### DDP: Multi-GPU Training (lines 82-101)

```
Single GPU:     python train.py
Multi-GPU:      torchrun --nproc_per_node=4 train.py
```

When you use `torchrun`, it launches N processes (one per GPU). Each process:

- Gets a different `RANK` (0, 1, 2, 3)
- Loads the same model on its assigned GPU
- Processes **different** data (different `seed_offset` at line 91)
- Computes gradients independently
- Syncs gradients across all GPUs before the weight update

Line 94-95 is the clever part:

```python
gradient_accumulation_steps //= ddp_world_size
```

If you have 4 GPUs, each does 10 accumulation steps instead of 40 — same effective batch size, 4x faster.

### The Eval Loop (lines 215-228)

```python
@torch.no_grad()        # ← no gradients needed, saves memory
def estimate_loss():
    model.eval()        # ← disables dropout
    for split in ['train', 'val']:
        for k in range(eval_iters):   # average over 200 batches
```

**Why average over 200 batches?** A single batch's loss is noisy. Averaging 200 random samples gives a stable estimate. This runs every `eval_interval` (2000) steps. The val loss tells you if you're overfitting — if train loss drops but val loss rises, the model is memorizing rather than learning.

### Mixed Precision (lines 111-112, 196)

```python
ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype)
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
```

**bfloat16** (default on modern GPUs): 1 sign bit, 8 exponent bits, 7 mantissa bits. Same range as float32 but less precision. No scaler needed — the wide exponent range prevents underflow.

**float16**: 1 sign bit, 5 exponent bits, 10 mantissa bits. More precise than bf16 but narrower range. Small gradients can underflow to zero, so `GradScaler` multiplies the loss by a large factor before backward (keeping tiny gradients representable), then divides gradients back down before the optimizer step.

```
                 Range          Precision     Needs GradScaler?
float32:    ±3.4 × 10³⁸       ~7 digits          No
bfloat16:   ±3.4 × 10³⁸       ~3 digits          No
float16:    ±6.5 × 10⁴        ~4 digits          Yes
```

### The Logging Line Everyone Skips (line 327)

```python
print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
```

**MFU (Model FLOPs Utilization)** at model.py:289-303 tells you how efficiently you're using the GPU. It compares actual throughput to the theoretical peak of an A100 (312 TFLOPS). Typical values:

- **>50%**: Excellent — you're GPU-bound, which is ideal
- **30-50%**: Good for smaller models
- **<30%**: Something is bottlenecking — data loading, CPU-GPU sync, or small batch sizes leaving the GPU underutilized

---

## Data Preparation & Tokenization

### BPE vs Char-Level

The repo has both approaches side by side.

**Char-level** — `data/shakespeare_char/prepare.py`:

```
"Hello" → ['H','e','l','l','o'] → [20, 43, 50, 50, 53]
vocab_size = 65 (just the unique characters in Shakespeare)
1,115,394 characters → 1,003,854 training tokens (almost 1:1)
```

**BPE (Byte-Pair Encoding)** — `data/shakespeare/prepare.py`:

```
"Hello" → ['He', 'llo'] → [1544, 18798]
vocab_size = 50,257 (GPT-2's learned subword vocabulary)
same text → 301,966 training tokens (3.3x fewer)
```

The tradeoff:

```
                    Char-level              BPE
─────────────────────────────────────────────────────
Vocab size          ~65                     ~50,000
Tokens per word     ~5                      ~1.5
Sequence needed     Long (more chars)       Short (fewer tokens)
Model size          Tiny (small vocab)      Large (big embedding table)
What it learns      Spelling, syntax        Words, phrases, semantics
Good for            Small experiments        Real language modeling
```

With char-level and `block_size=256`, the model sees ~256 characters — maybe 40-50 words of context. With BPE and `block_size=1024`, it sees ~750 words. BPE packs far more *meaning* per token position.

---

## Generation & Sampling — sample.py

`sample.py` loads a checkpoint and generates text using `model.generate()` at model.py:306-330. Two knobs control the output:

### Temperature (line 318 of model.py)

```python
logits = logits[:, -1, :] / temperature
```

```
temperature = 0.1  →  Very confident, repetitive, "safe" text
temperature = 1.0  →  Raw model probabilities (as trained)
temperature = 2.0  →  Flattened distribution, chaotic/creative

Example — next token probabilities for "the cat sat on the ___":
                temp=0.1        temp=1.0        temp=2.0
  "mat"         0.95            0.40            0.20
  "floor"       0.04            0.25            0.18
  "roof"        0.005           0.10            0.14
  "moon"        0.000001        0.02            0.10
```

Dividing logits by a small number makes big logits *bigger* and small ones *smaller* — sharpening the distribution. Dividing by a large number flattens everything toward uniform.

### Top-k (line 320-322 of model.py)

```python
if top_k is not None:
    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
    logits[logits < v[:, [-1]]] = -float('Inf')
```

With `top_k=200`, only the 200 most probable tokens survive. Everything else gets `-inf` → 0 probability after softmax. This prevents the model from ever sampling extremely unlikely tokens (gibberish). It's a safety net that truncates the long tail of the distribution.

---

## The Configurator Hack

`configurator.py` — Karpathy calls it "probably a terrible idea" in the docstring.

```bash
# Pass a config file, then override specific values:
python train.py config/train_shakespeare_char.py --batch_size=32
```

It works because of the `exec()` at train.py:77. At that point, all the default variables (batch_size, learning_rate, etc.) are already defined as globals. The configurator:

1. Runs any config file argument — which just reassigns those globals
2. Parses `--key=value` arguments and overwrites globals directly
3. Type-checks against the existing value (`assert type(attempt) == type(globals()[key])`)

No argparse, no config classes, no YAML. The entire config system is 30 lines. The tradeoff: zero discoverability (no `--help`), no validation beyond type matching, and `exec()` runs arbitrary Python.

---

## Loss Function & Perplexity

At model.py:187:

```python
loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
```

Cross-entropy loss measures: **"how surprised was the model by the actual next token?"**

```
If model predicts "mat" with 90% confidence and the answer IS "mat":
  loss = -log(0.9) = 0.105  (low — good prediction)

If model predicts "mat" with 1% confidence and the answer IS "mat":
  loss = -log(0.01) = 4.6   (high — bad prediction)
```

**Perplexity** = `e^loss`. If loss = 4.0, perplexity = ~55, meaning the model is "as confused as if it were choosing uniformly among 55 tokens." For GPT-2 on OpenWebText, good perplexity is ~20-30. For char-level Shakespeare, you might see loss ~1.0 (perplexity ~2.7) — there are only 65 possible characters and English is highly predictable.

---

## crop_block_size — Model Surgery

model.py:195-204 — Used when you load a pretrained model (block_size=1024) but want to fine-tune with a smaller context:

```python
self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
```

It literally slices the position embedding table and the attention mask. Positions 0-255 keep their learned values; positions 256-1023 are discarded. This works because position 42 means the same thing whether the max is 256 or 1024. You can't go the other direction (expand) — the model has no learned weights for positions it's never seen.

---

## Custom Configs & Datasets

All four char-level configs share the same "baby GPT" architecture:

```
                    Shakespeare   Phrack   Math    Python   Finetune-Shakespeare
────────────────────────────────────────────────────────────────────────────────
n_layer             6             6        6       6        12 (GPT-2's)
n_head              6             6        6       6        12
n_embd              384           384      384     384      768
params              ~10M          ~10M     ~10M    ~10M     ~124M
block_size          256           256      256     256      1024
batch_size          64            64       64      64       1
grad_accum          1             1        1       1        32
effective_batch     64            64       64      64       32
max_iters           5000          5000     5000    5000     20
dropout             0.2           0.2      0.2     0.2      0.0 (pretrained)
learning_rate       1e-3          1e-3     1e-3    1e-3     3e-5
init_from           scratch       scratch  scratch scratch  gpt2 (pretrained)
wandb               off           ON       off     off      off
```

### What's Interesting About Each

**Shakespeare, Phrack, Python** — Same architecture, different data. This is a great experimental setup. You can directly compare: does the same 10M-parameter model learn Elizabethan English, hacker zine prose, and Python syntax equally well? The answer reveals what's hard about each domain — Python has strict syntax rules (indentation matters), Phrack has highly varied vocabulary, Shakespeare has archaic patterns.

**Math data** — `data/math_data_char/generate.py` generates 200x200 = 40,000 multiplication examples:

```
0 * 0 = 0
0 * 1 = 0
...
57 * 183 = 10431
...
199 * 199 = 39601
```

This is a great test of whether a transformer can learn arithmetic from pattern matching alone. The honest answer: it will memorize many examples and interpolate some, but it won't learn the *algorithm* of multiplication. A 10M param model with 256 char context sees something like `"57 * 183 = "` and has to predict `"10431"` character by character. It can learn that numbers after `=` tend to be bigger when the inputs are bigger, and it can memorize frequent patterns. But systematic generalization to unseen pairs (e.g., `201 * 150`) is where it breaks down — this is a known limitation of transformers for algorithmic tasks.

**Finetune Shakespeare** — `config/finetune_shakespeare.py` — This is fundamentally different from the others:

```
Training from scratch:        Random weights → 5000 iterations → learns from nothing
Fine-tuning:                  GPT-2 weights → 20 iterations → adapts existing knowledge
```

Key choices in the finetune config:

- `**learning_rate = 3e-5**` — 33x smaller than the from-scratch configs. Pretrained weights are already in a good region of the loss landscape. A large LR would destroy what GPT-2 already knows.
- `**decay_lr = False**` — Only 20 iterations, so cosine decay is pointless. Constant LR for such a short run.
- `**max_iters = 20**` — The dataset is 301,966 BPE tokens. With `1 × 32 × 1024 = 32,768` tokens per iter, one epoch is ~9.2 iterations. So 20 iters = ~2 epochs. Just enough to adapt, not enough to overfit.
- `**batch_size = 1` with `gradient_accumulation_steps = 32**` — GPT-2 124M is much larger, so micro-batch of 1 to fit in memory, accumulated 32 times to get a reasonable effective batch.

---

## bench.py — Profiling Your GPU

`bench.py` strips the training loop down to pure performance measurement. Two modes:

**Simple benchmarking** (lines 96-117):

```
10 warmup steps (ignored)  →  torch.compile + GPU caches settle
20 measured steps           →  time per iteration + MFU
```

The `torch.cuda.synchronize()` calls at lines 99 and 112 are critical — GPU operations are async, so without sync you'd measure the time to *launch* the kernels, not the time to *complete* them. Sync forces the CPU to wait until all GPU work is done.

`**real_data = True` vs `False**` (lines 33-48): With `False`, it generates random tensors on GPU — this isolates model compute from data loading. If `real_data=True` is slower, your data pipeline is the bottleneck.

**Profiler mode** (lines 66-94): Outputs a Chrome trace to `./bench_log/` that you can view in TensorBoard. The schedule does:

```
5 steps wait    →  let things stabilize
5 steps warmup  →  profiler starts collecting but discards (overhead settling)
5 steps active  →  actual profiled steps
```

`with_flops=True` at line 79 measures actual FLOP counts — this feeds directly into the MFU calculation, letting you compare theoretical vs measured FLOPs.

---

## Overfitting & Regularization

**Dropout** (0.2 in baby models, 0.0 in GPT-2 pretraining): During training, randomly zeros out 20% of activations. Forces the model to not rely on any single neuron — builds redundancy. It's applied in three places: after embeddings (model.py:129), after attention (model.py:39-40), and inside the MLP (model.py:85).

For pretraining on massive data (OpenWebText), dropout=0 is standard because the data is diverse enough to prevent overfitting. For small datasets (Shakespeare is ~1M chars), dropout=0.2 is essential — without it the model memorizes the training set and val loss diverges.

`**always_save_checkpoint = False**` in the custom configs means: only save when validation loss improves. This is implicit early stopping — the best checkpoint is the one where the model generalizes best, not the one that trained longest.

**The overfitting trajectory you'll typically see:**

```
Loss
 ↑
 │  train ╲
 │          ╲───────────────────────  ← keeps going down (memorizing)
 │   val  ╲
 │          ╲─────╱─────────────────  ← goes down, then UP
 │                ↑
 │         This is where you want to save
 └──────────────────────────────────→ iterations
```

---

## Rapid-Fire: Small Details

### `pin_memory().to(non_blocking=True)` — train.py:128

Normal CPU→GPU transfer: CPU allocates memory, copies data, GPU waits, transfer happens, GPU continues. `pin_memory()` locks the CPU memory so the OS can't page it to disk — this lets the GPU's DMA engine copy it directly without CPU involvement. `non_blocking=True` means "start the copy and return immediately" — the CPU can prepare the next batch while the GPU is still receiving the current one. Together they overlap data transfer with computation. Only matters for CUDA — that's why the `else` branch on line 130 skips it.

### `optimizer.zero_grad(set_to_none=True)` — train.py:314

Default `zero_grad()` writes zeros into every gradient tensor — that's a memory write across every parameter. `set_to_none=True` instead just drops the reference (`param.grad = None`). Benefits:

- No memory write (faster)
- Frees the gradient memory immediately (lower peak memory)
- Next `backward()` allocates fresh gradients

The subtle gotcha: if any code checks `if param.grad is not None` between zero_grad and backward, it'll behave differently. nanoGPT doesn't do this, so it's safe.

### `allow_tf32 = True` — train.py:107-108

TF32 is an NVIDIA format that only exists inside tensor cores (A100+). It's not a storage format — tensors stay as float32 in memory. During matrix multiplication, the tensor core silently truncates the mantissa from 23 bits to 10 bits, computes at that precision, then accumulates back to float32.

```
float32:   1 sign, 8 exponent, 23 mantissa  (stored in memory)
TF32:      1 sign, 8 exponent, 10 mantissa  (only during matmul)
bfloat16:  1 sign, 8 exponent,  7 mantissa  (stored in memory)
```

You get float32 range with roughly bfloat16 precision, at 8x the throughput of pure float32. The two lines enable it for both cuBLAS (matmul) and cuDNN (convolutions). It's on by default since PyTorch 1.12, but the explicit setting makes the intent clear.

### `ignore_index=-1` — model.py:187

```python
loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
```

Any target position set to `-1` is excluded from the loss calculation — the model isn't penalized for predictions at those positions. In standard nanoGPT training this never triggers (all targets are valid token IDs), but it's there for when you want to mask specific positions — e.g., padding tokens in variable-length batches, or masking the prompt portion during fine-tuning so the model only learns to predict the completion.

### `6*N + 12*L*H*Q*T` — model.py:296

The FLOPs-per-token formula from the PaLM paper. Breaking it down:

```
N = total parameters
L = layers, H = heads, Q = head_dim (n_embd/n_head), T = sequence length

6*N  →  Each parameter participates in:
         1 multiply + 1 add (forward)  = 2 FLOPs
         1 multiply + 1 add (backward) = 2 FLOPs × 2 (grads for weights AND activations)
         Total: 6 FLOPs per parameter per token

12*L*H*Q*T  →  The attention computation per layer:
         Q×K^T:     2*H*Q*T FLOPs (per token, per layer)
         att×V:     2*H*Q*T FLOPs
         × 3 for forward + backward
         = 12*L*H*Q*T total
```

The `6*N` dominates for large models with short sequences. The `12*L*H*Q*T` term grows with sequence length — this is the quadratic attention cost showing up in the FLOP count.

### `np.memmap` re-creation — train.py:118-122

```python
def get_batch(split):
    # We recreate np.memmap every batch to avoid a memory leak
    data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
```

`np.memmap` maps a file directly into virtual memory — the OS loads pages on demand without reading the whole file into RAM. The leak: NumPy's memmap holds a file descriptor and a memory mapping. If you keep the same memmap object and slice it repeatedly, Python's reference counting can fail to free intermediate array views, gradually consuming RAM. Recreating the memmap each call is ~zero cost (it's just a syscall to `mmap`) and ensures clean references every time.

### Seed `1337 + offset` — train.py:91, 106

```python
seed_offset = ddp_rank       # 0, 1, 2, 3 for 4 GPUs
torch.manual_seed(1337 + seed_offset)
```

Each DDP process needs **different** random data batches (otherwise all GPUs train on identical data — wasteful). But you want reproducibility — rerunning with the same rank gives the same batches. `1337` is Karpathy's go-to seed (leet speak for "leet"). The offset ensures GPU 0 gets seed 1337, GPU 1 gets 1338, etc. — deterministic but different.

### `vocab_size = 50304` padding — model.py:111

GPT-2's actual vocabulary is 50,257 tokens. The embedding table and output head are both `(vocab_size × n_embd)` matrices. GPU tensor cores operate on tiles — typically 8×8 or 16×16 chunks. If a matrix dimension isn't a multiple of 8/16/64, the GPU pads it internally anyway but wastes compute on the padding.

```
50257 → next multiple of 64 → 50304
50304 / 64 = 786.0  (clean division, full tile utilization)
50257 / 64 = 785.26 (partial last tile, wasted cycles)
```

The 47 extra embedding rows are never used (no token maps to IDs 50257-50303), but every single matmul involving the vocabulary dimension runs faster. Over hundreds of thousands of iterations, this adds up to meaningful time savings.