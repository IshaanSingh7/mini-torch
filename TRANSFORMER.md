# Mini-Torch: TinyStories Transformer extension

This is an extension of the uploaded C++17/Metal project, not a replacement framework.
The new model uses original implementations of the mathematical operations, your existing
reverse-topological autograd, strided tensor views, tiled matmul, asynchronous Metal submission,
and buffer pool.

Reference: [Eldan & Li, TinyStories (2023)](https://arxiv.org/abs/2305.07759).
Published configurations: [1M](https://huggingface.co/roneneldan/TinyStories-1M/blob/main/config.json)
and [8M](https://huggingface.co/roneneldan/TinyStories-8M/blob/main/config.json).

## 1. Build and verify on macOS

Extract into a **new directory** first, rather than overwriting your existing Git worktree.
Run commands from the extracted project root (Metal loads kernel source relative to this directory).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test_transformer train_tinystories -j8
./build/test_transformer --cpu
./build/test_transformer --metal
ctest --test-dir build --output-on-failure -R '^transformer_'
```

The new tests use explicit exceptions rather than assert, so Release mode checks gradients too.
They test full/axis reductions, scalar reduction, differentiable views, matmul with shared input,
noncontiguous broadcasting, stable softmax/log-softmax, causal and local masking, GELU, normalization,
repeated token IDs, cross-entropy, AdamW, end-to-end overfitting, checkpoint load/save and CPU/Metal
parity. The Metal checks are the first thing to run on your machine.

**Verification status:** the C++ host code and CPU behavior were compiled and tested on Linux
with a temporary, fail-fast Metal API shim (no fake GPU computations). The actual .metal shaders
could not be compiled or executed in this environment. Do not start a long training run until
the native Metal tests pass.

## 2. Prepare data (Python only for tokenization)

No PyTorch, MLX, or external numerical library is used for training. The preprocessing script
streams the original TinyStories train and validation splits, trains a compact byte-level BPE
tokenizer on training stories only, and writes binary integer-token streams.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install datasets tokenizers
python scripts/prepare_tinystories.py --vocab 4096 \
    --train-tokens 5000000 --val-tokens 100000
```

This creates data/tinystories/{train.bin,val.bin,tokenizer.json}. No dataset is bundled.
The file format is little endian: MTT1, uint32 vocabulary, uint32 EOS, uint64 count,
then count uint32 token IDs. EOS separates stories. Targets are the next token.
Use the same tokenizer for training, generation and validation.

## 3. Start training

Default architecture: width 128, 4 blocks, 4 heads, hidden width 512, sequence length 128,
vocabulary determined by the data (normally 4096), tied embeddings. Approximately 1.33M
trainable parameters. Full causal attention, pre-normalization, GELU, AdamW and
warmup/cosine learning-rate decay. All are FP32.

First run a short pilot to measure the actual throughput:

```bash
./build/train_tinystories --steps 200 --batch 4 --context 128 \
    --eval-interval 100 --log-interval 25 --generate 40 --save pilot.weights
```

If it passes and validation loss falls, run a larger experiment:

```bash
./build/train_tinystories --steps 5000 --batch 8 --context 128 \
    --eval-interval 500 --eval-batches 16 --save tinystories.weights
```

At this configuration 5000 steps process 5.12M tokens (random windows with replacement;
not necessarily 5.12M unique tokens). Runtime = steps * batch * context / measured tokens/s.
A larger data and training budget is usually needed for coherent generations. No wall-clock
time, perplexity, or accuracy on TinyStories is claimed without running the experiment.

Training logs are synchronized at reporting boundaries; the logged tokens/s excludes validation.
Validation is a deterministic fixed subset of the separate validation split, with mean CE,
perplexity, and next-token top-1 accuracy. Accuracy is not the same as overall story quality.
For comparisons use the same tokenizer, held-out windows and token budget. The original
paper's GPT-4 story grading protocol is not reproduced here.

## 4. Generation and checkpoints

The checkpoint holds model weights, architecture and epsilon, **not AdamW moments or training RNG**.
Loading from it is fine for inference or a fresh fine-tuning run, but not an exact training resume.
Always specify the same model dimensions and tokenizer as when saving.

```bash
python scripts/tokenize_text.py --decode generated_ids.txt

PROMPT=$(python scripts/tokenize_text.py --encode "Once upon a time,")
./build/train_tinystories --steps 0 --load tinystories.weights \
    --save "" --prompt-ids "$PROMPT" --generate 100 --temperature 0.8
python scripts/tokenize_text.py --decode generated_ids.txt
```

The trainer loads both token files even in inference-only mode. Sampling uses temperature and
the last context-length tokens; no KV cache yet.

## 5. Published-model dimensions (optional, significantly more expensive)

For the TinyStories-1M published configuration, use width 64, 8 blocks, 16 heads,
hidden width 256, context length 2048, GPT-2 tokenizer (50,257 vocabulary), and alternating
global/local attention (window 256). The --gpt-neo flag selects no Q/K/V biases, unscaled
QK dot products, and the alternating local window; the output/MLP projections retain biases.
The model supports these dimensions, but the attention implementation is dense even for local
attention; full length 2048 is much more expensive than length 128. The checkpoint name '1M'
is not a promise of total parameter count; the embedding table itself is large.

Start with the same block structure and a shorter context for an experiment:

```bash
python scripts/prepare_tinystories.py --gpt2 --output data/tinystories_gpt2 \
    --train-tokens 5000000 --val-tokens 100000

./build/train_tinystories --train data/tinystories_gpt2/train.bin \
    --val data/tinystories_gpt2/val.bin --gpt-neo \
    --width 64 --heads 16 --layers 8 --hidden 256 --context 128 \
    --batch 1 --steps 100 --save gptneo_small.weights
```

The published 8M configuration uses width 256, 8 blocks, 16 heads, FFN width 1024,
context 2048 and the same vocabulary/window. To match its architectural dimensions
change those flags; this is not a reproduction of the published training recipe,
weights, data budget, full-length training, or scores. The default compact model
deliberately avoids the expensive 50k-way output layer.

## 6. Where the code lives

- `src/core/transformer_ops.cpp`: differentiable reshape, permute, contiguous, detach;
  axis sum/mean; exp/log/GELU; row softmax/log-softmax/causal softmax; normalization;
  embedding; fused class-ID cross-entropy. New nodes use a small reusable operation_node
  participating in the existing graph. Saved outputs are detached to avoid ownership cycles.
- `src/backend/metal/kernels/transformer.metal`: row-wise reductions for softmax,
  normalization and CE, forward/backward; embedding gather and atomic scatter-add;
  fused AdamW. 128 threads cooperate per row, rather than treating each thread as a row.
- `src/backend/metal/transformer_ops.cpp`: shared dispatcher uses your command buffer,
  binds contiguous buffers (including storage offsets), and calls finish_operation().
- `elementwise.metal`: added exp/log/GELU and GELU derivative to the existing unary kernel.
- `src/nn/transformer.cpp`: embedding, affine layer norm, multi-head attention, residual
  blocks, complete decoder model with tied embeddings and learned positions.
- `src/optim/adamw.cpp`: first/second moment state, bias correction and decoupled decay.
- `examples/train_tinystories.cpp`: training, validation, generation, synchronized timings.
- `tests/nn/test_transformer.cpp`: regression, numerical and end-to-end tests.
- `scripts/`: tokenization and decoding.

### Corrections to the existing engine

Parallel reduction now uses threadgroup_position_in_grid (one output per group) matching
dispatchThreadgroups. Before this change threads in a group could reduce different output rows,
and some skipped required barriers. Rebenchmark earlier GPU results after native regression tests.
Transpose now tracks gradients via permute, CPU broadcast uses physical strides correctly,
and sum of a {1} tensor no longer installs a self-referential grad_fn. CPU matmul explicitly
zeroes its accumulator. A noncontiguous gradient arriving after an existing gradient is copied
and accumulated entirely on GPU. Existing Linear initialization accesses its buffer once.

### Research next steps

The implementation prioritizes correctness and modularity, not yet state-of-the-art kernel speed.
It materializes attention scores/probabilities, uses dense output logits, and does not yet use
FlashAttention, mixed precision, MPS/accelerated GEMM, true sparse local attention, clipping,
or cached autoregressive inference. Fused attention and improved matmul are natural next steps
after establishing a native benchmark. The embedding API requires integer-valued float token IDs;
use token_tensor() to validate and upload them. GPU-invalid IDs supplied manually produce NaN
(rather than accessing out of bounds); CPU-invalid IDs throw. Trainable parameters are ordinary
contiguous tensors, and editing shared views in place between forward and backward is unsupported.
