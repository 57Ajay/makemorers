# makemore.rs

An end-to-end character-level language modeling framework written in pure, dependency-free Rust (`std` only).

Inspired by Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and the *Neural Networks: Zero to Hero* lecture series, this repository implements a dynamically-taped N-dimensional tensor autograd engine, custom BLAS matrix multiplication kernels, dataset tokenization, optimizer, and all six neural architectures:

1. **Bigram**: Next-token statistical baseline ($V \times V$ lookup table).
2. **MLP**: Bengio et al. 2003 feedforward neural language model with context concatenation.
3. **BoW**: Bag-of-Words causal averaging baseline.
4. **RNN**: Elman recurrent neural network unrolled across timesteps.
5. **GRU**: Gated Recurrent Unit with update and reset gates.
6. **Transformer**: Modern GPT-2 decoder block (Pre-LayerNorm, causal multi-head self-attention, NewGELU MLP, and residual connections).

---

## Key Highlights

- **Pure Rust (`std` only)**: Zero third-party runtime crates (`no rand`, `no ndarray`, `no tch`, `no regex`). Everything from the PRNG to autograd closures is implemented from scratch.
- **Dynamic Tensor Autograd Engine**: Generalized reverse-mode automatic differentiation with an iterative post-order topological sort to prevent stack overflows on deep graphs.
- **Fused Loss & Stable Activations**: Log-sum-exp numerical stabilization for Softmax and Cross-Entropy loss with target padding mask support (`ignore_index = -1`).
- **Parallel Matrix Multiplication Kernels**: Cache-friendly $M \times K \cdot K \times N$, $M \times N \cdot K \times N^T$, and $M \times K^T \cdot M \times N$ loop orders parallelized using scoped threads (`std::thread::scope`).
- **Full Verification Suite**: Every forward op, activation function, and model parameter gradient is numerically checked against central finite differences.
- **Pretrained Weights**: Includes binary serialized checkpoints for all six architectures trained on `names.txt`.

---

## Architecture Overview

```
                      +-----------------------------+
                      |         CharDataset         |
                      |   (Vocabulary & Batches)    |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      |           Tensor            |
                      |   Rc<Inner> + RefCell Tape   |
                      +--------------+--------------+
                                     |
            +------------------------+------------------------+
            |                        |                        |
            v                        v                        v
     +--------------+         +--------------+         +--------------+
     | Linear Layer |         |  Embedding   |         |  LayerNorm   |
     +-------+------+         +-------+------+         +-------+------+
             \                       |                       /
              \                      v                      /
               +-------------------------------------------+
               |             Model Architectures           |
               |  Bigram | MLP | BoW | RNN | GRU | GPT-2   |
               +---------------------+---------------------+
                                     |
                                     v
                      +-----------------------------+
                      |     Cross-Entropy Loss      |
                      +--------------+--------------+
                                     |
                                     v (backward)
                      +-----------------------------+
                      |       AdamW Optimizer       |
                      +-----------------------------+
```

---

## Quick Start

### Prerequisites

Ensure you have a modern Rust toolchain installed:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### Running Tests

Run the full finite-difference gradcheck and model optimization test suite:

```bash
cargo test
```

### Sampling from Pretrained Models

To generate names using the pretrained GPT-2 Transformer decoder:

```bash
cargo run --release -- --work-dir pretrained/transformer --sample-only --num-samples 15
```

Sample completions starting from a custom prefix prompt:

```bash
cargo run --release -- --work-dir pretrained/transformer --sample-only --prompt "an" --num-samples 10
```

Start an interactive generation REPL:

```bash
cargo run --release -- --work-dir pretrained/transformer --interactive
```

### Training a Model

Train an MLP from scratch on `names.txt`:

```bash
cargo run --release -- --type mlp --work-dir out/mlp --max-steps 5000 --batch-size 64
```

Train a 4-layer Transformer with 4 attention heads:

```bash
cargo run --release -- --type transformer --n-layer 4 --n-head 4 --n-embd 64 --work-dir out/transformer --max-steps 10000
```

To control multi-threading for the matmul kernels, set the `MAKEMORE_THREADS` environment variable:

```bash
MAKEMORE_THREADS=8 cargo run --release -- --type transformer --work-dir out/transformer
```

---

## Command Line Options

| Flag | Description | Default |
|---|---|---|
| `--input-file` | Path to dataset (one word per line) | `names.txt` |
| `--work-dir` | Output directory for `model.bin` | `out` |
| `--type` | Model architecture (`bigram`, `mlp`, `rnn`, `gru`, `bow`, `transformer`) | `transformer` |
| `--resume` | Continue training from existing checkpoint | `false` |
| `--sample-only` | Load model checkpoint, generate samples, and exit | `false` |
| `--interactive` | Launch interactive terminal REPL for prompted generation | `false` |
| `--prompt` | Condition generation on a character prefix | `""` |
| `--max-steps` | Maximum optimization steps (`-1` runs indefinitely) | `-1` |
| `--seed` | Random seed for PRNG and dataset split | `3407` |
| `--batch-size` | Mini-batch size | `32` |
| `--learning-rate` | Optimizer learning rate | `5e-4` |
| `--weight-decay` | Decoupled weight decay coefficient | `0.01` |
| `--temperature` | Sampling softmax temperature | `1.0` |
| `--top-k` | Restrict sampling to top-k logits (`-1` disables) | `-1` |
| `--num-samples` | Number of sequences to sample | `50` |

---

## Testing & Numerical Gradient Checks

Automatic differentiation engines must be rigorously tested for correctness. In `tests/gradcheck.rs` and `tests/models.rs`, every operation is verified by checking the analytical gradient $\frac{\partial L}{\partial x_i}$ against the two-sided central difference approximation:

$$\frac{\partial L}{\partial x_i} \approx \frac{L(x_i + \epsilon) - L(x_i - \epsilon)}{2\epsilon}$$

All tests verify that relative and absolute discrepancies between numeric and analytical derivatives are within strict floating-point error bounds.
