//! Model architectures and autoregressive generation interfaces.

pub mod bigram;
pub mod bow;
pub mod mlp;
pub mod rnn;
pub mod transformer;

use crate::rng::Rng;
use crate::tensor::Tensor;

pub use bigram::Bigram;
pub use bow::Bow;
pub use mlp::Mlp;
pub use rnn::{CellType, Rnn};
pub use transformer::Transformer;

#[derive(Clone, Copy, Debug)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub block_size: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_embd: usize,
    pub n_embd2: usize,
}

pub trait Model {
    /// idx is a flattened (b, t) token buffer; returns logits of shape (b, t, vocab_size).
    fn forward(&self, idx: &[u32], b: usize, t: usize) -> Tensor;
    fn block_size(&self) -> usize;
    fn params(&self) -> Vec<(String, Tensor)>;
}

/// Model factory creating boxed model implementations from type string.
pub fn build_model(kind: &str, cfg: &ModelConfig, rng: &mut Rng) -> Box<dyn Model> {
    match kind {
        "transformer" => Box::new(Transformer::new(cfg, rng)),
        "bigram" => Box::new(Bigram::new(cfg, rng)),
        "mlp" => Box::new(Mlp::new(cfg, rng)),
        "rnn" => Box::new(Rnn::new(cfg, rng, CellType::Rnn)),
        "gru" => Box::new(Rnn::new(cfg, rng, CellType::Gru)),
        "bow" => Box::new(Bow::new(cfg, rng)),
        _ => panic!("unrecognized model architecture type: {kind}"),
    }
}

/// Forward pass followed by fused cross-entropy loss computation.
pub fn loss(model: &dyn Model, idx: &[u32], targets: &[i32], b: usize, t: usize) -> Tensor {
    model.forward(idx, b, t).cross_entropy(targets)
}

/// Compute total number of trainable scalar parameters in a model.
pub fn num_params(model: &dyn Model) -> usize {
    model.params().iter().map(|(_, p)| p.numel()).sum()
}

/// Autoregressive sampling batched over `num` sequences.
/// `init` specifies the conditioning prefix token IDs.
pub fn generate(
    model: &dyn Model,
    rng: &mut Rng,
    num: usize,
    steps: usize,
    vocab_size: usize,
    temperature: f32,
    top_k: Option<usize>,
    init: &[u32],
) -> Vec<Vec<u32>> {
    assert!(!init.is_empty(), "init prompt tokens cannot be empty");
    let mut rows: Vec<Vec<u32>> = vec![init.to_vec(); num];
    for _ in 0..steps {
        let cur = rows[0].len();
        let bs = model.block_size().min(cur);
        let mut flat = Vec::with_capacity(num * bs);
        for r in &rows {
            flat.extend_from_slice(&r[cur - bs..]);
        }
        let logits = model.forward(&flat, num, bs);
        let d = logits.data();
        for (i, row) in rows.iter_mut().enumerate() {
            let off = (i * bs + bs - 1) * vocab_size;
            row.push(sample_from_logits(
                &d[off..off + vocab_size],
                rng,
                temperature,
                top_k,
            ));
        }
    }
    rows
}

/// Sample a token ID from unnormalized logits using temperature and optional top-k filtering.
fn sample_from_logits(
    logits: &[f32],
    rng: &mut Rng,
    temperature: f32,
    top_k: Option<usize>,
) -> u32 {
    let mut l: Vec<f32> = logits.iter().map(|&x| x / temperature).collect();
    if let Some(k) = top_k {
        if k < l.len() {
            let mut sorted = l.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let thresh = sorted[k - 1];
            for x in l.iter_mut() {
                if *x < thresh {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
    }
    let mx = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let probs: Vec<f32> = l.iter().map(|&x| (x - mx).exp()).collect();
    let sum: f32 = probs.iter().sum();
    let mut u = rng.uniform() * sum;
    for (i, &p) in probs.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}
