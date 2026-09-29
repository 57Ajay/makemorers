//! Bigram character-level language model.
//!
//! Predicts next-character logits using a direct (V, V) lookup table.
//! Corresponds to Andrej Karpathy's Lecture 2 starting point.

use super::{Model, ModelConfig};
use crate::rng::Rng;
use crate::tensor::Tensor;

pub struct Bigram {
    logits: Tensor,
}

impl Bigram {
    pub fn new(cfg: &ModelConfig, _rng: &mut Rng) -> Bigram {
        let v = cfg.vocab_size;
        // Zero initialization ensures an initially uniform distribution (loss = ln(V))
        Bigram {
            logits: Tensor::zeros(&[v, v]),
        }
    }
}

impl Model for Bigram {
    fn forward(&self, idx: &[u32], b: usize, t: usize) -> Tensor {
        self.logits.gather_rows(idx, &[b, t])
    }

    fn block_size(&self) -> usize {
        1 // Only the immediately preceding character is needed
    }

    fn params(&self) -> Vec<(String, Tensor)> {
        vec![("logits".to_string(), self.logits.clone())]
    }
}
