//! Multilayer Perceptron character language model (Bengio et al. 2003).
//!
//! Embeds the preceding `block_size` characters, concatenates them,
//! and projects them through a hidden layer with Tanh activation.

use super::{Model, ModelConfig};
use crate::nn::{Embedding, Linear};
use crate::rng::Rng;
use crate::tensor::Tensor;

pub struct Mlp {
    block_size: usize,
    vocab_size: usize,
    wte: Embedding, // vocab_size + 1 rows: extra row serves as <BLANK> padding token
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    pub fn new(cfg: &ModelConfig, rng: &mut Rng) -> Mlp {
        Mlp {
            block_size: cfg.block_size,
            vocab_size: cfg.vocab_size,
            wte: Embedding::new(rng, cfg.vocab_size + 1, cfg.n_embd),
            fc1: Linear::new(rng, cfg.block_size * cfg.n_embd, cfg.n_embd2, true),
            fc2: Linear::new(rng, cfg.n_embd2, cfg.vocab_size, true),
        }
    }
}

impl Model for Mlp {
    fn forward(&self, idx: &[u32], b: usize, t: usize) -> Tensor {
        let blank = self.vocab_size as u32;
        // Position p looks back at tokens [p, p-1, ..., p-block_size+1], using <BLANK> before start
        let mut parts = Vec::with_capacity(self.block_size);
        for k in 0..self.block_size {
            let mut shifted = vec![0u32; b * t];
            for bi in 0..b {
                for ti in 0..t {
                    shifted[bi * t + ti] = if ti >= k {
                        idx[bi * t + ti - k]
                    } else {
                        blank
                    };
                }
            }
            parts.push(self.wte.forward(&shifted, &[b, t]));
        }
        let x = Tensor::cat(&parts); // Shape: (b, t, block_size * n_embd)
        let h = self.fc1.forward(&x).tanh();
        self.fc2.forward(&h)
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn params(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("wte.w".to_string(), self.wte.w.clone())];
        self.fc1.params("fc1", &mut p);
        self.fc2.params("fc2", &mut p);
        p
    }
}
