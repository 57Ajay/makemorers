//! Bag-of-Words (BoW) character language model.
//!
//! Averages all preceding token and position embeddings with causal triangular weights
//! (equivalent to attention with uniform weights), followed by MLP refinement.

use super::{Model, ModelConfig};
use crate::nn::{Embedding, Linear};
use crate::rng::Rng;
use crate::tensor::Tensor;

pub struct Bow {
    block_size: usize,
    wte: Embedding,
    wpe: Embedding,
    c_fc: Linear,
    c_proj: Linear,
    lm_head: Linear,
}

impl Bow {
    pub fn new(cfg: &ModelConfig, rng: &mut Rng) -> Bow {
        Bow {
            block_size: cfg.block_size,
            wte: Embedding::new(rng, cfg.vocab_size, cfg.n_embd),
            wpe: Embedding::new(rng, cfg.block_size, cfg.n_embd),
            c_fc: Linear::new(rng, cfg.n_embd, cfg.n_embd2, true),
            c_proj: Linear::new(rng, cfg.n_embd2, cfg.n_embd, true),
            lm_head: Linear::new(rng, cfg.n_embd, cfg.vocab_size, true),
        }
    }
}

impl Model for Bow {
    fn forward(&self, idx: &[u32], b: usize, t: usize) -> Tensor {
        let tok = self.wte.forward(idx, &[b, t]);
        let pos_ids: Vec<u32> = (0..t as u32).collect();
        let pos = self.wpe.forward(&pos_ids, &[t]);
        let x = tok.add_bcast(&pos);

        // Precompute lower-triangular causal averaging matrix
        let mut avg = vec![0.0f32; b * t * t];
        for bi in 0..b {
            for i in 0..t {
                let w = 1.0 / (i + 1) as f32;
                for j in 0..=i {
                    avg[bi * t * t + i * t + j] = w;
                }
            }
        }
        let avg = Tensor::leaf(avg, &[b, t, t]);
        let x = x.add(&avg.bmm(&x)); // Residual connection: x + causal_bow(x)

        let m = self.c_proj.forward(&self.c_fc.forward(&x).tanh());
        let x = x.add(&m); // Residual connection: x + mlp(x)
        self.lm_head.forward(&x)
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn params(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![
            ("wte.w".to_string(), self.wte.w.clone()),
            ("wpe.w".to_string(), self.wpe.w.clone()),
        ];
        self.c_fc.params("block.c_fc", &mut p);
        self.c_proj.params("block.c_proj", &mut p);
        self.lm_head.params("lm_head", &mut p);
        p
    }
}
