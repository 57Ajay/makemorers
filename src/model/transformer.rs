//! Transformer character language model.
//!
//! Follows the GPT-2 decoder block structure:
//! Pre-LayerNorm, causal multi-head self-attention, NewGELU MLP, and residual connections.

use super::{Model, ModelConfig};
use crate::nn::{Embedding, LayerNorm, Linear};
use crate::rng::Rng;
use crate::tensor::Tensor;

struct Block {
    ln_1: LayerNorm,
    c_attn: Linear, // (E, 3E): computes Q, K, V for all heads in a single fused matmul
    c_proj: Linear,
    ln_2: LayerNorm,
    c_fc: Linear,     // (E, 4E)
    mlp_proj: Linear, // (4E, E)
    n_head: usize,
}

impl Block {
    fn new(cfg: &ModelConfig, rng: &mut Rng) -> Block {
        let e = cfg.n_embd;
        Block {
            ln_1: LayerNorm::new(e),
            c_attn: Linear::new(rng, e, 3 * e, true),
            c_proj: Linear::new(rng, e, e, true),
            ln_2: LayerNorm::new(e),
            c_fc: Linear::new(rng, e, 4 * e, true),
            mlp_proj: Linear::new(rng, 4 * e, e, true),
            n_head: cfg.n_head,
        }
    }

    fn forward(&self, x: &Tensor, b: usize, t: usize) -> Tensor {
        let e = *x.shape().last().unwrap();
        let nh = self.n_head;
        let hs = e / nh;

        // Attention sub-layer with Pre-LN: x = x + attn(ln_1(x))
        let xn = self.ln_1.forward(x);
        let qkv = self.c_attn.forward(&xn); // (b, t, 3 * e)

        let split_head = |z: Tensor| {
            // (b, t, e) -> (b, t, nh, hs) -> (b, nh, t, hs) -> (b * nh, t, hs)
            z.reshape(&[b, t, nh, hs])
                .transpose12()
                .reshape(&[b * nh, t, hs])
        };
        let q = split_head(qkv.slice_last(0, e));
        let k = split_head(qkv.slice_last(e, e));
        let v = split_head(qkv.slice_last(2 * e, e));

        let att = q
            .bmm_t(&k)
            .scale(1.0 / (hs as f32).sqrt())
            .causal_softmax(); // (b * nh, t, t)
        let y = att
            .bmm(&v)
            .reshape(&[b, nh, t, hs])
            .transpose12()
            .reshape(&[b, t, e]);
        let x = x.add(&self.c_proj.forward(&y));

        // MLP sub-layer with Pre-LN: x = x + mlp(ln_2(x))
        let xn2 = self.ln_2.forward(&x);
        let m = self.mlp_proj.forward(&self.c_fc.forward(&xn2).gelu());
        x.add(&m)
    }
}

pub struct Transformer {
    block_size: usize,
    wte: Embedding,
    wpe: Embedding,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
    lm_head: Linear,
}

impl Transformer {
    pub fn new(cfg: &ModelConfig, rng: &mut Rng) -> Transformer {
        Transformer {
            block_size: cfg.block_size,
            wte: Embedding::new(rng, cfg.vocab_size, cfg.n_embd),
            wpe: Embedding::new(rng, cfg.block_size, cfg.n_embd),
            blocks: (0..cfg.n_layer).map(|_| Block::new(cfg, rng)).collect(),
            ln_f: LayerNorm::new(cfg.n_embd),
            lm_head: Linear::new(rng, cfg.n_embd, cfg.vocab_size, false),
        }
    }
}

impl Model for Transformer {
    fn forward(&self, idx: &[u32], b: usize, t: usize) -> Tensor {
        assert!(
            t <= self.block_size,
            "sequence length {t} exceeds block size {}",
            self.block_size
        );
        let tok = self.wte.forward(idx, &[b, t]);
        let pos_ids: Vec<u32> = (0..t as u32).collect();
        let pos = self.wpe.forward(&pos_ids, &[t]);
        let mut x = tok.add_bcast(&pos);
        for blk in &self.blocks {
            x = blk.forward(&x, b, t);
        }
        self.lm_head.forward(&self.ln_f.forward(&x))
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn params(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![
            ("wte.w".to_string(), self.wte.w.clone()),
            ("wpe.w".to_string(), self.wpe.w.clone()),
        ];
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.ln_1.params(&format!("h.{i}.ln_1"), &mut p);
            blk.c_attn.params(&format!("h.{i}.attn.c_attn"), &mut p);
            blk.c_proj.params(&format!("h.{i}.attn.c_proj"), &mut p);
            blk.ln_2.params(&format!("h.{i}.ln_2"), &mut p);
            blk.c_fc.params(&format!("h.{i}.mlp.c_fc"), &mut p);
            blk.mlp_proj.params(&format!("h.{i}.mlp.c_proj"), &mut p);
        }
        self.ln_f.params("ln_f", &mut p);
        self.lm_head.params("lm_head", &mut p);
        p
    }
}
