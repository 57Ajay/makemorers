//! Recurrent Neural Network (RNN) and Gated Recurrent Unit (GRU) language models.
//!
//! Unrolls recurrent cell transformations over character sequence timesteps,
//! with a learned initial hidden state vector.

use super::{Model, ModelConfig};
use crate::nn::{Embedding, Linear};
use crate::rng::Rng;
use crate::tensor::Tensor;

#[derive(Clone, Copy, PartialEq)]
pub enum CellType {
    Rnn,
    Gru,
}

pub struct Rnn {
    cell_type: CellType,
    block_size: usize,
    start: Tensor, // Learned initial hidden state of shape (1, n_embd2)
    wte: Embedding,
    xh_to_h: Option<Linear>,    // Standard Elman RNN projection
    xh_to_z: Option<Linear>,    // GRU update gate
    xh_to_r: Option<Linear>,    // GRU reset gate
    xh_to_hbar: Option<Linear>, // GRU candidate hidden state
    lm_head: Linear,
}

impl Rnn {
    pub fn new(cfg: &ModelConfig, rng: &mut Rng, cell_type: CellType) -> Rnn {
        let nin = cfg.n_embd + cfg.n_embd2;
        let h = cfg.n_embd2;
        let (xh_to_h, xh_to_z, xh_to_r, xh_to_hbar) = match cell_type {
            CellType::Rnn => (Some(Linear::new(rng, nin, h, true)), None, None, None),
            CellType::Gru => (
                None,
                Some(Linear::new(rng, nin, h, true)),
                Some(Linear::new(rng, nin, h, true)),
                Some(Linear::new(rng, nin, h, true)),
            ),
        };
        Rnn {
            cell_type,
            block_size: cfg.block_size,
            start: Tensor::zeros(&[1, h]),
            wte: Embedding::new(rng, cfg.vocab_size, cfg.n_embd),
            xh_to_h,
            xh_to_z,
            xh_to_r,
            xh_to_hbar,
            lm_head: Linear::new(rng, h, cfg.vocab_size, true),
        }
    }

    fn cell(&self, xt: &Tensor, hprev: &Tensor) -> Tensor {
        match self.cell_type {
            CellType::Rnn => {
                // h_t = tanh(W [x_t, h_{t-1}])
                let xh = Tensor::cat(&[xt.clone(), hprev.clone()]);
                self.xh_to_h.as_ref().unwrap().forward(&xh).tanh()
            }
            CellType::Gru => {
                let xh = Tensor::cat(&[xt.clone(), hprev.clone()]);
                let r = self.xh_to_r.as_ref().unwrap().forward(&xh).sigmoid();
                let hprev_reset = r.mul(hprev);
                let xhr = Tensor::cat(&[xt.clone(), hprev_reset]);
                let hbar = self.xh_to_hbar.as_ref().unwrap().forward(&xhr).tanh();
                let z = self.xh_to_z.as_ref().unwrap().forward(&xh).sigmoid();
                // h_t = (1 - z) * h_{t-1} + z * hbar_t = h_{t-1} + z * (hbar_t - h_{t-1})
                hprev.add(&z.mul(&hbar.sub(hprev)))
            }
        }
    }
}

impl Model for Rnn {
    fn forward(&self, idx: &[u32], b: usize, t: usize) -> Tensor {
        let mut h = self.start.repeat_rows(b);
        let mut hiddens = Vec::with_capacity(t);
        for ti in 0..t {
            let col: Vec<u32> = (0..b).map(|bi| idx[bi * t + ti]).collect();
            let xt = self.wte.forward(&col, &[b]);
            h = self.cell(&xt, &h);
            hiddens.push(h.clone());
        }
        let hidden = Tensor::stack_rows(&hiddens); // Shape: (b, t, n_embd2)
        self.lm_head.forward(&hidden)
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn params(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![
            ("start".to_string(), self.start.clone()),
            ("wte.w".to_string(), self.wte.w.clone()),
        ];
        if let Some(l) = &self.xh_to_h {
            l.params("cell.xh_to_h", &mut p);
        }
        if let Some(l) = &self.xh_to_z {
            l.params("cell.xh_to_z", &mut p);
        }
        if let Some(l) = &self.xh_to_r {
            l.params("cell.xh_to_r", &mut p);
        }
        if let Some(l) = &self.xh_to_hbar {
            l.params("cell.xh_to_hbar", &mut p);
        }
        self.lm_head.params("lm_head", &mut p);
        p
    }
}
