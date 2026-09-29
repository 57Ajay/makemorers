//! End-to-end model verification tests:
//! - Analytical parameter gradient check against finite differences for all 6 models
//! - Optimization smoke tests verifying loss decrease across training steps
//! - Transformer single-batch memorization / overfitting test

use makemorers::model::{self, build_model, ModelConfig};
use makemorers::optim::AdamW;
use makemorers::rng::Rng;

const KINDS: [&str; 6] = ["bigram", "mlp", "rnn", "gru", "bow", "transformer"];

fn tiny_cfg() -> ModelConfig {
    ModelConfig {
        vocab_size: 6,
        block_size: 5,
        n_layer: 1,
        n_head: 2,
        n_embd: 8,
        n_embd2: 10,
    }
}

fn toy_batch(rng: &mut Rng, b: usize, t: usize, vocab: usize) -> (Vec<u32>, Vec<i32>) {
    let x: Vec<u32> = (0..b * t).map(|_| rng.below(vocab) as u32).collect();
    let y: Vec<i32> = (0..b * t)
        .map(|i| {
            if i % 7 == 0 {
                -1
            } else {
                rng.below(vocab) as i32
            }
        })
        .collect();
    (x, y)
}

#[test]
fn test_model_gradients_match_finite_differences() {
    for kind in KINDS {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(42);
        let m = build_model(kind, &cfg, &mut rng);
        let (b, t) = (3, cfg.block_size);
        let (x, y) = toy_batch(&mut rng, b, t, cfg.vocab_size);

        let params = m.params();
        for (_, p) in &params {
            p.zero_grad();
        }
        let loss = model::loss(&*m, &x, &y, b, t);
        loss.backward();

        let eps = 1e-2f32;
        for (name, p) in &params {
            let n = p.numel();
            let stride = (n / 5).max(1);
            for j in (0..n).step_by(stride) {
                let analytic = p.grad()[j];
                let orig = p.data()[j];
                p.data_mut()[j] = orig + eps;
                let lp = model::loss(&*m, &x, &y, b, t).item();
                p.data_mut()[j] = orig - eps;
                let lm = model::loss(&*m, &x, &y, b, t).item();
                p.data_mut()[j] = orig;

                let numeric = (lp - lm) / (2.0 * eps);
                let tol = 2e-2 + 5e-2 * numeric.abs().max(analytic.abs());
                assert!(
                    (analytic - numeric).abs() <= tol,
                    "model {kind} param {name} elem {j}: analytic {analytic} vs numeric {numeric}"
                );
            }
        }
    }
}

#[test]
fn test_all_models_step_and_reduce_loss() {
    for kind in KINDS {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(123);
        let m = build_model(kind, &cfg, &mut rng);
        let (b, t) = (4, cfg.block_size);
        let (x, y) = toy_batch(&mut rng, b, t, cfg.vocab_size);

        let tensors: Vec<_> = m.params().into_iter().map(|(_, p)| p).collect();
        let mut opt = AdamW::new(tensors, 1e-2, 0.0);

        let initial_loss = model::loss(&*m, &x, &y, b, t).item();
        for _ in 0..10 {
            opt.zero_grad();
            let loss = model::loss(&*m, &x, &y, b, t);
            loss.backward();
            opt.step();
        }
        let final_loss = model::loss(&*m, &x, &y, b, t).item();

        assert!(
            final_loss < initial_loss,
            "model {kind} failed to decrease loss: {initial_loss} -> {final_loss}"
        );
    }
}

#[test]
fn test_transformer_overfits_single_batch() {
    let cfg = ModelConfig {
        vocab_size: 4,
        block_size: 4,
        n_layer: 2,
        n_head: 2,
        n_embd: 16,
        n_embd2: 16,
    };
    let mut rng = Rng::new(999);
    let m = build_model("transformer", &cfg, &mut rng);
    let (b, t) = (2, cfg.block_size);
    let (x, y) = toy_batch(&mut rng, b, t, cfg.vocab_size);

    let tensors: Vec<_> = m.params().into_iter().map(|(_, p)| p).collect();
    let mut opt = AdamW::new(tensors, 3e-3, 0.0);

    let mut final_loss = f32::INFINITY;
    for _ in 0..100 {
        opt.zero_grad();
        let loss = model::loss(&*m, &x, &y, b, t);
        final_loss = loss.item();
        loss.backward();
        opt.step();
    }

    assert!(
        final_loss < 0.1,
        "transformer failed to overfit toy batch: final loss {final_loss}"
    );
}
