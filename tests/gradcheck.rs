//! Numerical finite-difference gradient verification across all tensor autograd operations.
//! Compares analytical reverse-mode gradients against central differences.

use makemorers::rng::Rng;
use makemorers::tensor::Tensor;

const EPS: f32 = 1e-2;

fn check_grads(inputs: &[&Tensor], build: &dyn Fn() -> Tensor) {
    for t in inputs {
        t.zero_grad();
    }
    let loss = build();
    loss.backward();
    let analytic: Vec<Vec<f32>> = inputs.iter().map(|t| t.grad().clone()).collect();

    for (ti, t) in inputs.iter().enumerate() {
        for j in 0..t.numel() {
            let orig = t.data()[j];
            t.data_mut()[j] = orig + EPS;
            let lp = build().item();
            t.data_mut()[j] = orig - EPS;
            let lm = build().item();
            t.data_mut()[j] = orig;
            let numeric = (lp - lm) / (2.0 * EPS);
            let a = analytic[ti][j];
            let tol = 1e-2 + 3e-2 * numeric.abs().max(a.abs());
            assert!(
                (a - numeric).abs() <= tol,
                "input {ti} elem {j}: analytic {a} vs numeric {numeric}"
            );
        }
    }
}

fn sample_tensor(rng: &mut Rng, shape: &[usize]) -> Tensor {
    Tensor::randn(rng, shape, 1.0)
}

#[test]
fn test_elementwise_and_scale() {
    let mut rng = Rng::new(1);
    let a = sample_tensor(&mut rng, &[3, 4]);
    let b = sample_tensor(&mut rng, &[3, 4]);
    let r = sample_tensor(&mut rng, &[3, 4]);

    check_grads(&[&a, &b], &|| a.add(&b).mul(&r).sum());
    check_grads(&[&a, &b], &|| a.sub(&b).mul(&r).sum());
    check_grads(&[&a, &b], &|| a.mul(&b).mul(&r).sum());
    check_grads(&[&a], &|| a.scale(2.5).mul(&r).sum());
    check_grads(&[&a], &|| a.mul(&a).sum()); // Repeated node gradient accumulation
}

#[test]
fn test_activations() {
    let mut rng = Rng::new(2);
    let a = sample_tensor(&mut rng, &[4, 5]);
    let r = sample_tensor(&mut rng, &[4, 5]);

    check_grads(&[&a], &|| a.tanh().mul(&r).sum());
    check_grads(&[&a], &|| a.sigmoid().mul(&r).sum());
    check_grads(&[&a], &|| a.gelu().mul(&r).sum());
}

#[test]
fn test_broadcasting() {
    let mut rng = Rng::new(3);
    let a = sample_tensor(&mut rng, &[2, 3, 4]);
    let bias = sample_tensor(&mut rng, &[4]);
    let pos = sample_tensor(&mut rng, &[3, 4]);
    let r = sample_tensor(&mut rng, &[2, 3, 4]);

    check_grads(&[&a, &bias], &|| a.add_bcast(&bias).mul(&r).sum());
    check_grads(&[&a, &pos], &|| a.add_bcast(&pos).mul(&r).sum());

    let s = sample_tensor(&mut rng, &[1, 5]);
    let r2 = sample_tensor(&mut rng, &[3, 5]);
    check_grads(&[&s], &|| s.repeat_rows(3).mul(&r2).sum());
}

#[test]
fn test_matrix_multiplication() {
    let mut rng = Rng::new(4);
    let x = sample_tensor(&mut rng, &[3, 4]);
    let w = sample_tensor(&mut rng, &[4, 5]);
    let r = sample_tensor(&mut rng, &[3, 5]);
    check_grads(&[&x, &w], &|| x.matmul(&w).mul(&r).sum());

    // Batched input
    let x3 = sample_tensor(&mut rng, &[2, 3, 4]);
    let r3 = sample_tensor(&mut rng, &[2, 3, 5]);
    check_grads(&[&x3, &w], &|| x3.matmul(&w).mul(&r3).sum());

    let a = sample_tensor(&mut rng, &[2, 3, 4]);
    let b = sample_tensor(&mut rng, &[2, 4, 5]);
    let rb = sample_tensor(&mut rng, &[2, 3, 5]);
    check_grads(&[&a, &b], &|| a.bmm(&b).mul(&rb).sum());

    let q = sample_tensor(&mut rng, &[2, 3, 4]);
    let k = sample_tensor(&mut rng, &[2, 5, 4]);
    let rq = sample_tensor(&mut rng, &[2, 3, 5]);
    check_grads(&[&q, &k], &|| q.bmm_t(&k).mul(&rq).sum());
}

#[test]
fn test_softmax_and_cross_entropy() {
    let mut rng = Rng::new(5);
    let s = sample_tensor(&mut rng, &[2, 4, 4]);
    let r = sample_tensor(&mut rng, &[2, 4, 4]);
    check_grads(&[&s], &|| s.causal_softmax().mul(&r).sum());

    let logits = sample_tensor(&mut rng, &[6, 5]);
    let targets = vec![1, 0, -1, 3, 2, 4]; // Includes masked row target (-1)
    check_grads(&[&logits], &|| logits.cross_entropy(&targets));
}

#[test]
fn test_layer_norm() {
    let mut rng = Rng::new(6);
    let x = sample_tensor(&mut rng, &[3, 8]);
    let g = sample_tensor(&mut rng, &[8]);
    let b = sample_tensor(&mut rng, &[8]);
    let r = sample_tensor(&mut rng, &[3, 8]);
    check_grads(&[&x, &g, &b], &|| x.layer_norm(&g, &b).mul(&r).sum());
}

#[test]
fn test_tensor_shaping_ops() {
    let mut rng = Rng::new(7);
    let a = sample_tensor(&mut rng, &[2, 3, 4]);
    let r = sample_tensor(&mut rng, &[24]);
    check_grads(&[&a], &|| a.reshape(&[24]).mul(&r).sum());

    let p1 = sample_tensor(&mut rng, &[2, 3]);
    let p2 = sample_tensor(&mut rng, &[2, 2]);
    let rc = sample_tensor(&mut rng, &[2, 5]);
    check_grads(&[&p1, &p2], &|| {
        Tensor::cat(&[p1.clone(), p2.clone()]).mul(&rc).sum()
    });

    let s = sample_tensor(&mut rng, &[3, 6]);
    let rs = sample_tensor(&mut rng, &[3, 2]);
    check_grads(&[&s], &|| s.slice_last(2, 2).mul(&rs).sum());

    let x4 = sample_tensor(&mut rng, &[2, 3, 4, 2]);
    let r4 = sample_tensor(&mut rng, &[2, 4, 3, 2]);
    check_grads(&[&x4], &|| x4.transpose12().mul(&r4).sum());

    let h1 = sample_tensor(&mut rng, &[2, 3]);
    let h2 = sample_tensor(&mut rng, &[2, 3]);
    let rst = sample_tensor(&mut rng, &[2, 2, 3]);
    check_grads(&[&h1, &h2], &|| {
        Tensor::stack_rows(&[h1.clone(), h2.clone()])
            .mul(&rst)
            .sum()
    });
}

#[test]
fn test_gather_accumulates_repeated_indices() {
    let mut rng = Rng::new(8);
    let w = sample_tensor(&mut rng, &[7, 4]);
    let idx = vec![0u32, 3, 6, 3]; // Index 3 occurs twice: grad must accumulate both contributions
    let r = sample_tensor(&mut rng, &[4, 4]);
    check_grads(&[&w], &|| w.gather_rows(&idx, &[4]).mul(&r).sum());
}

#[test]
fn test_known_analytical_values() {
    // Verify causal softmax normalization
    let s = Tensor::leaf(
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, -1.0, 0.5, 0.0],
        &[1, 3, 3],
    );
    let y = s.causal_softmax();
    let d = y.data();
    assert!((d[0] - 1.0).abs() < 1e-6); // Row 0 attends only to itself
    assert!((d[3] + d[4] - 1.0).abs() < 1e-6);
    assert!((d[6] + d[7] + d[8] - 1.0).abs() < 1e-6);
    let e = (1.0f32.exp(), 2.0f32.exp());
    assert!((d[4] - e.1 / (e.0 + e.1)).abs() < 1e-6);

    // Cross-entropy of uniform logits must equal ln(V)
    let logits = Tensor::zeros(&[4, 27]);
    let loss = logits.cross_entropy(&[1, 2, 3, 4]);
    assert!((loss.item() - (27.0f32).ln()).abs() < 1e-5);

    // LayerNorm standardization
    let mut rng = Rng::new(9);
    let x = Tensor::randn(&mut rng, &[2, 16], 3.0);
    let y = x.layer_norm(&Tensor::ones(&[16]), &Tensor::zeros(&[16]));
    let d = y.data();
    for r in 0..2 {
        let row = &d[r * 16..][..16];
        let mu: f32 = row.iter().sum::<f32>() / 16.0;
        let var: f32 = row.iter().map(|&v| (v - mu) * (v - mu)).sum::<f32>() / 16.0;
        assert!(mu.abs() < 1e-5);
        assert!((var - 1.0).abs() < 1e-3);
    }
}
