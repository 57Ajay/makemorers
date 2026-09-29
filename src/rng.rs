//! Deterministic pseudo-random number generator (PRNG).
//!
//! Uses splitmix64 for seed expansion and xoshiro256** for state updates,
//! paired with the Box-Muller transform for standard normal samples.
//! Built purely with standard library primitives.

pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Initialize PRNG with a 64-bit seed using splitmix64 expansion.
    pub fn new(seed: u64) -> Rng {
        let mut sm = seed;
        let mut next = || {
            sm = sm.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        };
        Rng {
            s: [next(), next(), next(), next()],
        }
    }

    /// Generate next pseudo-random 64-bit unsigned integer via xoshiro256**.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Sample uniform float in [0.0, 1.0).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Sample standard normal distribution N(0, 1) via Box-Muller transform.
    pub fn normal(&mut self) -> f32 {
        let u1 = (self.uniform() as f64).max(1e-12);
        let u2 = self.uniform() as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    /// Sample uniform integer in [0, n).
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "n must be non-zero");
        (self.next_u64() % n as u64) as usize
    }

    /// In-place Fisher-Yates slice shuffle.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rng_determinism() {
        let mut rng1 = Rng::new(1337);
        let mut rng2 = Rng::new(1337);
        for _ in 0..100 {
            assert_eq!(rng1.next_u64(), rng2.next_u64());
        }
    }

    #[test]
    fn test_uniform_range() {
        let mut rng = Rng::new(42);
        for _ in 0..1000 {
            let val = rng.uniform();
            assert!((0.0..1.0).contains(&val));
        }
    }

    #[test]
    fn test_normal_distribution_stats() {
        let mut rng = Rng::new(42);
        let n = 20_000;
        let mut sum = 0.0f64;
        let mut sq_sum = 0.0f64;
        for _ in 0..n {
            let val = rng.normal() as f64;
            sum += val;
            sq_sum += val * val;
        }
        let mean = sum / (n as f64);
        let variance = (sq_sum / (n as f64)) - (mean * mean);

        assert!(mean.abs() < 0.05, "Mean diverged: {}", mean);
        assert!((variance - 1.0).abs() < 0.05, "Variance diverged: {}", variance);
    }

    #[test]
    fn test_shuffle() {
        let mut rng = Rng::new(42);
        let mut items = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let original = items.clone();
        rng.shuffle(&mut items);
        assert_ne!(items, original);
        let mut sorted = items.clone();
        sorted.sort();
        assert_eq!(sorted, original);
    }
}
