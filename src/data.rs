//! Character-level dataset loading and tokenization utilities.
//!
//! Mirrors Karpathy's CharDataset:
//! - Words are padded to `max_word_length + 1` tokens.
//! - Token 0 represents the boundary token (<START> and <STOP>).
//! - Target value `-1` masks the loss over trailing padding positions.

use std::collections::{HashMap, HashSet};

use crate::rng::Rng;

pub struct CharDataset {
    pub words: Vec<String>,
    set: HashSet<String>,
    pub chars: Vec<char>,
    pub max_word_length: usize,
    stoi: HashMap<char, u32>,
    itos: HashMap<u32, char>,
}

impl CharDataset {
    pub fn new(words: Vec<String>, chars: Vec<char>, max_word_length: usize) -> CharDataset {
        let stoi: HashMap<char, u32> = chars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i as u32 + 1))
            .collect();
        let itos: HashMap<u32, char> = stoi.iter().map(|(&c, &i)| (i, c)).collect();
        let set = words.iter().cloned().collect();
        CharDataset {
            words,
            set,
            chars,
            max_word_length,
            stoi,
            itos,
        }
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn contains(&self, word: &str) -> bool {
        self.set.contains(word)
    }

    /// Total vocabulary size including special 0 token.
    pub fn vocab_size(&self) -> usize {
        self.chars.len() + 1
    }

    /// Output sequence length (1 leading <START> token + characters).
    pub fn output_length(&self) -> usize {
        self.max_word_length + 1
    }

    /// Encode string into integer token IDs.
    pub fn encode(&self, word: &str) -> Vec<u32> {
        word.chars().map(|c| self.stoi[&c]).collect()
    }

    /// Decode integer token IDs into string.
    pub fn decode(&self, ix: &[u32]) -> String {
        ix.iter().map(|i| self.itos[i]).collect()
    }

    /// Extract single input-target pair: `(x, y)`.
    pub fn get_item(&self, i: usize) -> (Vec<u32>, Vec<i32>) {
        let ix = self.encode(&self.words[i]);
        let t = self.output_length();
        let mut x = vec![0u32; t];
        let mut y = vec![0i32; t];
        x[1..1 + ix.len()].copy_from_slice(&ix);
        for (j, &c) in ix.iter().enumerate() {
            y[j] = c as i32;
        }
        // Predict 0 (<STOP>) immediately after the word; mask subsequent padding with -1
        for v in y.iter_mut().skip(ix.len() + 1) {
            *v = -1;
        }
        (x, y)
    }

    /// Sample random mini-batch with replacement.
    pub fn sample_batch(&self, rng: &mut Rng, batch_size: usize) -> (Vec<u32>, Vec<i32>) {
        let t = self.output_length();
        let mut xs = Vec::with_capacity(batch_size * t);
        let mut ys = Vec::with_capacity(batch_size * t);
        for _ in 0..batch_size {
            let (x, y) = self.get_item(rng.below(self.len()));
            xs.extend_from_slice(&x);
            ys.extend_from_slice(&y);
        }
        (xs, ys)
    }

    /// Sample deterministic batch by indices for validation evaluation.
    pub fn take_batch(&self, indices: &[usize]) -> (Vec<u32>, Vec<i32>) {
        let t = self.output_length();
        let mut xs = Vec::with_capacity(indices.len() * t);
        let mut ys = Vec::with_capacity(indices.len() * t);
        for &i in indices {
            let (x, y) = self.get_item(i);
            xs.extend_from_slice(&x);
            ys.extend_from_slice(&y);
        }
        (xs, ys)
    }
}

/// Load non-empty lines from dataset file.
pub fn load_words(path: &str) -> std::io::Result<Vec<String>> {
    let data = std::fs::read_to_string(path)?;
    Ok(data
        .lines()
        .map(|w| w.trim().to_string())
        .filter(|w| !w.is_empty())
        .collect())
}

/// Split words into training and validation datasets.
pub fn create_datasets(words: Vec<String>, split_rng: &mut Rng) -> (CharDataset, CharDataset) {
    let mut chars: Vec<char> = {
        let set: HashSet<char> = words.iter().flat_map(|w| w.chars()).collect();
        set.into_iter().collect()
    };
    chars.sort();
    let max_word_length = words.iter().map(|w| w.chars().count()).max().unwrap();

    let test_set_size = 1000.min(words.len() / 10);
    let mut rp: Vec<usize> = (0..words.len()).collect();
    split_rng.shuffle(&mut rp);
    let train_words: Vec<String> = rp[..words.len() - test_set_size]
        .iter()
        .map(|&i| words[i].clone())
        .collect();
    let test_words: Vec<String> = rp[words.len() - test_set_size..]
        .iter()
        .map(|&i| words[i].clone())
        .collect();

    (
        CharDataset::new(train_words, chars.clone(), max_word_length),
        CharDataset::new(test_words, chars, max_word_length),
    )
}
