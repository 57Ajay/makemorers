//! Command-line interface for makemore: training and autoregressive sampling.
//!
//! Supports all six model architectures:
//! `bigram`, `mlp`, `rnn`, `gru`, `bow`, `transformer`.
//! Includes interactive sampling REPL, prompt completion, and checkpoint resumption.

use std::time::Instant;

use makemorers::checkpoint::{self, Meta};
use makemorers::data::{create_datasets, load_words, CharDataset};
use makemorers::model::{self, build_model, Model, ModelConfig};
use makemorers::optim::AdamW;
use makemorers::rng::Rng;

struct Args {
    input_file: String,
    work_dir: String,
    resume: bool,
    sample_only: bool,
    interactive: bool,
    prompt: Option<String>,
    max_steps: i64,
    seed: u64,
    top_k: i64,
    temperature: f32,
    num_samples: usize,
    kind: String,
    n_layer: usize,
    n_head: usize,
    n_embd: usize,
    n_embd2: usize,
    batch_size: usize,
    learning_rate: f32,
    weight_decay: f32,
}

const USAGE: &str = "makemore-rs: character-level language models, from scratch

USAGE: makemore [OPTIONS]

  --input-file <path>     one word per line dataset (default: names.txt)
  --work-dir <dir>        output directory for model.bin (default: out)
  --type <name>           bigram|mlp|rnn|gru|bow|transformer (default: transformer)
  --resume                continue training from work-dir/model.bin
  --sample-only           load work-dir/model.bin, print samples, exit
  --prompt <chars>        complete a starting prefix instead of sampling from scratch
  --interactive           REPL: type prefixes, get completions ('quit' to exit)
  --max-steps <n>         optimization steps, -1 = run until Ctrl-C (default: -1)
  --seed <n>              rng seed (default: 3407)
  --n-layer <n>           transformer layers (default: 4)
  --n-head <n>            attention heads (default: 4)
  --n-embd <n>            main width (default: 64)
  --n-embd2 <n>           secondary width: hidden/cell size (default: 64)
  --batch-size <n>        (default: 32)
  --learning-rate <f>     (default: 5e-4)
  --weight-decay <f>      (default: 0.01)
  --temperature <f>       sampling temperature (default: 1.0)
  --top-k <n>             top-k sampling, -1 = off (default: -1)
  --num-samples <n>       names to print when sampling (default: 50)
";

fn parse_args() -> Args {
    let mut a = Args {
        input_file: "names.txt".into(),
        work_dir: "out".into(),
        resume: false,
        sample_only: false,
        interactive: false,
        prompt: None,
        max_steps: -1,
        seed: 3407,
        top_k: -1,
        temperature: 1.0,
        num_samples: 50,
        kind: "transformer".into(),
        n_layer: 4,
        n_head: 4,
        n_embd: 64,
        n_embd2: 64,
        batch_size: 32,
        learning_rate: 5e-4,
        weight_decay: 0.01,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let next = |i: &mut usize| -> String {
        *i += 1;
        argv.get(*i)
            .unwrap_or_else(|| panic!("missing value for {}", argv[*i - 1]))
            .clone()
    };
    while i < argv.len() {
        match argv[i].as_str() {
            "--input-file" | "-i" => a.input_file = next(&mut i),
            "--work-dir" | "-o" => a.work_dir = next(&mut i),
            "--resume" => a.resume = true,
            "--sample-only" => a.sample_only = true,
            "--interactive" => a.interactive = true,
            "--prompt" => a.prompt = Some(next(&mut i)),
            "--max-steps" => a.max_steps = next(&mut i).parse().unwrap(),
            "--seed" => a.seed = next(&mut i).parse().unwrap(),
            "--top-k" => a.top_k = next(&mut i).parse().unwrap(),
            "--temperature" => a.temperature = next(&mut i).parse().unwrap(),
            "--num-samples" => a.num_samples = next(&mut i).parse().unwrap(),
            "--type" => a.kind = next(&mut i),
            "--n-layer" => a.n_layer = next(&mut i).parse().unwrap(),
            "--n-head" => a.n_head = next(&mut i).parse().unwrap(),
            "--n-embd" => a.n_embd = next(&mut i).parse().unwrap(),
            "--n-embd2" => a.n_embd2 = next(&mut i).parse().unwrap(),
            "--batch-size" | "-b" => a.batch_size = next(&mut i).parse().unwrap(),
            "--learning-rate" | "-l" => a.learning_rate = next(&mut i).parse().unwrap(),
            "--weight-decay" | "-w" => a.weight_decay = next(&mut i).parse().unwrap(),
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}\n{USAGE}");
                std::process::exit(1);
            }
        }
        i += 1;
    }
    a
}

fn evaluate(
    model: &dyn Model,
    ds: &CharDataset,
    rng: &mut Rng,
    batch_size: usize,
    max_batches: usize,
) -> f32 {
    let mut order: Vec<usize> = (0..ds.len()).collect();
    rng.shuffle(&mut order);
    let t = ds.output_length();
    let mut losses = Vec::new();
    for chunk in order.chunks(batch_size).take(max_batches) {
        let (x, y) = ds.take_batch(chunk);
        let loss = model::loss(model, &x, &y, chunk.len(), t);
        losses.push(loss.item());
    }
    losses.iter().sum::<f32>() / losses.len() as f32
}

fn clean_prompt(raw: &str, train: &CharDataset) -> Option<String> {
    let p = raw.trim().to_lowercase();
    for c in p.chars() {
        if !train.chars.contains(&c) {
            println!(
                "'{c}' is not in the vocabulary ({}) - letters only",
                train.chars.iter().collect::<String>()
            );
            return None;
        }
    }
    Some(p)
}

fn print_samples(
    model: &dyn Model,
    train: &CharDataset,
    test: &CharDataset,
    rng: &mut Rng,
    num: usize,
    temperature: f32,
    top_k: Option<usize>,
    prompt: &str,
) {
    let prefix = train.encode(prompt);
    let max_new = train.output_length() - 1;
    if prefix.len() >= max_new {
        println!("prompt '{prompt}' is already at max word length ({max_new} chars)");
        return;
    }
    let steps = max_new - prefix.len();
    let mut init = vec![0u32];
    init.extend_from_slice(&prefix);
    let rows = model::generate(
        model,
        rng,
        num,
        steps,
        train.vocab_size(),
        temperature,
        top_k,
        &init,
    );
    let plen = prefix.len();
    let (mut in_train, mut in_test, mut new) = (Vec::new(), Vec::new(), Vec::new());
    for row in rows {
        let body = &row[1..];
        let cut = plen
            + body[plen..]
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(body.len() - plen);
        let word = train.decode(&body[..cut]);
        if train.contains(&word) {
            in_train.push(word);
        } else if test.contains(&word) {
            in_test.push(word);
        } else {
            new.push(word);
        }
    }
    println!("{}", "-".repeat(80));
    if !prompt.is_empty() {
        println!("completions of '{prompt}':");
    }
    for (lst, desc) in [(in_train, "in train"), (in_test, "in test"), (new, "new")] {
        println!("{} samples that are {}:", lst.len(), desc);
        for w in lst {
            println!("{w}");
        }
    }
    println!("{}", "-".repeat(80));
}

fn interactive(
    model: &dyn Model,
    train: &CharDataset,
    test: &CharDataset,
    rng: &mut Rng,
    num: usize,
    temperature: f32,
    top_k: Option<usize>,
) {
    use std::io::Write;
    println!("interactive mode - type a prefix (empty = free generation), 'quit' to exit");
    loop {
        print!("prefix> ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim();
        if line == "quit" || line == "exit" {
            break;
        }
        if let Some(p) = clean_prompt(line, train) {
            print_samples(model, train, test, rng, num, temperature, top_k, &p);
        }
    }
}

fn main() {
    let args = parse_args();
    std::fs::create_dir_all(&args.work_dir).expect("cannot create work dir");
    let model_path = format!("{}/model.bin", args.work_dir);

    let loaded = if args.resume || args.sample_only || args.interactive {
        Some(checkpoint::load(&model_path).expect("cannot load checkpoint (train a model first)"))
    } else {
        None
    };
    let split_seed = loaded.as_ref().map_or(args.seed, |(m, _)| m.seed);

    let words = load_words(&args.input_file).expect("cannot read input file");
    let mut split_rng = Rng::new(split_seed);
    let (train_ds, test_ds) = create_datasets(words, &mut split_rng);
    let vocab_size = train_ds.vocab_size();
    let block_size = train_ds.output_length();
    println!("dataset: vocab_size={vocab_size}, block_size={block_size}");

    let (kind, cfg, mut best_loss) = match &loaded {
        Some((meta, _)) => {
            let ds_chars: String = train_ds.chars.iter().collect();
            assert_eq!(
                meta.chars, ds_chars,
                "checkpoint vocabulary does not match input file"
            );
            (meta.kind.clone(), meta.cfg, Some(meta.best_loss))
        }
        None => (
            args.kind.clone(),
            ModelConfig {
                vocab_size,
                block_size,
                n_layer: args.n_layer,
                n_head: args.n_head,
                n_embd: args.n_embd,
                n_embd2: args.n_embd2,
            },
            None,
        ),
    };

    let mut init_rng = Rng::new(args.seed ^ 0x6D616B65_6D6F7265);
    let model = build_model(&kind, &cfg, &mut init_rng);
    println!("model: {kind} | #params: {}", model::num_params(&*model));

    if let Some((_, params)) = &loaded {
        println!("resuming from existing model in workdir");
        checkpoint::restore(&model.params(), params);
    }

    let mut rng = Rng::new(args.seed);
    let top_k = if args.top_k > 0 {
        Some(args.top_k as usize)
    } else {
        None
    };
    let prompt = match &args.prompt {
        Some(raw) => clean_prompt(raw, &train_ds).unwrap_or_else(|| std::process::exit(1)),
        None => String::new(),
    };

    if args.interactive {
        interactive(
            &*model,
            &train_ds,
            &test_ds,
            &mut rng,
            args.num_samples,
            args.temperature,
            top_k,
        );
        return;
    }
    if args.sample_only {
        print_samples(
            &*model,
            &train_ds,
            &test_ds,
            &mut rng,
            args.num_samples,
            args.temperature,
            top_k,
            &prompt,
        );
        return;
    }

    let params = model.params();
    let mut opt = AdamW::new(
        params.iter().map(|(_, p)| p.clone()).collect(),
        args.learning_rate,
        args.weight_decay,
    );

    let t_len = train_ds.output_length();
    let mut step: u64 = 0;
    loop {
        let t0 = Instant::now();
        let (x, y) = train_ds.sample_batch(&mut rng, args.batch_size);
        let loss = model::loss(&*model, &x, &y, args.batch_size, t_len);
        assert!(loss.item().is_finite(), "loss diverged at step {step}");
        opt.zero_grad();
        loss.backward();
        opt.step();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        if step % 10 == 0 {
            println!(
                "step {step} | loss {:.4} | step time {ms:.2}ms",
                loss.item()
            );
        }

        if step > 0 && step % 500 == 0 {
            let train_loss = evaluate(&*model, &train_ds, &mut rng, 100, 10);
            let test_loss = evaluate(&*model, &test_ds, &mut rng, 100, 10);
            println!("step {step} train loss: {train_loss:.4} test loss: {test_loss:.4}");
            if best_loss.map_or(true, |b| test_loss < b) {
                println!(
                    "test loss {test_loss:.4} is best so far, saving model to {model_path}"
                );
                best_loss = Some(test_loss);
                let meta = Meta {
                    kind: kind.clone(),
                    chars: train_ds.chars.iter().collect(),
                    seed: split_seed,
                    best_loss: test_loss,
                    cfg,
                };
                checkpoint::save(&model_path, &meta, &params).expect("failed to save checkpoint");
            }
        }

        if step > 0 && step % 200 == 0 {
            print_samples(
                &*model,
                &train_ds,
                &test_ds,
                &mut rng,
                10,
                args.temperature,
                top_k,
                "",
            );
        }

        step += 1;
        if args.max_steps >= 0 && step >= args.max_steps as u64 {
            break;
        }
    }

    println!("training complete. generated samples:");
    print_samples(
        &*model,
        &train_ds,
        &test_ds,
        &mut rng,
        args.num_samples,
        args.temperature,
        top_k,
        &prompt,
    );
}
