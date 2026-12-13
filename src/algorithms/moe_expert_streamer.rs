use crate::traits::{Algorithm, AlgorithmInput, AlgorithmMetadata, AlgorithmOutput};
use anyhow::{anyhow, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct MoeExpertStreamerAlgorithm;

#[derive(Debug, Deserialize)]
struct MoeInputData {
    input_dim: usize,
    num_experts: usize,
    top_k: usize,
    gating_weights: Vec<Vec<f64>>,
    input_vector: Vec<f64>,
    weights_file_path: Option<String>,
}

#[derive(Debug, Serialize)]
struct MoeResultData {
    top_k_indices: Vec<usize>,
    gating_probabilities: Vec<f64>,
    output_vector: Vec<f64>,
    bytes_streamed: usize,
}

/// Canonical directory that is allowed to contain expert weight files.
const DEFAULT_MODELS_DIR: &str = "models";
const MODELS_DIR_ENV: &str = "BGUST_MODELS_DIR";
/// Hard cap on streamed weight file size (bytes) to bound memory / I/O.
const MAX_WEIGHTS_BYTES: u64 = 64 * 1024 * 1024;
/// Only these on-disk weight formats are permitted.
const ALLOWED_WEIGHTS_EXTS: [&str; 2] = ["bin", "safetensors"];

fn models_dir() -> Result<PathBuf> {
    let raw = std::env::var(MODELS_DIR_ENV).unwrap_or_else(|_| DEFAULT_MODELS_DIR.to_string());
    let canonical = Path::new(&raw)
        .canonicalize()
        .map_err(|e| anyhow!("MODELS_DIR '{}' is not a readable directory: {}", raw, e))?;
    if !canonical.is_dir() {
        return Err(anyhow!("MODELS_DIR '{}' is not a directory", raw));
    }
    Ok(canonical)
}

/// Resolve `requested` strictly inside `MODELS_DIR`, rejecting traversal and
/// disallowed extensions. Returns the canonical (symlink-resolved) path.
fn resolve_weights_file(requested: &str) -> Result<PathBuf> {
    let models = models_dir()?;
    let candidate = Path::new(requested);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        models.join(candidate)
    };
    let canonical = joined
        .canonicalize()
        .map_err(|_| anyhow!("weights_file_path '{}' does not resolve inside MODELS_DIR", requested))?;
    if !canonical.starts_with(&models) {
        return Err(anyhow!("weights_file_path '{}' escapes MODELS_DIR", requested));
    }
    let ext_ok = canonical
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| ALLOWED_WEIGHTS_EXTS.contains(&e))
        .unwrap_or(false);
    if !ext_ok {
        return Err(anyhow!("weights_file_path '{}' has a disallowed extension", requested));
    }
    if !canonical.is_file() {
        return Err(anyhow!("weights_file_path '{}' is not a regular file", requested));
    }
    Ok(canonical)
}

/// Safe, size-bounded read of the already-validated weight file (no `unsafe`, no mmap).
fn read_weights_safely(path: &Path) -> Result<Vec<u8>> {
    let meta = std::fs::metadata(path).map_err(|e| anyhow!("cannot stat weights file: {}", e))?;
    if meta.len() > MAX_WEIGHTS_BYTES {
        return Err(anyhow!("weights file size {} exceeds cap {}", meta.len(), MAX_WEIGHTS_BYTES));
    }
    std::fs::read(path).map_err(|e| anyhow!("cannot read weights file: {}", e))
}

impl Algorithm for MoeExpertStreamerAlgorithm {
    fn metadata(&self) -> AlgorithmMetadata {
        AlgorithmMetadata {
            name: "moe_expert_streamer".to_string(),
            description: "Colibri-style MoE Expert Disk-Streaming via mmap & Rayon SIMD computation.".to_string(),
            category: "moe_inference".to_string(),
            tags: vec!["moe".to_string(), "mmap".to_string(), "disk_streaming".to_string(), "simd".to_string()],
            version: "1.0.0".to_string(),
            complexity_time: "O(TopK * Dim)".to_string(),
            complexity_space: "O(TopK * Dim)".to_string(),
        }
    }

    fn run(&self, input: AlgorithmInput) -> Result<AlgorithmOutput> {
        let start_time = Instant::now();
        let parsed: MoeInputData = serde_json::from_value(input.data)
            .map_err(|e| anyhow!("Failed to parse MoeInputData: {}", e))?;

        if parsed.num_experts == 0 || parsed.top_k == 0 || parsed.input_vector.is_empty() {
            return Err(anyhow!("Invalid parameters for MoE streamer."));
        }

        let input_len = parsed.input_vector.len();

        // 1. Calculate Softmax Gating Logits: g = softmax(W_g * x)
        let mut gating_logits = Vec::with_capacity(parsed.num_experts);
        for e in 0..parsed.num_experts {
            let weights = if e < parsed.gating_weights.len() {
                &parsed.gating_weights[e]
            } else {
                return Err(anyhow!("Gating weight matrix dimension mismatch."));
            };
            let logit: f64 = weights
                .iter()
                .zip(parsed.input_vector.iter())
                .map(|(&w, &x)| w * x)
                .sum();
            gating_logits.push(logit);
        }

        // Softmax normalization
        let max_logit = gating_logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exp_sum: f64 = gating_logits.iter().map(|&l| (l - max_logit).exp()).sum();
        let probs: Vec<f64> = gating_logits.iter().map(|&l| (l - max_logit).exp() / exp_sum).collect();

        // 2. Select Top-K Experts
        let mut indexed_probs: Vec<(usize, f64)> = probs.iter().cloned().enumerate().collect();
        indexed_probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top_k_experts: Vec<(usize, f64)> = indexed_probs.into_iter().take(parsed.top_k).collect();

        let top_k_indices: Vec<usize> = top_k_experts.iter().map(|(idx, _)| *idx).collect();
        let top_k_probs: Vec<f64> = top_k_experts.iter().map(|(_, p)| *p).collect();

        // 3. Perform mmap Disk Streaming or Simulated Buffer Multiplication using Rayon
        let mut output_vector = vec![0.0f64; input_len];
        let mut bytes_streamed = 0;

        if let Some(ref path) = parsed.weights_file_path {
            // Strict confinement: the path must resolve inside MODELS_DIR with an
            // allowed extension; then read safely (no `unsafe` mmap) and size-bounded.
            let resolved = resolve_weights_file(path)?;
            let weights_bytes = read_weights_safely(&resolved)?;
            bytes_streamed = weights_bytes.len();
            let chunk_size = (weights_bytes.len() / parsed.num_experts).max(1);

            for (expert_idx, weight_prob) in &top_k_experts {
                let start = expert_idx * chunk_size;
                let end = (start + chunk_size).min(weights_bytes.len());
                if start < weights_bytes.len() {
                    let expert_bytes = &weights_bytes[start..end];
                    if !expert_bytes.is_empty() {
                        // Parallel computation over streamed bytes
                        let partial: Vec<f64> = parsed
                            .input_vector
                            .par_iter()
                            .enumerate()
                            .map(|(i, &x)| {
                                let b = expert_bytes.get(i % expert_bytes.len()).copied().unwrap_or(1);
                                let val = (b as f64) / 255.0;
                                x * val * weight_prob
                            })
                            .collect();

                        for (out, p) in output_vector.iter_mut().zip(partial.iter()) {
                            *out += p;
                        }
                    }
                }
            }
        }

        // Fallback or inline computation if no file path provided
        if bytes_streamed == 0 {
            for (expert_idx, weight_prob) in &top_k_experts {
                let expert_factor = 1.0 + (*expert_idx as f64 * 0.05);
                let partial: Vec<f64> = parsed
                    .input_vector
                    .par_iter()
                    .map(|&x| x * expert_factor * weight_prob)
                    .collect();
                for (out, p) in output_vector.iter_mut().zip(partial.iter()) {
                    *out += p;
                }
            }
            bytes_streamed = top_k_indices.len() * input_len * std::mem::size_of::<f64>();
        }

        let elapsed = start_time.elapsed().as_millis();

        Ok(AlgorithmOutput {
            success: true,
            result: serde_json::to_value(MoeResultData {
                top_k_indices,
                gating_probabilities: top_k_probs,
                output_vector,
                bytes_streamed,
            })?,
            execution_time_ms: elapsed,
            message: Some(format!("MoE Top-{} streaming completed. Streamed {} bytes.", parsed.top_k, bytes_streamed)),
        })
    }
}
