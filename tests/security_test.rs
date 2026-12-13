//! Security-focused tests for FASE B1c-1.
//!
//! Covers: LFI/path-traversal rejection in the MoE streamer, irregular matrix
//! rejection (no OOB panics), and rejection of excessive iteration counts (DoS).

use bgustalgorithms::algorithms::AlgorithmCatalog;
use bgustalgorithms::traits::AlgorithmInput;
use serde_json::json;
use std::collections::HashMap;

fn algo_input(data: serde_json::Value) -> AlgorithmInput {
    AlgorithmInput {
        params: HashMap::new(),
        data,
    }
}

#[test]
fn moe_weight_path_is_confined_to_models_dir() {
    // Isolate MODELS_DIR in a temp dir and stamp a single valid weight file.
    let models = std::env::temp_dir().join(format!("bgust_models_{}", std::process::id()));
    std::fs::create_dir_all(&models).expect("create temp models dir");
    std::fs::write(models.join("expert.bin"), vec![1u8; 16]).expect("write valid weight file");
    std::env::set_var("BGUST_MODELS_DIR", &models);

    let catalog = AlgorithmCatalog::new();
    let algo = catalog
        .get("moe_expert_streamer")
        .expect("moe_expert_streamer registered");

    let run_with_path = |path: serde_json::Value| {
        algo.run(algo_input(json!({
            "input_dim": 4,
            "num_experts": 2,
            "top_k": 1,
            "gating_weights": [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]],
            "input_vector": [1.0, 2.0, 3.0, 4.0],
            "weights_file_path": path
        })))
    };

    // A file inside MODELS_DIR with an allowed extension is accepted.
    assert!(
        run_with_path(json!("expert.bin")).is_ok(),
        "in-dir .bin must be allowed"
    );

    // Path traversal and foreign paths must be rejected.
    assert!(
        run_with_path(json!("../../etc/passwd")).is_err(),
        "traversal path must be rejected"
    );
    assert!(
        run_with_path(json!("/etc/shadow")).is_err(),
        "absolute foreign path must be rejected"
    );
    assert!(
        run_with_path(json!("../secret.bin")).is_err(),
        "sibling traversal must be rejected"
    );

    // Disallowed extensions must be rejected.
    assert!(
        run_with_path(json!("expert.txt")).is_err(),
        "disallowed extension must be rejected"
    );
}

#[test]
fn hmm_rejects_irregular_matrices() {
    let catalog = AlgorithmCatalog::new();
    let algo = catalog.get("hmm").expect("hmm registered");

    // trans_prob second row is short -> must be rejected, not panic.
    let out = algo.run(algo_input(json!({
        "states": ["s1", "s2"],
        "observations": ["o1", "o2"],
        "start_prob": [0.5, 0.5],
        "trans_prob": [[0.5, 0.5], [0.9]],
        "emit_prob": [[0.5, 0.5], [0.5, 0.5]],
        "observed_sequence": ["o1", "o2"],
        "mode": "viterbi"
    })));
    assert!(out.is_err(), "irregular trans_prob must be rejected");

    // emit_prob with wrong column count -> rejected.
    let out2 = algo.run(algo_input(json!({
        "states": ["s1", "s2"],
        "observations": ["o1", "o2"],
        "start_prob": [0.5, 0.5],
        "trans_prob": [[0.5, 0.5], [0.5, 0.5]],
        "emit_prob": [[0.5], [0.5, 0.5]],
        "observed_sequence": ["o1", "o2"],
        "mode": "viterbi"
    })));
    assert!(out2.is_err(), "irregular emit_prob must be rejected");

    // start_prob length mismatch -> rejected.
    let out3 = algo.run(algo_input(json!({
        "states": ["s1", "s2"],
        "observations": ["o1"],
        "start_prob": [0.5],
        "trans_prob": [[0.5, 0.5], [0.5, 0.5]],
        "emit_prob": [[0.5], [0.5]],
        "observed_sequence": ["o1"],
        "mode": "viterbi"
    })));
    assert!(out3.is_err(), "mismatched start_prob must be rejected");
}

#[test]
fn nash_rejects_irregular_matrices() {
    let catalog = AlgorithmCatalog::new();
    let algo = catalog.get("nash_equilibrium").expect("nash registered");

    // Jagged row_payoffs -> must be rejected, not panic.
    let out = algo.run(algo_input(json!({
        "matrix": {
            "row_payoffs": [[1.0, 2.0], [3.0]],
            "col_payoffs": [[1.0, 2.0], [3.0, 4.0]]
        },
        "max_iterations": 500
    })));
    assert!(out.is_err(), "jagged row_payoffs must be rejected");

    // col_payoffs shape mismatch -> rejected.
    let out2 = algo.run(algo_input(json!({
        "matrix": {
            "row_payoffs": [[1.0, 2.0], [3.0, 4.0]],
            "col_payoffs": [[1.0, 2.0, 3.0]]
        },
        "max_iterations": 500
    })));
    assert!(out2.is_err(), "mismatched col_payoffs must be rejected");
}

#[test]
fn algorithms_reject_excessive_iterations() {
    let catalog = AlgorithmCatalog::new();
    let too_many = 100_001usize;

    let mc = catalog.get("monte_carlo_risk").expect("monte_carlo registered");
    assert!(
        mc.run(algo_input(json!({
            "iterations": too_many,
            "base_success_rate": 0.8,
            "token_cost_per_doc": 0.01,
            "num_docs": 10
        })))
        .is_err(),
        "monte_carlo_risk excessive iterations must be rejected"
    );

    let nash = catalog.get("nash_equilibrium").expect("nash registered");
    assert!(
        nash.run(algo_input(json!({
            "matrix": {
                "row_payoffs": [[1.0, -1.0], [-1.0, 1.0]],
                "col_payoffs": [[-1.0, 1.0], [1.0, -1.0]]
            },
            "max_iterations": too_many
        })))
        .is_err(),
        "nash_equilibrium excessive iterations must be rejected"
    );

    let pr = catalog.get("pagerank").expect("pagerank registered");
    assert!(
        pr.run(algo_input(json!({
            "nodes": ["A"],
            "edges": {},
            "max_iterations": too_many
        })))
        .is_err(),
        "pagerank excessive iterations must be rejected"
    );

    let lr = catalog.get("linear_regression").expect("linear registered");
    assert!(
        lr.run(algo_input(json!({
            "x": [1.0],
            "y": [1.0],
            "epochs": too_many
        })))
        .is_err(),
        "linear_regression excessive epochs must be rejected"
    );

    let logr = catalog.get("logistic_regression").expect("logistic registered");
    assert!(
        logr.run(algo_input(json!({
            "x": [1.0],
            "y": [1.0],
            "epochs": too_many
        })))
        .is_err(),
        "logistic_regression excessive epochs must be rejected"
    );
}
