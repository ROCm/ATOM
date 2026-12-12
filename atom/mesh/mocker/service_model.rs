// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The service-time model of the virtual workers: how long a unit takes over a request, so
//! that a request's time to first token depends on the unit's queue and on the prompt
//! tokens the unit's cache did not hold.
//!
//! A request is read first, which is what a server does before its engine sees the prompt
//! (parsing, rendering, tokenizing) and takes no place in the unit. A unit then runs at
//! most `max_num_seqs` requests; the others wait in the order they came. A request that
//! runs restores what it reuses of the lower tier, and prefills the prompt tokens it
//! missed in the unit's steps: a step prefills at most `max_num_batched_tokens` tokens,
//! taken from the running requests in the order they were admitted, so a long prompt takes
//! several steps and a later request waits for its share of a step. Where the engine
//! bounds what one prompt gets of a step (`long_prefill_token_threshold`), a long prompt
//! leaves the rest of the step to the requests behind it. After the hand-off and
//! its first decode step the request's first token is out, and each further token takes a
//! decode step.
//!
//! The units of a P/D pair share that work. A prefill unit computes the prompt and answers
//! when it has: its table gives the steps. A decode unit computes none of it: it waits for
//! the prefill unit, takes the hand-off time of the blocks it receives, and then a slot of
//! its own for the decode steps.
//!
//! Every time comes from a calibration table, measured on an engine without competing
//! requests. The table names the serving configuration it was measured on, and a unit
//! serves with it only if that is the configuration the unit stands for.

use std::{fs, path::Path, time::Duration};

use serde::{Deserialize, Serialize};

/// The serving configuration a calibration table was measured on.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct Fingerprint {
    pub model: String,
    /// The engine: `vllm`, `atom` or `sglang`. A table that names none is for any.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub backend: String,
    /// How the model is spread over devices, as `TP8`.
    pub parallelism: String,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    /// The most tokens of one step a single prompt gets while the unit has other requests,
    /// as vLLM's `long_prefill_token_threshold`; 0, the engines' default, for no bound but
    /// the step's.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub long_prefill_token_threshold: usize,
    /// Tokens per KV block.
    pub block_tokens: usize,
}

fn is_zero(tokens: &usize) -> bool {
    *tokens == 0
}

/// The times of a unit's work, in milliseconds.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Calibration {
    pub fingerprint: Fingerprint,
    /// A prefill step by the tokens of its batch: `[tokens, ms]` points in rising order
    /// of tokens, interpolated between and held past the last.
    pub prefill_step_ms: Vec<(usize, f64)>,
    /// What a step takes more for each running request.
    pub per_request_ms: f64,
    /// The engine schedules a step while the one before still runs, as vLLM does with
    /// its queue of two batches: where a unit is busy a request's prefill then takes the
    /// rest of the step that runs and the step after it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub schedules_ahead: bool,
    /// Reading a request, before the engine sees its prompt.
    pub read_prompt_ms: f64,
    /// Restoring one token from the lower tier.
    pub restore_ms_per_token: f64,
    /// From the end of a prefill to the first decode step: the P to D hand-off.
    pub handoff_ms: f64,
    /// What the hand-off takes more for each token whose blocks a decode unit receives.
    #[serde(default)]
    pub handoff_ms_per_token: f64,
    /// A request's first decode step.
    pub decode_first_step_ms: f64,
    /// Each later decode step, one token.
    pub decode_step_ms: f64,
}

impl Calibration {
    /// Reads a table, which must be usable.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let table: Self = serde_json::from_str(&fs::read_to_string(path)?)?;
        table.usable()?;
        Ok(table)
    }

    /// A usable table has points for a prefill step, in rising order, and no negative
    /// time.
    pub fn usable(&self) -> Result<(), String> {
        let times = [
            self.per_request_ms,
            self.read_prompt_ms,
            self.restore_ms_per_token,
            self.handoff_ms,
            self.handoff_ms_per_token,
            self.decode_first_step_ms,
            self.decode_step_ms,
        ];
        let points = &self.prefill_step_ms;
        let rising = points.windows(2).all(|pair| pair[0].0 < pair[1].0);
        let timed = |ms: &f64| ms.is_finite() && *ms >= 0.0;
        if points.is_empty()
            || !rising
            || !times.iter().chain(points.iter().map(|p| &p.1)).all(timed)
        {
            return Err(
                "a calibration table needs prefill step points in rising order of \
                tokens, and times that are not negative"
                    .into(),
            );
        }
        Ok(())
    }

    /// Refuses a table measured on another serving configuration than `serving`. A table
    /// that names no backend is for any.
    pub fn check(&self, serving: &Fingerprint) -> Result<(), String> {
        let any_backend = Fingerprint {
            backend: serving.backend.clone(),
            ..self.fingerprint.clone()
        };
        let named = match self.fingerprint.backend.is_empty() {
            true => &any_backend,
            false => &self.fingerprint,
        };
        if named == serving {
            return Ok(());
        }
        Err(format!(
            "the calibration table was measured on {:?}, not on the serving configuration \
             {:?}",
            self.fingerprint, serving
        ))
    }

    /// A step that prefills `batch_tokens` tokens while `running` requests run.
    pub fn step(&self, batch_tokens: usize, running: usize) -> Duration {
        let points = &self.prefill_step_ms;
        let after = points.partition_point(|(tokens, _)| *tokens < batch_tokens);
        let prefill = match (
            after.checked_sub(1).map(|before| points[before]),
            points.get(after),
        ) {
            // Under the first point a step takes its share of the first point's time.
            (None, Some(&(tokens, ms))) => ms * batch_tokens as f64 / tokens.max(1) as f64,
            (Some((from, low)), Some(&(to, high))) => {
                low + (high - low) * (batch_tokens - from) as f64 / (to - from) as f64
            }
            (Some((_, ms)), None) => ms,
            (None, None) => 0.0,
        };
        millis(prefill + self.per_request_ms * running as f64)
    }

    /// Reading a request, before the engine sees its prompt.
    pub fn read(&self) -> Duration {
        millis(self.read_prompt_ms)
    }

    /// Restoring `tokens` tokens from the lower tier, before a request prefills.
    pub fn restore(&self, tokens: usize) -> Duration {
        millis(self.restore_ms_per_token * tokens as f64)
    }

    /// From the end of a request's prefill to its first token, in the unit that prefilled.
    pub fn first_token(&self) -> Duration {
        millis(self.handoff_ms + self.decode_first_step_ms)
    }

    /// The hand-off of the blocks of `tokens` tokens from a prefill unit to a decode unit.
    pub fn handoff(&self, tokens: usize) -> Duration {
        millis(self.handoff_ms + self.handoff_ms_per_token * tokens as f64)
    }

    /// A request's first decode step, in a decode unit that has the prompt's blocks.
    pub fn first_decode_step(&self) -> Duration {
        millis(self.decode_first_step_ms)
    }

    /// The decode steps of `tokens` further tokens.
    pub fn decode(&self, tokens: usize) -> Duration {
        millis(self.decode_step_ms * tokens as f64)
    }
}

/// `ms` milliseconds, to the nanosecond.
fn millis(ms: f64) -> Duration {
    Duration::from_nanos((ms.max(0.0) * 1e6).round() as u64)
}

/// The tokens each request prefills in one step: at most `budget` in all, taken from the
/// requests in their order, which have `left` to prefill each.
pub fn batch(left: &[usize], budget: usize) -> Vec<usize> {
    let mut budget = budget;
    let take = |left: &usize| {
        let tokens = (*left).min(budget);
        budget -= tokens;
        tokens
    };
    left.iter().map(take).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A table with a step of 10 ms per 100 tokens up to 1000, in a unit of two requests.
    pub(crate) fn table() -> Calibration {
        let fingerprint = Fingerprint {
            model: "model".into(),
            backend: String::new(),
            parallelism: "TP1".into(),
            max_num_seqs: 2,
            max_num_batched_tokens: 1000,
            long_prefill_token_threshold: 0,
            block_tokens: 16,
        };
        Calibration {
            fingerprint,
            prefill_step_ms: vec![(200, 20.0), (1000, 100.0)],
            per_request_ms: 1.0,
            schedules_ahead: false,
            read_prompt_ms: 2.0,
            restore_ms_per_token: 0.5,
            handoff_ms: 3.0,
            handoff_ms_per_token: 0.01,
            decode_first_step_ms: 5.0,
            decode_step_ms: 4.0,
        }
    }

    #[test]
    fn a_step_is_interpolated_between_the_tables_points() {
        let table = table();
        let ms = |batch, running| table.step(batch, running).as_secs_f64() * 1000.0;
        let steps = [
            ms(0, 0),
            ms(100, 0),
            ms(200, 0),
            ms(600, 0),
            ms(1000, 0),
            ms(4000, 0),
        ];
        let expected = [0.0, 10.0, 20.0, 60.0, 100.0, 100.0];
        for (step, expected) in steps.iter().zip(expected) {
            assert!((step - expected).abs() < 1e-6, "{steps:?}");
        }
        assert!((ms(600, 3) - 63.0).abs() < 1e-6);
        assert_eq!(table.read(), Duration::from_millis(2));
        assert_eq!(table.restore(32), Duration::from_millis(16));
        assert_eq!(table.first_token(), Duration::from_millis(8));
        assert_eq!(table.handoff(200), Duration::from_millis(5));
        assert_eq!(table.first_decode_step(), Duration::from_millis(5));
        assert_eq!(table.decode(10), Duration::from_millis(40));
    }

    #[test]
    fn a_step_takes_its_budget_from_the_requests_in_order() {
        assert_eq!(batch(&[300, 900, 50], 1000), [300, 700, 0]);
        assert_eq!(batch(&[300, 200], 1000), [300, 200]);
        assert_eq!(batch(&[2500], 1000), [1000]);
        assert!(batch(&[], 1000).is_empty());
    }

    #[test]
    fn a_table_is_refused_for_another_serving_configuration() {
        let table = table();
        assert_eq!(table.check(&table.fingerprint), Ok(()));
        let other = Fingerprint {
            max_num_batched_tokens: 2000,
            ..table.fingerprint.clone()
        };
        let refused = table.check(&other).unwrap_err();
        assert!(
            refused.contains("max_num_batched_tokens: 2000"),
            "{refused}"
        );
        // A table of an engine that bounds a prompt's part of a step is not one for an
        // engine that does not.
        let bounded = Fingerprint {
            long_prefill_token_threshold: 400,
            ..table.fingerprint.clone()
        };
        assert!(table.check(&bounded).is_err());
        // A table that names no backend is for any; one that names one, for that one.
        let vllm = Fingerprint {
            backend: "vllm".into(),
            ..table.fingerprint.clone()
        };
        assert_eq!(table.check(&vllm), Ok(()));
        let mut fitted = table.clone();
        fitted.fingerprint.backend = "atom".into();
        assert!(fitted.check(&vllm).unwrap_err().contains("atom"));
        assert_eq!(fitted.check(&fitted.fingerprint), Ok(()));
    }

    /// The table shipped for tests loads, and names the configuration it is for.
    #[test]
    fn the_default_table_loads() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/service_calibration.json");
        let table = Calibration::load(path).unwrap();
        assert_eq!(table.fingerprint.max_num_batched_tokens, 2048);
        assert!(table.step(2048, 0) > table.step(256, 0));
        let dir = std::env::temp_dir().join(format!("atomesh-mocker-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let broken = dir.join("calibration.json");
        let unordered = r#"{"fingerprint": {"model": "m", "parallelism": "TP1", "max_num_seqs": 1,
            "max_num_batched_tokens": 8, "block_tokens": 16}, "prefill_step_ms": [[8, 1.0], [4, 2.0]],
            "per_request_ms": 0, "read_prompt_ms": 0, "restore_ms_per_token": 0, "handoff_ms": 0,
            "decode_first_step_ms": 0, "decode_step_ms": 0}"#;
        fs::write(&broken, unordered).unwrap();
        assert!(Calibration::load(&broken).is_err());
    }
}
