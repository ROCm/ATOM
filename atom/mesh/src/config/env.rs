// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The router's reading of its boolean environment variables.
//!
//! A router flag is set by `1`, `true`, `yes` or `on`, and cleared by `0`,
//! `false`, `no` or `off` (any case, surrounding space ignored). Unset or
//! empty, it keeps its default; any other value warns and keeps it too.
//! `ATOMESH_ATOM_PD_EARLY_HANDOFF` predates this and keeps its own reading
//! (anything but `0` is on; `placement::backend::atom`).

use tracing::warn;

/// The flag `name` from the environment, `default` when unset (see the
/// module docs).
pub fn env_flag(name: &str, default: bool) -> bool {
    parse_flag(name, std::env::var(name).ok().as_deref(), default)
}

/// `value` of the flag `name` (see the module docs).
pub fn parse_flag(name: &str, value: Option<&str>, default: bool) -> bool {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return default;
    };
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => {
            warn!("{name}={value:?} is not a boolean (1/true/yes/on or 0/false/no/off); using {default}");
            default
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_flag;

    #[test]
    fn a_flag_reads_the_usual_spellings_and_keeps_its_default_otherwise() {
        for on in ["1", "true", "TRUE", " yes ", "On"] {
            assert!(parse_flag("F", Some(on), false), "{on:?}");
        }
        for off in ["0", "false", "No", " off "] {
            assert!(!parse_flag("F", Some(off), true), "{off:?}");
        }
        for default in [false, true] {
            for kept in [None, Some(""), Some("  "), Some("2"), Some("enabled")] {
                assert_eq!(parse_flag("F", kept, default), default, "{kept:?}");
            }
        }
    }
}
