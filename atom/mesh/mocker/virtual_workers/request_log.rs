// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! The endpoints a virtual worker was asked on, for the tests that check which way a
//! request went: the last of them, so that a worker which serves for hours, with a
//! router that asks for its health every second, holds no more than a test reads.

use std::collections::VecDeque;

/// Endpoints kept: more than a test asks of one worker.
const KEPT: usize = 1024;

/// The last endpoints a worker was asked on, in the order of the requests.
#[derive(Debug, Default)]
pub struct RequestLog(VecDeque<String>);

impl RequestLog {
    /// Notes a request to `endpoint`, and forgets the oldest one past the bound.
    pub fn push(&mut self, endpoint: String) {
        if self.0.len() == KEPT {
            self.0.pop_front();
        }
        self.0.push_back(endpoint);
    }

    /// The endpoints kept, oldest first.
    pub fn entries(&self) -> Vec<String> {
        self.0.iter().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_worker_keeps_the_last_endpoints_it_was_asked_on() {
        let mut log = RequestLog::default();
        for request in 0..KEPT + 10 {
            log.push(format!("/{request}"));
        }
        let kept = log.entries();
        assert_eq!(kept.len(), KEPT);
        assert_eq!(kept[0], "/10");
        assert_eq!(kept[KEPT - 1], format!("/{}", KEPT + 9));
    }
}
