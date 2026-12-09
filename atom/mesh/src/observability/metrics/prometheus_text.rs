//! An engine's `/metrics` body (Prometheus text), read with the crate's parser,
//! `openmetrics-parser`, with which [`super::engine_metrics`] merges such bodies: the
//! samples of a metric by the name the engine writes, and their labels by name.

use std::sync::atomic::{AtomicBool, Ordering};

use openmetrics_parser::{
    prometheus::parse_prometheus, LabelSet, MetricsExposition, PrometheusType, PrometheusValue,
};
use tracing::{debug, warn};

/// Set by the first body the parser rejects, which is logged as a warning; the ones
/// after it, one each time a rejected engine is read again, are logged at debug level.
static REJECTED_A_BODY: AtomicBool = AtomicBool::new(false);

/// One `/metrics` body, parsed once.
pub(crate) struct PrometheusText {
    exposition: MetricsExposition<PrometheusType, PrometheusValue>,
}

impl PrometheusText {
    /// `None` for a body the parser rejects: none of its samples is read then. The
    /// parser takes what Prometheus client libraries write, each family under its
    /// `# HELP` and `# TYPE` lines and no blank inside a label block, which is less
    /// than the text format allows.
    pub(crate) fn parse(body: &str) -> Option<Self> {
        match parse_prometheus(&parser_text(body)) {
            Ok(exposition) => Some(Self { exposition }),
            Err(e) => {
                let error = one_line(&e.to_string());
                if REJECTED_A_BODY.swap(true, Ordering::Relaxed) {
                    debug!(%error, "Cannot parse the Prometheus text");
                } else {
                    warn!(
                        %error,
                        "Cannot parse an engine's Prometheus text: none of its samples is read. Further bodies like it are logged at debug level"
                    );
                }
                None
            }
        }
    }

    /// The finite samples, in the body's order, of the gauge or untyped metric an engine
    /// writes as `name` (`vllm:num_requests_running`), each with its labels.
    pub(crate) fn samples<'a>(
        &'a self,
        name: &str,
    ) -> impl Iterator<Item = (Labels<'a>, f64)> + 'a {
        let family = self.exposition.families.get(&parser_name(name));
        family
            .into_iter()
            .flat_map(|family| family.iter_samples())
            .filter_map(|sample| {
                let (PrometheusValue::Gauge(value) | PrometheusValue::Unknown(value)) =
                    &sample.value
                else {
                    return None;
                };
                let value = value.as_f64();
                let labels = sample.get_labelset().ok()?;
                value.is_finite().then_some((Labels(labels), value))
            })
    }
}

/// A sample's labels.
pub(crate) struct Labels<'a>(LabelSet<'a>);

impl Labels<'_> {
    /// The value of the label named `name`: `rank` is not `dp_rank`.
    pub(crate) fn get(&self, name: &str) -> Option<&str> {
        self.0.get_label_value(name)
    }
}

/// `body` as the parser takes it. Its grammar has no colon in a metric name, and ATOM
/// and vLLM write `atom:...` and `vllm:...`: each colon of a name becomes `_`, and a
/// label value keeps its own. A `# HELP` line loses its text, which nothing here reads
/// and which the grammar rejects with a `"` in it.
fn parser_text(body: &str) -> String {
    let mut text = String::with_capacity(body.len() + 1);
    for line in body.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let name = rest.split(char::is_whitespace).next().unwrap_or_default();
            text.extend(["# HELP ", &parser_name(name), " "]);
        } else if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (name, kind) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
            text.extend(["# TYPE ", &parser_name(name), " ", kind.trim_start()]);
        } else if line.starts_with('#') || line.is_empty() {
            text.push_str(line);
        } else {
            let name_end = line
                .find(|c: char| c == '{' || c.is_whitespace())
                .unwrap_or(line.len());
            text.push_str(&parser_name(&line[..name_end]));
            text.push_str(&line[name_end..]);
        }
        text.push('\n');
    }
    text
}

/// A metric's name in the parsed text.
fn parser_name(name: &str) -> String {
    name.replace(':', "_")
}

/// A parser error on one line: a syntax error spans several, with its position on the
/// first and what the grammar expected there on the last.
fn one_line(error: &str) -> String {
    let mut lines = error.lines().map(str::trim).filter(|line| !line.is_empty());
    let first = lines.next().unwrap_or_default();
    match lines.next_back() {
        Some(last) => format!("{first} {last}"),
        None => first.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As ATOM's exporter writes a DP2 engine's metrics (prometheus_client), trimmed.
    const ATOM: &str = r#"# HELP atom:requests_running Number of requests currently running across data-parallel ranks.
# TYPE atom:requests_running gauge
atom:requests_running 9.0
# HELP atom:dp_route_load_balanced_total Number of sessionless requests placed by round_robin, least_requests or least_tokens (not by the offline backpressure pool). 0 under prefix_spread, whose placements are atom:dp_prefix_route.
# TYPE atom:dp_route_load_balanced_total counter
atom:dp_route_load_balanced_total 30.0
# HELP atom:dp_inflight_requests Current in-flight requests charged to each data-parallel rank.
# TYPE atom:dp_inflight_requests gauge
atom:dp_inflight_requests{rank="0"} 0.0
atom:dp_inflight_requests{rank="1"} 0.0
# HELP atom:scheduler_requests Requests by scheduler state; waiting excludes KV waits.
# TYPE atom:scheduler_requests gauge
atom:scheduler_requests{dp_rank="0",engine_role="default",state="running"} 3.0
atom:scheduler_requests{dp_rank="0",engine_role="default",state="waiting"} 1.0
atom:scheduler_requests{dp_rank="0",engine_role="default",state="waiting_kv"} 0.0
atom:scheduler_requests{dp_rank="1",engine_role="default",state="running"} 6.0
atom:scheduler_requests{dp_rank="1",engine_role="default",state="waiting"} 2.0
atom:scheduler_requests{dp_rank="1",engine_role="default",state="waiting_kv"} 1.0
# HELP atom:scheduler_kv_cache_blocks KV block pool by state; used + evictable + vacant = total.
# TYPE atom:scheduler_kv_cache_blocks gauge
atom:scheduler_kv_cache_blocks{dp_rank="0",engine_role="default",state="used"} 10.0
atom:scheduler_kv_cache_blocks{dp_rank="1",engine_role="default",state="used"} 12.0
# HELP atom:pd_admission_pending_requests PD requests holding admission credits through their first scheduled forward.
# TYPE atom:pd_admission_pending_requests gauge
# HELP atom:pd_admission_pending_kv_bytes Physical receive-target bytes held by pending PD requests per D rank.
# TYPE atom:pd_admission_pending_kv_bytes gauge
# HELP atom:time_to_first_token_seconds Multiprocess metric
# TYPE atom:time_to_first_token_seconds histogram
atom:time_to_first_token_seconds_bucket{le="0.5",streaming="true"} 2.0
atom:time_to_first_token_seconds_bucket{le="+Inf",streaming="true"} 5.0
atom:time_to_first_token_seconds_count{streaming="true"} 5.0
atom:time_to_first_token_seconds_sum{streaming="true"} 7.5
"#;

    /// The samples of `name`, each as the value of its `label` and its own.
    fn read(text: &PrometheusText, name: &str, label: &str) -> Vec<(String, f64)> {
        text.samples(name)
            .map(|(labels, value)| (labels.get(label).unwrap_or("-").to_string(), value))
            .collect()
    }

    #[test]
    fn samples_are_read_by_the_name_the_engine_writes() {
        let text = PrometheusText::parse(ATOM).unwrap();
        let running: Vec<f64> = text
            .samples("atom:scheduler_requests")
            .filter(|(labels, _)| labels.get("state") == Some("running"))
            .map(|(_, value)| value)
            .collect();
        assert_eq!(running, [3.0, 6.0]);
        assert_eq!(text.samples("atom:scheduler_requests").count(), 6);
        // A sample without labels, a family without samples, a metric the body lacks.
        assert_eq!(
            read(&text, "atom:requests_running", "rank"),
            [("-".to_string(), 9.0)]
        );
        assert_eq!(
            text.samples("atom:pd_admission_pending_requests").count(),
            0
        );
        assert_eq!(text.samples("atom:requests_waiting").count(), 0);
    }

    #[test]
    fn a_metric_is_not_read_as_another_whose_name_starts_with_its_own() {
        let text = PrometheusText::parse(ATOM).unwrap();
        assert_eq!(text.samples("atom:scheduler").count(), 0);
        assert_eq!(text.samples("atom:scheduler_requests_total").count(), 0);
        let body = "# TYPE x gauge\nx 1\n# TYPE x_total gauge\nx_total 2\n";
        let text = PrometheusText::parse(body).unwrap();
        assert_eq!(read(&text, "x", "-"), [("-".to_string(), 1.0)]);
        assert_eq!(read(&text, "x_total", "-"), [("-".to_string(), 2.0)]);
        assert_eq!(text.samples("x_tot").count(), 0);
    }

    #[test]
    fn only_finite_gauge_and_untyped_samples_are_read() {
        let text = PrometheusText::parse(ATOM).unwrap();
        // A counter; a histogram, by its name or by a series of it.
        assert_eq!(text.samples("atom:dp_route_load_balanced_total").count(), 0);
        assert_eq!(text.samples("atom:time_to_first_token_seconds").count(), 0);
        let count = "atom:time_to_first_token_seconds_count";
        assert_eq!(text.samples(count).count(), 0);

        // The second metric has no `# TYPE`, and its sample a timestamp.
        let body = "# TYPE vllm:kv_cache_usage_perc gauge\n\
                    vllm:kv_cache_usage_perc{engine=\"0\"} NaN\n\
                    vllm:kv_cache_usage_perc{engine=\"1\"} +Inf\n\
                    vllm:kv_cache_usage_perc{engine=\"2\"} 0.25\n\
                    \n\
                    vllm:num_requests_running{engine=\"3\"} 4 1700000000000\n";
        let text = PrometheusText::parse(body).unwrap();
        let usage = read(&text, "vllm:kv_cache_usage_perc", "engine");
        assert_eq!(usage, [("2".to_string(), 0.25)]);
        let running = read(&text, "vllm:num_requests_running", "engine");
        assert_eq!(running, [("3".to_string(), 4.0)]);
    }

    #[test]
    fn a_label_is_found_by_its_whole_name_and_its_value_keeps_its_colons() {
        let text = PrometheusText::parse(ATOM).unwrap();
        let (labels, _) = text.samples("atom:scheduler_requests").nth(3).unwrap();
        assert_eq!(labels.get("dp_rank"), Some("1"));
        assert_eq!(labels.get("rank"), None);
        assert_eq!(labels.get("role"), None);
        let (labels, _) = text.samples("atom:dp_inflight_requests").nth(1).unwrap();
        assert_eq!(labels.get("rank"), Some("1"));
        assert_eq!(labels.get("dp_rank"), None);

        // Whichever comes first, the label or the one whose name ends with its name.
        for labels in [
            r#"block_size="128",engine="0",hash_block_size="16",model_name="org/model:v1""#,
            r#"model_name="org/model:v1",hash_block_size="16",engine="0",block_size="128""#,
        ] {
            let body = format!("vllm:cache_config_info{{{labels}}} 1.0");
            let text = PrometheusText::parse(&body).unwrap();
            let (labels, value) = text.samples("vllm:cache_config_info").next().unwrap();
            assert_eq!(labels.get("block_size"), Some("128"));
            assert_eq!(labels.get("hash_block_size"), Some("16"));
            assert_eq!(labels.get("size"), None);
            assert_eq!(labels.get("model_name"), Some("org/model:v1"));
            assert_eq!(value, 1.0);
        }
    }

    #[test]
    fn help_text_and_line_ends_do_not_make_a_body_unreadable() {
        // A `"` in a HELP text, which the format allows; CRLF line ends, blanks around
        // a line and a comment; no line end after the last sample.
        let body = "# HELP vllm:num_requests_running Requests \"running\" now: {engine}.\r\n\
                    # TYPE vllm:num_requests_running gauge\r\n\
                    \x20 vllm:num_requests_running{engine=\"0\"} 3.0 \r\n\
                    # scraped by nobody\r\n\
                    vllm:num_requests_running{engine=\"1\"} 2.0";
        let text = PrometheusText::parse(body).unwrap();
        assert_eq!(
            read(&text, "vllm:num_requests_running", "engine"),
            [("0".to_string(), 3.0), ("1".to_string(), 2.0)]
        );
    }

    #[test]
    fn a_body_the_parser_rejects_has_no_samples() {
        for body in [
            "",
            "Internal Server Error",
            r#"{"detail":"Not Found"}"#,
            // One line the parser does not take costs the whole body: a value that is
            // no number, a blank inside a label block, the same sample twice.
            "up{engine=\"0\"} 1\nup{engine=\"1\"} one\n",
            "up{engine=\"0\", model_name=\"m\"} 1\n",
            "up{engine=\"0\"} 1\nup{engine=\"0\"} 2\n",
            // So do samples of two metrics under one `# TYPE` line, or under none.
            "# TYPE up gauge\nup{engine=\"0\"} 1\ndown{engine=\"0\"} 0\n",
            "up{engine=\"0\"} 1\ndown{engine=\"0\"} 0\n",
        ] {
            assert!(PrometheusText::parse(body).is_none(), "{body}");
        }
    }

    #[test]
    fn a_syntax_error_is_logged_on_one_line() {
        let syntax = " --> 1:15\n  |\n1 | up{engine=\"0\", model_name=\"m\"} 1\n  |               ^---\n  |\n  = expected labelname";
        assert_eq!(one_line(syntax), "--> 1:15 = expected labelname");
        let other = "Found two metrics with the same labelset";
        assert_eq!(one_line(other), other);
    }
}
