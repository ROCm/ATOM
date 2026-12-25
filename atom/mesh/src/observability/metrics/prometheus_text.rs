//! An engine's `/metrics` body (Prometheus text), read in two ways.
//!
//! With the crate's parser, `openmetrics-parser` ([`PrometheusText`]): the samples of
//! the metrics a caller names, by the name the engine writes, and their labels by name.
//!
//! Line by line ([`descriptor`], [`Sample`]): a `# HELP` or `# TYPE` line and a sample
//! line, each in its pieces. [`super::engine_metrics`] merges whole bodies through
//! these, and so takes what the text format allows and the parser refuses.
//!
//! A sample line is split behind its metric's name by one function for both,
//! [`split_name`].

use openmetrics_parser::{
    prometheus::parse_prometheus, LabelSet, MetricsExposition, PrometheusType, PrometheusValue,
};

/// The metrics a caller reads of one `/metrics` body, parsed once.
pub(crate) struct PrometheusText {
    /// The metrics the body was read for, as the parser names them.
    names: Vec<String>,
    exposition: MetricsExposition<PrometheusType, PrometheusValue>,
}

impl PrometheusText {
    /// The metrics `names` of `body`. The parser is given their `# TYPE` and sample
    /// lines alone: it checks every family it is given and rejects the whole text for
    /// one it refuses, and an engine may export such a family beside the ones read
    /// here. vLLM has exported `vllm:request_queue_time_seconds`, a histogram, with a
    /// negative sum after requests ended in an error.
    ///
    /// `Err` when the parser rejects a line of these metrics: none of their samples is
    /// read then. The error is the parser's reason on one line, for the caller to tell
    /// with the worker whose body it is. The parser takes what Prometheus client
    /// libraries write, which is less than the text format allows: no blank inside a
    /// label block, for one. A body without a line of these metrics, an error page for
    /// one, has no sample.
    pub(crate) fn parse(body: &str, names: &[&str]) -> Result<Self, String> {
        let text = parser_text(body, names);
        let names = names.iter().map(|name| parser_name(name)).collect();
        // The grammar takes no empty text.
        let exposition = if text.is_empty() {
            MetricsExposition::new()
        } else {
            parse_prometheus(&text).map_err(|e| one_line(&e.to_string()))?
        };
        Ok(Self { names, exposition })
    }

    /// The finite samples, in the body's order, of the gauge or untyped metric an engine
    /// writes as `name` (`vllm:num_requests_running`), each with its labels. `name` is
    /// one of the names the body was read for.
    pub(crate) fn samples<'a>(
        &'a self,
        name: &str,
    ) -> impl Iterator<Item = (Labels<'a>, f64)> + 'a {
        let name = parser_name(name);
        debug_assert!(self.names.contains(&name), "{name} was not asked for");
        let family = self.exposition.families.get(&name);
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

/// The `# TYPE` and sample lines of the metrics `names` in `body`, as the parser takes
/// them. Its grammar has no colon in a metric name, and ATOM and vLLM write `atom:...`
/// and `vllm:...`: each colon of a name becomes `_`, and a label value keeps its own.
/// A blank line stands between the lines of two metrics: the parser reads samples as
/// one family up to a blank line or a `# TYPE` line, and the lines that stood between
/// the two in the body are not given to it.
fn parser_text(body: &str, names: &[&str]) -> String {
    let mut text = String::new();
    let mut family = "";
    for line in body.lines().map(str::trim) {
        let type_line = line.strip_prefix("# TYPE ");
        if type_line.is_none() && line.starts_with('#') {
            continue;
        }
        let (name, rest) = split_name(type_line.unwrap_or(line));
        if !names.contains(&name) {
            continue;
        }
        if !family.is_empty() && family != name {
            text.push('\n');
        }
        family = name;
        match type_line {
            Some(_) => text.extend(["# TYPE ", &parser_name(name), " ", rest.trim_start()]),
            None => text.extend([&parser_name(name), rest]),
        }
        text.push('\n');
    }
    text
}

/// A metric's name in the parsed text.
fn parser_name(name: &str) -> String {
    name.replace(':', "_")
}

/// A parser error on one line. A syntax error spans several: its position, the line at
/// that position and, last, what the grammar expected there. The position counts the
/// lines the parser was given, not the body's, so the line itself is told, with the
/// column.
fn one_line(error: &str) -> String {
    let lines: Vec<&str> = error
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    // ` --> 1:15`, `|`, `1 | <the line>`, `| ^---`, `|`, `= expected labelname`.
    let syntax_error = || {
        let [position, _, line, .., expected] = lines.as_slice() else {
            return None;
        };
        let (_, column) = position.strip_prefix("--> ")?.rsplit_once(':')?;
        let (_, line) = line.split_once(" | ")?;
        let expected = expected.strip_prefix("= ")?;
        Some(format!("{expected} at column {column} of `{line}`"))
    };
    syntax_error().unwrap_or_else(|| lines.join(" "))
}

/// `line` split behind the name of its metric, which ends at a label block's `{` or at
/// a blank: a sample line, and for [`parser_text`] a `# TYPE` line from behind its
/// `# TYPE ` too. [`parser_text`] and [`Sample::parse`] split a sample line here, so
/// that the parser's text and the line reader name its metric alike.
fn split_name(line: &str) -> (&str, &str) {
    let name_end = line
        .find(|c: char| c == '{' || c.is_whitespace())
        .unwrap_or(line.len());
    line.split_at(name_end)
}

/// What a `# HELP` or a `# TYPE` line says of the metric it names.
pub(crate) enum Descriptor<'a> {
    /// The help, as written: it may be empty.
    Help(&'a str),
    /// The type: `counter`, `gauge`, `histogram`, `summary`, `untyped`.
    Type(&'a str),
}

/// A `# HELP` or `# TYPE` line, from behind its `#`: the metric it names and what it
/// says of it. None for another comment, for a name no metric has and for a `# TYPE`
/// line without a type.
pub(crate) fn descriptor(comment: &str) -> Option<(&str, Descriptor<'_>)> {
    let comment = comment.trim_start();
    let (is_type, rest) = match comment.strip_prefix("HELP") {
        Some(rest) => (false, rest),
        None => (true, comment.strip_prefix("TYPE")?),
    };
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let rest = rest.trim_start();
    let (name, text) = rest.split_at(rest.find(char::is_whitespace).unwrap_or(rest.len()));
    if !is_metric_name(name) {
        return None;
    }
    let text = text.trim_start();
    let descriptor = if is_type {
        Descriptor::Type(text.split_whitespace().next()?)
    } else {
        Descriptor::Help(text)
    };
    Some((name, descriptor))
}

/// Whether `name` is a metric's: ASCII letters, digits, `_` and `:`, no digit first.
fn is_metric_name(name: &str) -> bool {
    let is_name_char = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == ':';
    !name.is_empty()
        && !name.starts_with(|c: char| c.is_ascii_digit())
        && name.chars().all(is_name_char)
}

/// A sample line, in the pieces a label is added between.
pub(crate) struct Sample<'a> {
    pub(crate) name: &'a str,
    /// Its labels, each by its name and its value as written between the quotes.
    labels: Vec<(&'a str, &'a str)>,
    value: &'a str,
    timestamp: Option<&'a str>,
}

impl<'a> Sample<'a> {
    /// `line` as a sample: a metric's name, its labels in braces if it has any, a
    /// number and, if any, a timestamp in milliseconds. None for a line that is not
    /// one, which would make the merged text one a reader rejects.
    pub(crate) fn parse(line: &'a str) -> Option<Self> {
        let (name, rest) = split_name(line);
        if !is_metric_name(name) {
            return None;
        }
        // Blanks may stand between the name and the label block.
        let (labels, rest) = match rest.trim_start().strip_prefix('{') {
            Some(block) => labels(block)?,
            None => (Vec::new(), rest),
        };
        let mut fields = rest.split_whitespace();
        let value = fields.next().filter(|v| v.parse::<f64>().is_ok())?;
        let timestamp = fields.next();
        if timestamp.is_some_and(|time| time.parse::<i64>().is_err()) || fields.next().is_some() {
            return None;
        }
        Some(Self {
            name,
            labels,
            value,
            timestamp,
        })
    }

    /// The sample's line with the labels `extra` after its own. A label of its own
    /// named as one of `extra` is written `exported_<name>`.
    pub(crate) fn line(&self, extra: &[(String, String)]) -> String {
        let mut line = String::from(self.name);
        let mut separator = '{';
        for (name, value) in &self.labels {
            line.push(separator);
            if extra.iter().any(|(added, _)| added == name) {
                line.push_str("exported_");
            }
            line.extend([*name, "=\"", *value, "\""]);
            separator = ',';
        }
        for (name, value) in extra {
            line.push(separator);
            line.extend([name.as_str(), "=\"", escaped(value).as_str(), "\""]);
            separator = ',';
        }
        if separator == ',' {
            line.push('}');
        }
        line.extend([" ", self.value]);
        if let Some(timestamp) = self.timestamp {
            line.extend([" ", timestamp]);
        }
        line
    }
}

/// The labels of a block, from behind its `{`, each by its name and its value as
/// written between the quotes, and what follows the block's `}`. Blanks around a name,
/// a `=` and a `,` are taken, and a `,` after the last label, as the text format
/// allows them and the blanks before the block. None for a block that is not one.
fn labels(block: &str) -> Option<(Vec<(&str, &str)>, &str)> {
    let is_name_char = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut labels = Vec::new();
    let mut rest = block.trim_start();
    loop {
        if let Some(after) = rest.strip_prefix('}') {
            return Some((labels, after));
        }
        let (name, after) = rest.split_at(rest.find(|c| !is_name_char(c)).unwrap_or(rest.len()));
        if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) {
            return None;
        }
        let quoted = after.trim_start().strip_prefix('=')?.trim_start();
        let value = quoted.strip_prefix('"')?;
        let value_end = quoted_end(value)?;
        labels.push((name, &value[..value_end]));
        rest = value[value_end + 1..].trim_start();
        match rest.strip_prefix(',') {
            Some(after) => rest = after.trim_start(),
            None if rest.starts_with('}') => {}
            None => return None,
        }
    }
}

/// Where a label's value ends, from behind its opening quote: at the first `"` that no
/// backslash escapes.
fn quoted_end(value: &str) -> Option<usize> {
    let mut escaped = false;
    for (at, c) in value.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '"' => return Some(at),
            _ => {}
        }
    }
    None
}

/// `value` as a label's value is written: `\`, `"` and a line end escaped.
fn escaped(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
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

    /// As vLLM wrote a histogram after requests ended in an error, trimmed, and a gauge
    /// after it.
    const NEGATIVE_SUM: &str = r#"# HELP vllm:request_queue_time_seconds Histogram of time spent in WAITING phase for request.
# TYPE vllm:request_queue_time_seconds histogram
vllm:request_queue_time_seconds_sum{engine="0",model_name="m"} -54196558.86587797
vllm:request_queue_time_seconds_bucket{engine="0",le="0.3",model_name="m"} 28.0
vllm:request_queue_time_seconds_bucket{engine="0",le="+Inf",model_name="m"} 6783.0
vllm:request_queue_time_seconds_count{engine="0",model_name="m"} 6783.0
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 4.0
"#;

    /// The samples of `name`, each as the value of its `label` and its own.
    fn read(text: &PrometheusText, name: &str, label: &str) -> Vec<(String, f64)> {
        text.samples(name)
            .map(|(labels, value)| (labels.get(label).unwrap_or("-").to_string(), value))
            .collect()
    }

    #[test]
    fn samples_are_read_by_the_name_the_engine_writes() {
        let names = [
            "atom:scheduler_requests",
            "atom:requests_running",
            "atom:pd_admission_pending_requests",
            "atom:requests_waiting",
        ];
        let text = PrometheusText::parse(ATOM, &names).unwrap();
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
    fn the_parser_is_given_the_lines_of_the_named_metrics_alone() {
        // Their `# TYPE` and sample lines, and a blank line between two metrics.
        let names = ["atom:requests_running", "atom:dp_inflight_requests"];
        assert_eq!(
            parser_text(ATOM, &names),
            "# TYPE atom_requests_running gauge\n\
             atom_requests_running 9.0\n\
             \n\
             # TYPE atom_dp_inflight_requests gauge\n\
             atom_dp_inflight_requests{rank=\"0\"} 0.0\n\
             atom_dp_inflight_requests{rank=\"1\"} 0.0\n"
        );
        // Not those of a metric whose name starts with a named one, or the reverse.
        let names = ["atom:scheduler", "atom:scheduler_requests_total"];
        assert_eq!(parser_text(ATOM, &names), "");
    }

    #[test]
    fn a_metric_is_not_read_as_another_whose_name_starts_with_its_own() {
        let names = ["atom:scheduler", "atom:scheduler_requests_total"];
        let text = PrometheusText::parse(ATOM, &names).unwrap();
        assert_eq!(text.samples("atom:scheduler").count(), 0);
        assert_eq!(text.samples("atom:scheduler_requests_total").count(), 0);
        let body = "# TYPE x gauge\nx 1\n# TYPE x_total gauge\nx_total 2\n";
        let text = PrometheusText::parse(body, &["x", "x_total", "x_tot"]).unwrap();
        assert_eq!(read(&text, "x", "-"), [("-".to_string(), 1.0)]);
        assert_eq!(read(&text, "x_total", "-"), [("-".to_string(), 2.0)]);
        assert_eq!(text.samples("x_tot").count(), 0);
    }

    #[test]
    fn only_finite_gauge_and_untyped_samples_are_read() {
        // A counter; a histogram, by its name.
        let histogram = "atom:time_to_first_token_seconds";
        let names = ["atom:dp_route_load_balanced_total", histogram];
        let text = PrometheusText::parse(ATOM, &names).unwrap();
        assert_eq!(text.samples("atom:dp_route_load_balanced_total").count(), 0);
        assert_eq!(text.samples(histogram).count(), 0);
        // A series of the histogram, by its own name, is a sample without a `# TYPE`
        // line of that name: an untyped one.
        let count = "atom:time_to_first_token_seconds_count";
        let text = PrometheusText::parse(ATOM, &[count]).unwrap();
        assert_eq!(read(&text, count, "streaming"), [("true".to_string(), 5.0)]);

        // The second metric has no `# TYPE`, and its sample a timestamp.
        let body = "# TYPE vllm:kv_cache_usage_perc gauge\n\
                    vllm:kv_cache_usage_perc{engine=\"0\"} NaN\n\
                    vllm:kv_cache_usage_perc{engine=\"1\"} +Inf\n\
                    vllm:kv_cache_usage_perc{engine=\"2\"} 0.25\n\
                    \n\
                    vllm:num_requests_running{engine=\"3\"} 4 1700000000000\n";
        let names = ["vllm:kv_cache_usage_perc", "vllm:num_requests_running"];
        let text = PrometheusText::parse(body, &names).unwrap();
        let usage = read(&text, "vllm:kv_cache_usage_perc", "engine");
        assert_eq!(usage, [("2".to_string(), 0.25)]);
        let running = read(&text, "vllm:num_requests_running", "engine");
        assert_eq!(running, [("3".to_string(), 4.0)]);
    }

    #[test]
    fn a_label_is_found_by_its_whole_name_and_its_value_keeps_its_colons() {
        let names = ["atom:scheduler_requests", "atom:dp_inflight_requests"];
        let text = PrometheusText::parse(ATOM, &names).unwrap();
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
            let text = PrometheusText::parse(&body, &["vllm:cache_config_info"]).unwrap();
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
        let text = PrometheusText::parse(body, &["vllm:num_requests_running"]).unwrap();
        assert_eq!(
            read(&text, "vllm:num_requests_running", "engine"),
            [("0".to_string(), 3.0), ("1".to_string(), 2.0)]
        );
    }

    #[test]
    fn a_histogram_with_a_negative_sum_does_not_cost_the_gauge_beside_it() {
        // The parser refuses the histogram, and with it the whole body.
        assert!(parse_prometheus(&NEGATIVE_SUM.replace(':', "_")).is_err());
        let running = "vllm:num_requests_running";
        let text = PrometheusText::parse(NEGATIVE_SUM, &[running]).unwrap();
        assert_eq!(read(&text, running, "engine"), [("0".to_string(), 4.0)]);
    }

    #[test]
    fn a_line_of_another_metric_cannot_void_the_body() {
        let up = "# TYPE up gauge\nup{engine=\"0\"} 1\n";
        for other in [
            // What costs the parser a whole text: a value that is no number, a blank
            // inside a label block, the same sample twice, a type or a name its grammar
            // does not take.
            "down{engine=\"1\"} one\n",
            "down{engine=\"0\", model_name=\"m\"} 1\n",
            "down{engine=\"0\"} 1\ndown{engine=\"0\"} 2\n",
            "# TYPE down untyped\ndown 1\n",
            "Down 1\n",
            // In a metric whose name starts with the one read.
            "up_by_reason{engine=\"1\"} one\n",
        ] {
            for body in [format!("{other}{up}"), format!("{up}{other}")] {
                assert!(parse_prometheus(&body).is_err(), "{body}");
                let text = PrometheusText::parse(&body, &["up"]).unwrap();
                let samples = read(&text, "up", "engine");
                assert_eq!(samples, [("0".to_string(), 1.0)], "{body}");
            }
        }
    }

    #[test]
    fn a_metric_without_a_type_line_is_read_after_the_samples_of_another() {
        // The parser reads `down` as a sample of `up`'s family and rejects the text:
        // it is given each metric's lines as a family of their own.
        for body in [
            "# TYPE up gauge\nup{engine=\"0\"} 1\ndown{engine=\"0\"} 0\n",
            "up{engine=\"0\"} 1\ndown{engine=\"0\"} 0\n",
        ] {
            assert!(parse_prometheus(body).is_err(), "{body}");
            let text = PrometheusText::parse(body, &["up", "down"]).unwrap();
            assert_eq!(read(&text, "up", "engine"), [("0".to_string(), 1.0)]);
            assert_eq!(read(&text, "down", "engine"), [("0".to_string(), 0.0)]);
        }
    }

    #[test]
    fn a_body_without_the_named_metrics_has_no_samples() {
        // An engine that does not export them, an error page: no body the parser rejects.
        for body in [
            "# TYPE down gauge\ndown 1\n",
            "",
            "Internal Server Error",
            r#"{"detail":"Not Found"}"#,
        ] {
            let text = PrometheusText::parse(body, &["up"]).unwrap();
            assert_eq!(text.samples("up").count(), 0, "{body}");
        }
    }

    #[test]
    fn a_line_of_a_named_metric_the_parser_rejects_costs_every_named_metric() {
        for up in [
            // A value that is no number, a blank inside a label block, the same sample
            // twice, a type the grammar does not know.
            "up{engine=\"0\"} 1\nup{engine=\"1\"} one\n",
            "up{engine=\"0\", model_name=\"m\"} 1\n",
            "up{engine=\"0\"} 1\nup{engine=\"0\"} 2\n",
            "# TYPE up untyped\nup 1\n",
        ] {
            let body = format!("# TYPE down gauge\ndown 0\n{up}");
            assert!(PrometheusText::parse(&body, &["down"]).is_ok(), "{body}");
            assert!(
                PrometheusText::parse(&body, &["up", "down"]).is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn a_rejected_line_is_told_with_the_parsers_reason() {
        let reason = |body: &str| PrometheusText::parse(body, &["up"]).err().unwrap();
        // A syntax error names the line and the column, not a position in a text the
        // parser alone was given: here the line is the body's third.
        assert_eq!(
            reason("# TYPE down gauge\ndown 0\nup{engine=\"0\", model_name=\"m\"} 1\n"),
            "expected labelname at column 15 of `up{engine=\"0\", model_name=\"m\"} 1`"
        );
        assert_eq!(
            reason("up{engine=\"0\"} 1\nup{engine=\"1\"} one\n"),
            "expected number at column 16 of `up{engine=\"1\"} one`"
        );
        // Another error is one line as the parser words it.
        assert_eq!(
            reason("up{engine=\"0\"} 1\nup{engine=\"0\"} 2\n"),
            "Found two metrics with the same labelset"
        );
    }

    #[test]
    fn a_syntax_error_is_told_on_one_line() {
        let syntax = " --> 1:15\n  |\n1 | up{engine=\"0\", model_name=\"m\"} 1\n  |               ^---\n  |\n  = expected labelname";
        assert_eq!(
            one_line(syntax),
            "expected labelname at column 15 of `up{engine=\"0\", model_name=\"m\"} 1`"
        );
        let other = "Found two metrics with the same labelset";
        assert_eq!(one_line(other), other);
    }
}
