use mesh::observability::metrics::engine_metrics::{aggregate_metrics, MetricPack};
use openmetrics_parser::prometheus::parse_prometheus;

/// The `/metrics` body `metrics_text` of the source `source`.
fn pack(source: &str, metrics_text: &str) -> MetricPack {
    MetricPack {
        labels: vec![("source".to_string(), source.to_string())],
        metrics_text: metrics_text.to_string(),
    }
}

#[test]
fn test_aggregate_simple() {
    let pack1 = pack(
        "worker1",
        r#"
# HELP http_requests_total The total number of HTTP requests.
# TYPE http_requests_total counter
http_requests_total{method="post",code="200"} 1027
http_requests_total{method="post",code="400"} 3
"#,
    );
    let pack2 = pack(
        "worker2",
        r#"
# HELP http_requests_total The total number of HTTP requests.
# TYPE http_requests_total counter
http_requests_total{method="post",code="200"} 500
"#,
    );

    let result = aggregate_metrics(vec![pack1, pack2]);
    let expected = r#"# HELP http_requests_total The total number of HTTP requests.
# TYPE http_requests_total counter
http_requests_total{method="post",code="200",source="worker1"} 1027
http_requests_total{method="post",code="400",source="worker1"} 3
http_requests_total{method="post",code="200",source="worker2"} 500
"#;
    assert_eq!(result, expected);
}

#[test]
fn test_aggregate_multiple_metrics() {
    let pack1 = pack(
        "w1",
        r#"
# TYPE metric_a gauge
metric_a{dim="x"} 1.0
# TYPE metric_b_total counter
metric_b_total 10
"#,
    );
    let pack2 = pack(
        "w2",
        r#"
# TYPE metric_a gauge
metric_a{dim="y"} 2.0
"#,
    );

    let result = aggregate_metrics(vec![pack1, pack2]);
    let expected = r#"# TYPE metric_a gauge
metric_a{dim="x",source="w1"} 1.0
metric_a{dim="y",source="w2"} 2.0
# TYPE metric_b_total counter
metric_b_total{source="w1"} 10
"#;
    assert_eq!(result, expected);
}

#[test]
fn test_empty_input() {
    assert_eq!(aggregate_metrics(vec![]), "");
}

#[test]
fn test_invalid_metrics_are_skipped() {
    let pack1 = pack("worker1", "invalid metrics text");
    let pack2 = pack("worker2", "# TYPE valid_metric gauge\nvalid_metric 123\n");
    let result = aggregate_metrics(vec![pack1, pack2]);
    let expected = r#"# TYPE valid_metric gauge
valid_metric{source="worker2"} 123
"#;
    assert_eq!(result, expected);
}

// https://docs.sglang.io/references/production_metrics.html
const SGLANG: &str = r###"# HELP sglang:prompt_tokens_total Number of prefill tokens processed.
# TYPE sglang:prompt_tokens_total counter
sglang:prompt_tokens_total{model_name="meta-llama/Llama-3.1-8B-Instruct"} 8.128902e+06
# HELP sglang:generation_tokens_total Number of generation tokens processed.
# TYPE sglang:generation_tokens_total counter
sglang:generation_tokens_total{model_name="meta-llama/Llama-3.1-8B-Instruct"} 7.557572e+06
# HELP sglang:token_usage The token usage
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="meta-llama/Llama-3.1-8B-Instruct"} 0.28
# HELP sglang:cache_hit_rate The cache hit rate
# TYPE sglang:cache_hit_rate gauge
sglang:cache_hit_rate{model_name="meta-llama/Llama-3.1-8B-Instruct"} 0.007507552643049313
# HELP sglang:time_to_first_token_seconds Histogram of time to first token in seconds.
# TYPE sglang:time_to_first_token_seconds histogram
sglang:time_to_first_token_seconds_sum{model_name="meta-llama/Llama-3.1-8B-Instruct"} 2.3518979474117756e+06
sglang:time_to_first_token_seconds_bucket{le="0.001",model_name="meta-llama/Llama-3.1-8B-Instruct"} 0.0
sglang:time_to_first_token_seconds_bucket{le="0.005",model_name="meta-llama/Llama-3.1-8B-Instruct"} 0.0
sglang:time_to_first_token_seconds_bucket{le="0.01",model_name="meta-llama/Llama-3.1-8B-Instruct"} 0.0
sglang:time_to_first_token_seconds_bucket{le="+Inf",model_name="meta-llama/Llama-3.1-8B-Instruct"} 11008.0
sglang:time_to_first_token_seconds_count{model_name="meta-llama/Llama-3.1-8B-Instruct"} 11008.0
# HELP sglang:e2e_request_latency_seconds Histogram of End-to-end request latency in seconds
# TYPE sglang:e2e_request_latency_seconds histogram
sglang:e2e_request_latency_seconds_sum{model_name="meta-llama/Llama-3.1-8B-Instruct"} 3.116093850019932e+06
sglang:e2e_request_latency_seconds_bucket{le="0.3",model_name="meta-llama/Llama-3.1-8B-Instruct"} 0.0
sglang:e2e_request_latency_seconds_bucket{le="0.5",model_name="meta-llama/Llama-3.1-8B-Instruct"} 6.0
sglang:e2e_request_latency_seconds_bucket{le="0.8",model_name="meta-llama/Llama-3.1-8B-Instruct"} 6.0
sglang:e2e_request_latency_seconds_bucket{le="+Inf",model_name="meta-llama/Llama-3.1-8B-Instruct"} 11228.0
sglang:e2e_request_latency_seconds_count{model_name="meta-llama/Llama-3.1-8B-Instruct"} 11228.0
# HELP sglang:time_per_output_token_seconds Histogram of time per output token in seconds.
# TYPE sglang:time_per_output_token_seconds histogram
sglang:time_per_output_token_seconds_sum{model_name="meta-llama/Llama-3.1-8B-Instruct"} 866964.5791549598
sglang:time_per_output_token_seconds_bucket{le="0.005",model_name="meta-llama/Llama-3.1-8B-Instruct"} 1.0
sglang:time_per_output_token_seconds_bucket{le="0.01",model_name="meta-llama/Llama-3.1-8B-Instruct"} 73.0
sglang:time_per_output_token_seconds_bucket{le="0.015",model_name="meta-llama/Llama-3.1-8B-Instruct"} 382.0
sglang:time_per_output_token_seconds_bucket{le="+Inf",model_name="meta-llama/Llama-3.1-8B-Instruct"} 7.400757e+06
sglang:time_per_output_token_seconds_count{model_name="meta-llama/Llama-3.1-8B-Instruct"} 7.400757e+06
# HELP sglang:func_latency_seconds Function latency in seconds
# TYPE sglang:func_latency_seconds histogram
sglang:func_latency_seconds_sum{name="generate_request"} 4.514771912145079
sglang:func_latency_seconds_bucket{le="0.05",name="generate_request"} 14006.0
sglang:func_latency_seconds_bucket{le="0.07500000000000001",name="generate_request"} 14006.0
sglang:func_latency_seconds_bucket{le="0.1125",name="generate_request"} 14006.0
sglang:func_latency_seconds_bucket{le="0.16875",name="generate_request"} 14006.0
sglang:func_latency_seconds_bucket{le="+Inf",name="generate_request"} 14007.0
sglang:func_latency_seconds_count{name="generate_request"} 14007.0
# HELP sglang:num_running_reqs The number of running requests
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="meta-llama/Llama-3.1-8B-Instruct"} 162.0
# HELP sglang:num_used_tokens The number of used tokens
# TYPE sglang:num_used_tokens gauge
sglang:num_used_tokens{model_name="meta-llama/Llama-3.1-8B-Instruct"} 123859.0
# HELP sglang:gen_throughput The generate throughput (token/s)
# TYPE sglang:gen_throughput gauge
sglang:gen_throughput{model_name="meta-llama/Llama-3.1-8B-Instruct"} 86.50814177726902
# HELP sglang:num_queue_reqs The number of requests in the waiting queue
# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{model_name="meta-llama/Llama-3.1-8B-Instruct"} 2826.0
"###;

/// An engine's whole body from two workers: every line of it is in the merged text, a
/// descriptor once, as the engine wrote it, and a sample once a worker, with the
/// worker's label added, and each family's lines are together, the first worker's
/// samples before the second's.
#[test]
fn test_real() {
    let result = aggregate_metrics(vec![pack("worker1", SGLANG), pack("worker2", SGLANG)]);
    let labelled =
        |line: &&str, source: &str| line.replace("\"}", &format!("\",source=\"{source}\"}}"));
    let mut expected: Vec<String> = Vec::new();
    // The body's families: the two descriptor lines of each, then its samples.
    let lines: Vec<&str> = SGLANG.lines().collect();
    for family in lines.chunk_by(|_, next| !next.starts_with("# HELP")) {
        let (descriptors, samples) = family.split_at(2);
        expected.extend(descriptors.iter().map(|line| line.to_string()));
        for source in ["worker1", "worker2"] {
            expected.extend(samples.iter().map(|line| labelled(line, source)));
        }
    }
    assert_eq!(result.lines().collect::<Vec<_>>(), expected);
    assert_eq!(result.matches("# TYPE sglang:").count(), 12);
    assert!(!result.contains("sglang_"), "{result}");
}

/// A metric keeps the name its engine writes, colons and all, as do a label's value
/// and the help, and a value its notation.
#[test]
fn a_name_a_label_value_and_a_value_are_passed_as_the_engine_wrote_them() {
    let body = "# HELP vllm:prompt_tokens_total Number of prefill tokens processed: all sources.\n\
                # TYPE vllm:prompt_tokens_total counter\n\
                vllm:prompt_tokens_total{engine=\"0\",model_name=\"org/model:v1\"} 8.128902e+06\n\
                # HELP atom:requests_running\n\
                # TYPE atom:requests_running gauge\n\
                atom:requests_running 9.0\n";
    let expected = "# HELP vllm:prompt_tokens_total Number of prefill tokens processed: all sources.\n\
                    # TYPE vllm:prompt_tokens_total counter\n\
                    vllm:prompt_tokens_total{engine=\"0\",model_name=\"org/model:v1\",source=\"w1\"} 8.128902e+06\n\
                    # HELP atom:requests_running\n\
                    # TYPE atom:requests_running gauge\n\
                    atom:requests_running{source=\"w1\"} 9.0\n";
    assert_eq!(aggregate_metrics(vec![pack("w1", body)]), expected);

    // Without a label to add, this body comes out as it went in: none of its samples
    // has a blank or a comma that is not written.
    let unlabelled = MetricPack {
        labels: vec![],
        metrics_text: body.to_string(),
    };
    assert_eq!(aggregate_metrics(vec![unlabelled]), body);
}

/// A family is written once, where it was first met, with the first help and type
/// given of it and every pack's samples: a family the packs list in another order, one
/// a pack lacks, and one whose type only a later pack tells.
#[test]
fn a_family_is_written_once_with_the_samples_of_every_pack() {
    let pack1 = pack(
        "w1",
        "# HELP a The first help.\n\
         # TYPE a gauge\n\
         a{x=\"1\"} 1\n\
         b 2\n\
         # TYPE d gauge\n",
    );
    let pack2 = pack(
        "w2",
        "# TYPE c counter\n\
         c 5\n\
         # TYPE b gauge\n\
         # HELP b Told after its type.\n\
         b 3\n\
         # HELP a Another help.\n\
         # TYPE a counter\n\
         a{x=\"2\"} 4\n",
    );
    let expected = "# HELP a The first help.\n\
                    # TYPE a gauge\n\
                    a{x=\"1\",source=\"w1\"} 1\n\
                    a{x=\"2\",source=\"w2\"} 4\n\
                    # HELP b Told after its type.\n\
                    # TYPE b gauge\n\
                    b{source=\"w1\"} 2\n\
                    b{source=\"w2\"} 3\n\
                    # TYPE d gauge\n\
                    # TYPE c counter\n\
                    c{source=\"w2\"} 5\n";
    assert_eq!(aggregate_metrics(vec![pack1, pack2]), expected);
}

/// The series of a histogram and of a summary are samples of the one family, and what
/// is named like a series of a family that has none is a family of its own.
#[test]
fn a_histogram_and_a_summary_keep_their_series_in_one_family() {
    let body = "# TYPE h histogram\n\
                h_bucket{le=\"0.5\"} 1\n\
                h_bucket{le=\"+Inf\"} 2\n\
                h_sum 0.7\n\
                h_count 2\n\
                # TYPE h_created gauge\n\
                h_created 1.7e+09\n\
                # TYPE s summary\n\
                s{quantile=\"0.5\"} 0.2\n\
                s_sum 3\n\
                s_count 4\n\
                # TYPE g gauge\n\
                g 1\n\
                g_sum 5\n";
    let expected = "# TYPE h histogram\n\
                    h_bucket{le=\"0.5\",source=\"w1\"} 1\n\
                    h_bucket{le=\"+Inf\",source=\"w1\"} 2\n\
                    h_sum{source=\"w1\"} 0.7\n\
                    h_count{source=\"w1\"} 2\n\
                    h_bucket{le=\"0.5\",source=\"w2\"} 1\n\
                    h_bucket{le=\"+Inf\",source=\"w2\"} 2\n\
                    h_sum{source=\"w2\"} 0.7\n\
                    h_count{source=\"w2\"} 2\n\
                    # TYPE h_created gauge\n\
                    h_created{source=\"w1\"} 1.7e+09\n\
                    h_created{source=\"w2\"} 1.7e+09\n\
                    # TYPE s summary\n\
                    s{quantile=\"0.5\",source=\"w1\"} 0.2\n\
                    s_sum{source=\"w1\"} 3\n\
                    s_count{source=\"w1\"} 4\n\
                    s{quantile=\"0.5\",source=\"w2\"} 0.2\n\
                    s_sum{source=\"w2\"} 3\n\
                    s_count{source=\"w2\"} 4\n\
                    # TYPE g gauge\n\
                    g{source=\"w1\"} 1\n\
                    g{source=\"w2\"} 1\n\
                    g_sum{source=\"w1\"} 5\n\
                    g_sum{source=\"w2\"} 5\n";
    assert_eq!(
        aggregate_metrics(vec![pack("w1", body), pack("w2", body)]),
        expected
    );
}

/// A family's type holds for the samples behind its `# HELP` line where an engine tells
/// the type first: the series of such a histogram are samples of the one family, each
/// pack's together. It does not hold behind the `# HELP` line of another family: what
/// is named like a series there is a family of its own.
#[test]
fn a_type_is_kept_past_the_help_of_its_own_family_alone() {
    let body = "# TYPE h histogram\n\
                # HELP h Told after its type.\n\
                h_bucket{le=\"+Inf\"} 2\n\
                h_sum 0.7\n\
                h_count 2\n\
                # HELP g Without a type.\n\
                g 1\n\
                g_sum 5\n";
    let expected = "# HELP h Told after its type.\n\
                    # TYPE h histogram\n\
                    h_bucket{le=\"+Inf\",source=\"w1\"} 2\n\
                    h_sum{source=\"w1\"} 0.7\n\
                    h_count{source=\"w1\"} 2\n\
                    h_bucket{le=\"+Inf\",source=\"w2\"} 2\n\
                    h_sum{source=\"w2\"} 0.7\n\
                    h_count{source=\"w2\"} 2\n\
                    # HELP g Without a type.\n\
                    g{source=\"w1\"} 1\n\
                    g{source=\"w2\"} 1\n\
                    g_sum{source=\"w1\"} 5\n\
                    g_sum{source=\"w2\"} 5\n";
    assert_eq!(
        aggregate_metrics(vec![pack("w1", body), pack("w2", body)]),
        expected
    );
}

/// What costs a strict parser the whole body costs the merged text nothing: a
/// histogram with a negative sum, as vLLM has written after requests ended in an
/// error, a type the parser does not know, a sample given twice, and a blank inside a
/// label block or before it, which is written without.
#[test]
fn a_body_a_strict_parser_rejects_is_merged() {
    let histogram = "# TYPE vllm:request_queue_time_seconds histogram\n\
                     vllm:request_queue_time_seconds_sum{engine=\"0\"} -54196558.86587797\n\
                     vllm:request_queue_time_seconds_bucket{engine=\"0\",le=\"+Inf\"} 6783.0\n\
                     vllm:request_queue_time_seconds_count{engine=\"0\"} 6783.0\n";
    let untyped = "# TYPE up untyped\nup 1\n";
    let twice = "down{engine=\"0\"} 1\ndown{engine=\"0\"} 2\n";
    let blank = "idle{engine=\"0\", model_name=\"m\" } 1\n";
    let spaced = "spaced {engine=\"0\"} 1\n";
    for body in [histogram, untyped, twice, blank, spaced] {
        assert!(parse_prometheus(&body.replace(':', "_")).is_err(), "{body}");
    }
    let body = [histogram, untyped, twice, blank, spaced].concat();
    let expected = "# TYPE vllm:request_queue_time_seconds histogram\n\
                    vllm:request_queue_time_seconds_sum{engine=\"0\",source=\"w1\"} -54196558.86587797\n\
                    vllm:request_queue_time_seconds_bucket{engine=\"0\",le=\"+Inf\",source=\"w1\"} 6783.0\n\
                    vllm:request_queue_time_seconds_count{engine=\"0\",source=\"w1\"} 6783.0\n\
                    # TYPE up untyped\n\
                    up{source=\"w1\"} 1\n\
                    down{engine=\"0\",source=\"w1\"} 1\n\
                    down{engine=\"0\",source=\"w1\"} 2\n\
                    idle{engine=\"0\",model_name=\"m\",source=\"w1\"} 1\n\
                    spaced{engine=\"0\",source=\"w1\"} 1\n";
    assert_eq!(aggregate_metrics(vec![pack("w1", &body)]), expected);
}

/// A line that is no sample is left out, and the samples beside it are kept: an error
/// page, a value that is no number, a label block that is none, a label's name that is
/// none, more than a value and a timestamp. So is a comment that tells neither a help
/// nor a type.
#[test]
fn a_line_that_is_no_sample_is_left_out() {
    let kept = "up{engine=\"0\"} 1\n";
    let expected = "up{engine=\"0\",source=\"w1\"} 1\n";
    for line in [
        "Internal Server Error",
        r#"{"detail":"Not Found"}"#,
        "<html><body>502 Bad Gateway</body></html>",
        "down",
        "down one",
        "down 1 later",
        "down 1 1700000000000 2",
        "9down 1",
        "do-wn 1",
        r#"down{engine="0" 1"#,
        r#"down{engine="0"}} 1"#,
        r#"down{engine=0} 1"#,
        r#"down{="0"} 1"#,
        r#"down{0engine="0"} 1"#,
        r#"down{engine="0" model_name="m"} 1"#,
        r#"down{engine="0\"} 1"#,
        r#"down{,} 1"#,
        "# scraped by nobody",
        "# EOF",
        "# TYPE down",
        "# HELPER down A help of no metric.",
        "# HELP do-wn A help of no metric.",
    ] {
        for body in [format!("{line}\n{kept}"), format!("{kept}{line}\n")] {
            assert_eq!(
                aggregate_metrics(vec![pack("w1", &body)]),
                expected,
                "{body}"
            );
        }
    }
}

/// A sample's label values are passed as written: an escaped quote and backslash, a
/// brace and a comma inside a value, text that is not ASCII. So are a special value and
/// a timestamp. A comma after the last label is taken and not written. The value of the
/// label added is escaped.
#[test]
fn label_values_values_and_timestamps_are_passed_as_written() {
    let body =
        "m{path=\"C:\\\\dir\\\\\\\"x\\\"\",note=\"a,b}c{d\",zh=\"模型\",} NaN 1700000000000\n\
                m{le=\"+Inf\"} +Inf\n\
                m{} -Inf\n\
                m 1e-3\n";
    let pack = MetricPack {
        labels: vec![("src".to_string(), "w\"1\\\n".to_string())],
        metrics_text: body.to_string(),
    };
    let expected = "m{path=\"C:\\\\dir\\\\\\\"x\\\"\",note=\"a,b}c{d\",zh=\"模型\",src=\"w\\\"1\\\\\\n\"} NaN 1700000000000\n\
                    m{le=\"+Inf\",src=\"w\\\"1\\\\\\n\"} +Inf\n\
                    m{src=\"w\\\"1\\\\\\n\"} -Inf\n\
                    m{src=\"w\\\"1\\\\\\n\"} 1e-3\n";
    assert_eq!(aggregate_metrics(vec![pack]), expected);
}

/// A label of a sample that is named as one the pack adds is kept as `exported_<name>`:
/// the pack's tells the sources apart.
#[test]
fn a_label_named_as_one_added_is_kept_as_exported() {
    let body = "up{source=\"engine\",job=\"x\"} 1\n";
    let expected = "up{exported_source=\"engine\",job=\"x\",source=\"w1\"} 1\n";
    assert_eq!(aggregate_metrics(vec![pack("w1", body)]), expected);
}
