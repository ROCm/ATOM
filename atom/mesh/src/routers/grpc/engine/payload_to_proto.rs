//! Backend-specific proto adapters. Single place where `GenerationPayload`
//! crosses the boundary into `mesh_grpc::*`.

use mesh_grpc::sglang_proto;

use super::vllm_engine::proto as vllm_proto;

use crate::protocols::common::StringOrArray;
use crate::routers::prepare::generation_payload::{GenerationPayload, PdMetadata};

pub fn to_sglang_proto(payload: &GenerationPayload) -> sglang_proto::GenerateRequest {
    sglang_proto::GenerateRequest {
        request_id: payload.request_id.clone(),
        tokenized: Some(sglang_proto::TokenizedInput {
            original_text: payload.text.clone(),
            input_ids: payload.token_ids.clone(),
        }),
        mm_inputs: None,
        sampling_params: Some(build_sglang_sampling_params(payload)),
        return_logprob: payload.logprob.return_logprob,
        logprob_start_len: payload.logprob.logprob_start_len,
        top_logprobs_num: payload.logprob.top_logprobs_num as i32,
        token_ids_logprob: payload.logprob.token_ids_logprob.clone(),
        return_hidden_states: payload.return_hidden_states,
        stream: payload.stream,
        log_metrics: payload.log_metrics,
        disaggregated_params: payload.pd_metadata.as_ref().map(to_sglang_disagg),
        ..Default::default()
    }
}

pub fn to_vllm_proto(payload: &GenerationPayload) -> vllm_proto::GenerateRequest {
    vllm_proto::GenerateRequest {
        request_id: payload.request_id.clone(),
        input: Some(vllm_proto::generate_request::Input::Tokenized(
            vllm_proto::TokenizedInput {
                original_text: payload.text.clone(),
                input_ids: payload.token_ids.clone(),
            },
        )),
        sampling_params: Some(build_vllm_sampling_params(payload)),
        stream: payload.stream,
        ..Default::default()
    }
}

/// The prefill leg of a vLLM Mooncake P/D pair: `kv_transfer_params` (the
/// prefill side's, `vllm::prefill_kv_transfer_params`) and the edits the HTTP
/// path makes to every vLLM prefill body (`vllm::inject_prefill`): one token,
/// not streamed, and a length-capped finish (`min_tokens=1`, `ignore_eos`, no
/// stop strings or stop ids). The producer hands its blocks to decode only
/// when the prefill finishes FINISHED_LENGTH_CAPPED.
pub fn to_vllm_prefill_leg(
    payload: &GenerationPayload,
    kv_transfer_params: &serde_json::Value,
    data_parallel_rank: Option<usize>,
) -> vllm_proto::GenerateRequest {
    let mut req = to_vllm_pd_leg(payload, kv_transfer_params, data_parallel_rank);
    req.stream = false;
    if let Some(params) = req.sampling_params.as_mut() {
        params.max_tokens = Some(1);
        params.min_tokens = 1;
        params.ignore_eos = true;
        params.stop.clear();
        params.stop_token_ids.clear();
    }
    req
}

/// The decode leg of a vLLM Mooncake P/D pair: the request as the client sent
/// it, with decode's `kv_transfer_params` (`vllm::decode_kv_transfer_params`).
pub fn to_vllm_decode_leg(
    payload: &GenerationPayload,
    kv_transfer_params: &serde_json::Value,
    data_parallel_rank: Option<usize>,
) -> vllm_proto::GenerateRequest {
    to_vllm_pd_leg(payload, kv_transfer_params, data_parallel_rank)
}

/// `data_parallel_rank` is sent where the HTTP path sends
/// `X-data-parallel-rank`. smg-grpc-servicer 0.5.5 ignored the field and
/// 0.15.0 reads it, but nothing relies on it until rank addressing over gRPC
/// is validated (see `vllm::fetch_vllm_prefill_info`).
fn to_vllm_pd_leg(
    payload: &GenerationPayload,
    kv_transfer_params: &serde_json::Value,
    data_parallel_rank: Option<usize>,
) -> vllm_proto::GenerateRequest {
    let mut req = to_vllm_proto(payload);
    req.kv_transfer_params_json = Some(kv_transfer_params.to_string());
    req.data_parallel_rank = data_parallel_rank.map(|rank| rank as i32);
    req
}

fn build_sglang_sampling_params(payload: &GenerationPayload) -> sglang_proto::SamplingParams {
    let stop = stop_strings(payload.stop.stop.as_ref());
    let stop_token_ids = payload.stop.stop_token_ids.clone().unwrap_or_default();
    let constraint = payload
        .tool_constraints
        .as_ref()
        .map(|(ty, val)| sglang_tool_constraint_to_proto(ty, val));

    sglang_proto::SamplingParams {
        temperature: payload.sampling.temperature,
        top_p: payload.sampling.top_p,
        top_k: payload.sampling.top_k,
        min_p: payload.sampling.min_p,
        frequency_penalty: payload.sampling.frequency_penalty,
        presence_penalty: payload.sampling.presence_penalty,
        repetition_penalty: payload.sampling.repetition_penalty,
        max_new_tokens: payload.sampling.max_new_tokens,
        stop,
        stop_token_ids,
        skip_special_tokens: payload.stop.skip_special_tokens,
        spaces_between_special_tokens: true,
        n: payload.sampling.n,
        min_new_tokens: payload.sampling.min_new_tokens,
        ignore_eos: payload.sampling.ignore_eos,
        no_stop_trim: payload.stop.no_stop_trim,
        constraint,
        ..Default::default()
    }
}

fn build_vllm_sampling_params(payload: &GenerationPayload) -> vllm_proto::SamplingParams {
    let stop = stop_strings(payload.stop.stop.as_ref());
    let stop_token_ids = payload.stop.stop_token_ids.clone().unwrap_or_default();
    let constraint = payload
        .tool_constraints
        .as_ref()
        .map(|(ty, val)| vllm_tool_constraint_to_proto(ty, val));

    vllm_proto::SamplingParams {
        temperature: Some(payload.sampling.temperature),
        top_p: payload.sampling.top_p,
        top_k: payload.sampling.top_k.max(0) as u32,
        min_p: payload.sampling.min_p,
        frequency_penalty: payload.sampling.frequency_penalty,
        presence_penalty: payload.sampling.presence_penalty,
        repetition_penalty: payload.sampling.repetition_penalty,
        max_tokens: payload.sampling.max_new_tokens.map(|v| v.max(0) as u32),
        min_tokens: payload.sampling.min_new_tokens.max(0) as u32,
        stop,
        stop_token_ids,
        skip_special_tokens: payload.stop.skip_special_tokens,
        spaces_between_special_tokens: true,
        ignore_eos: payload.sampling.ignore_eos,
        n: payload.sampling.n.max(0) as u32,
        constraint,
        ..Default::default()
    }
}

fn to_sglang_disagg(pd: &PdMetadata) -> sglang_proto::DisaggregatedParams {
    sglang_proto::DisaggregatedParams {
        bootstrap_host: pd.bootstrap_host.clone(),
        bootstrap_port: pd.bootstrap_port,
        bootstrap_room: pd.bootstrap_room,
    }
}

fn stop_strings(stop: Option<&StringOrArray>) -> Vec<String> {
    match stop {
        Some(StringOrArray::String(s)) => vec![s.clone()],
        Some(StringOrArray::Array(arr)) => arr.clone(),
        None => Vec::new(),
    }
}

fn sglang_tool_constraint_to_proto(
    constraint_type: &str,
    value: &str,
) -> sglang_proto::sampling_params::Constraint {
    match constraint_type {
        "json_schema" => sglang_proto::sampling_params::Constraint::JsonSchema(value.to_string()),
        "ebnf" => sglang_proto::sampling_params::Constraint::EbnfGrammar(value.to_string()),
        "regex" => sglang_proto::sampling_params::Constraint::Regex(value.to_string()),
        "structural_tag" => {
            sglang_proto::sampling_params::Constraint::StructuralTag(value.to_string())
        }
        other => panic!("unknown tool constraint type: {other}"),
    }
}

fn vllm_tool_constraint_to_proto(
    constraint_type: &str,
    value: &str,
) -> vllm_proto::sampling_params::Constraint {
    match constraint_type {
        "json_schema" => vllm_proto::sampling_params::Constraint::JsonSchema(value.to_string()),
        // vLLM names the BNF/grammar variant `Grammar`, not `EbnfGrammar`.
        "ebnf" | "grammar" => vllm_proto::sampling_params::Constraint::Grammar(value.to_string()),
        "regex" => vllm_proto::sampling_params::Constraint::Regex(value.to_string()),
        "structural_tag" => {
            vllm_proto::sampling_params::Constraint::StructuralTag(value.to_string())
        }
        other => panic!("unknown tool constraint type: {other}"),
    }
}
