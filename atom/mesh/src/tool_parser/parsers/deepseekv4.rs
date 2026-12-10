//! DeepSeek V4 / V4.1 DSML tool-call parser with dialect-specific markers.
//!
//! Adapted from `smg/crates/tool_parser/src/parsers/deepseek_dsml.rs` (V4 path).
//! ATOM keeps `DsmlParser` / `DsmlParser::new` as the public V4 constructor and
//! does not register DeepSeek V3 / V3.1 / V3.2 variants.
//!
//! ```text
//! <｜DSML｜tool_calls>
//! <｜DSML｜invoke name="func">
//! <｜DSML｜parameter name="key" string="true">value</｜DSML｜parameter>
//! </｜DSML｜invoke>
//! </｜DSML｜tool_calls>
//! ```
//!
//! Also supports direct JSON inside invoke blocks as a fallback format.

use std::collections::HashSet;

use async_trait::async_trait;
use openai_protocol::common::Tool;
use regex::Regex;
use serde_json::{Map, Number, Value};

use crate::tool_parser::{
    errors::{ParserError, ParserResult},
    parsers::helpers,
    traits::ToolParser,
    types::{FunctionCall, StreamingParseResult, ToolCall, ToolCallItem},
};

/// DeepSeek end-of-sentence marker. Some engines emit this as raw text at the
/// end of a truncated turn; it must never bleed into tool-call argument bytes.
const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";

/// Strip a trailing partial DSML closing tag from a string.
///
/// If the string ends with a prefix of `closing_tag` (e.g. `"Tokyo</｜DSML｜para"`
/// ends with a prefix of `"</｜DSML｜parameter>"`), that trailing portion is removed.
/// Unlike character-set stripping, this only removes text that actually starts
/// the specified closing tag, so legitimate value bytes are preserved.
fn strip_dsml_trailing(s: &str, closing_tag: &str) -> String {
    for (idx, _) in s.char_indices() {
        if closing_tag.starts_with(&s[idx..]) {
            return s[..idx].to_string();
        }
    }
    s.to_string()
}

/// The end of a call's name (vLLM's `INVOKE_NAME_END`): the name is all
/// text from `invoke name="` to it.
const INVOKE_NAME_END: &str = "\">";

/// The length of `text`'s longest suffix that may be the start of one of
/// `markers` (cut at character boundaries: the DSML markers are not ASCII).
fn held_tail(text: &str, markers: &[&str]) -> usize {
    text.char_indices()
        .map(|(at, _)| &text[at..])
        .find(|tail| {
            markers
                .iter()
                .any(|m| m.len() > tail.len() && m.starts_with(tail))
        })
        .map_or(0, str::len)
}

// vLLM's reading of a call's arguments, past its DSML: `DeepSeekV4Parser`'s
// `_unwrap_wrapper_args`, then `ParserEngine._fix_arg_types`, which types the
// values by the tool's JSON schema (`vllm/tool_parsers/utils.py`).

/// The properties of `name`'s parameters in `tools` (`find_tool_properties`).
fn tool_properties<'t>(tools: &'t [Tool], name: &str) -> Option<&'t Map<String, Value>> {
    let tool = tools.iter().find(|tool| tool.function.name == name)?;
    tool.function
        .parameters
        .get("properties")
        .and_then(Value::as_object)
        .filter(|properties| !properties.is_empty())
}

/// A call's arguments as vLLM converts them, with the request's `tools`:
/// a lone `arguments` or `input` wrapper the schema does not declare is
/// unwrapped, and the values are typed by the schema. Without the tool's
/// schema they stay as written.
fn convert_args_as_vllm(args_json: &str, name: &str, tools: &[Tool]) -> String {
    let Some(properties) = tool_properties(tools, name) else {
        return args_json.to_string();
    };
    let Ok(Value::Object(mut args)) = serde_json::from_str::<Value>(args_json) else {
        return args_json.to_string();
    };
    let mut changed = false;
    if let Some(inner) = unwrapped_args(&args, properties) {
        args = inner;
        changed = true;
    }
    changed |= coerce_object(&mut args, properties);
    match changed {
        true => serde_json::to_string(&args).unwrap_or_else(|_| args_json.to_string()),
        false => args_json.to_string(),
    }
}

/// `_unwrap_wrapper_args`: the arguments a lone undeclared `arguments` or
/// `input` key wraps (a JSON object or its text) when all of its keys are
/// declared.
fn unwrapped_args(
    args: &Map<String, Value>,
    properties: &Map<String, Value>,
) -> Option<Map<String, Value>> {
    let (key, inner) = args.iter().next().filter(|_| args.len() == 1)?;
    if !matches!(key.as_str(), "arguments" | "input") || properties.contains_key(key) {
        return None;
    }
    let inner = match inner {
        Value::String(text) => serde_json::from_str(text).ok()?,
        other => other.clone(),
    };
    match inner {
        Value::Object(inner) if inner.keys().all(|k| properties.contains_key(k)) => Some(inner),
        _ => None,
    }
}

/// `_coerce_dict`: each value with a schema typed by it; whether any changed.
fn coerce_object(args: &mut Map<String, Value>, properties: &Map<String, Value>) -> bool {
    let mut changed = false;
    for (key, value) in args.iter_mut() {
        if let Some(schema) = properties.get(key).filter(|s| s.is_object()) {
            changed |= coerce_value(value, schema);
        }
    }
    changed
}

/// `_coerce_value`: a string typed by `schema`, an object or array typed
/// through its `properties` or `items`, any other value typed from its JSON
/// text; whether it changed.
fn coerce_value(value: &mut Value, schema: &Value) -> bool {
    match value {
        Value::String(text) => match coerce_to_schema_type(text, &schema_types(schema)) {
            Some(coerced) => {
                *value = coerced;
                true
            }
            None => false,
        },
        Value::Object(object) => match schema.get("properties").and_then(Value::as_object) {
            Some(properties) => coerce_object(object, properties),
            None => false,
        },
        Value::Array(items) => match schema.get("items").filter(|s| s.is_object()) {
            Some(item_schema) => items.iter_mut().fold(false, |changed, item| {
                coerce_value(item, item_schema) | changed
            }),
            None => false,
        },
        other => {
            let text = other.to_string();
            let coerced =
                coerce_to_schema_type(&text, &schema_types(schema)).unwrap_or(Value::String(text));
            // A number typed as another number, or as another type, changes.
            if coerced == *other {
                return false;
            }
            *other = coerced;
            true
        }
    }
}

/// `extract_types_from_schema`: the types a schema allows, from its `type`,
/// its `enum`'s values and its `anyOf` / `oneOf` / `allOf`; `string` when it
/// names none.
fn schema_types(schema: &Value) -> HashSet<String> {
    let mut types = HashSet::new();
    let Some(schema) = schema.as_object() else {
        return HashSet::from(["string".to_string()]);
    };
    match schema.get("type") {
        Some(Value::String(t)) => {
            types.insert(t.clone());
        }
        Some(Value::Array(ts)) => {
            types.extend(ts.iter().filter_map(Value::as_str).map(str::to_string))
        }
        _ => {}
    }
    for value in schema
        .get("enum")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let t = match value {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(n) if n.is_f64() => "number",
            Value::Number(_) => "integer",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        };
        types.insert(t.to_string());
    }
    for choice in ["anyOf", "oneOf", "allOf"] {
        for sub in schema
            .get(choice)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            types.extend(schema_types(sub));
        }
    }
    if types.is_empty() {
        types.insert("string".to_string());
    }
    types
}

/// `_TYPE_ALIASES`: a schema type's spellings vLLM reads as a JSON type.
fn type_alias(t: &str) -> String {
    let t = t.trim().to_lowercase();
    let alias = match t.as_str() {
        "str" | "text" | "varchar" | "char" | "enum" => "string",
        "int" | "int32" | "int64" | "uint" | "uint32" | "uint64" | "long" | "short"
        | "unsigned" => "integer",
        "float" | "float32" | "float64" | "double" => "number",
        "bool" => "boolean",
        "dict" => "object",
        "arr" | "list" | "sequence" => "array",
        _ => return t,
    };
    alias.to_string()
}

/// `coerce_to_schema_type`: `value` as the first of `types` it reads as, in
/// the order null, integer, number, boolean, object, array, string; with no
/// type it reads as (or none vLLM knows), its JSON value. `None` keeps the
/// string as it is.
fn coerce_to_schema_type(value: &str, types: &HashSet<String>) -> Option<Value> {
    let types: HashSet<String> = types.iter().map(|t| type_alias(t)).collect();
    let has = |t: &str| types.contains(t);
    if has("null") && value.to_lowercase() == "null" {
        return Some(Value::Null);
    }
    if has("integer") {
        if let Some(int) = python_int(value) {
            return Some(int);
        }
    }
    if has("number") {
        if let Some(int) = python_int(value) {
            return Some(int);
        }
        if let Some(float) = python_float(value).filter(|f| f.is_finite()) {
            return Some(match float.fract() == 0.0 && float.abs() < 9.2e18 {
                true => Value::Number((float as i64).into()),
                false => Number::from_f64(float).map_or(Value::Null, Value::Number),
            });
        }
    }
    if has("boolean") {
        match value.trim().to_lowercase().as_str() {
            "true" | "1" => return Some(Value::Bool(true)),
            "false" | "0" => return Some(Value::Bool(false)),
            _ => {}
        }
    }
    if has("object") || has("array") {
        if let Ok(parsed) = serde_json::from_str::<Value>(value) {
            return Some(parsed);
        }
    }
    if has("string") {
        return None;
    }
    serde_json::from_str::<Value>(value).ok()
}

/// Python's `int(text)`: an optionally signed run of digits, `_` between
/// digits, surrounding whitespace allowed.
fn python_int(text: &str) -> Option<Value> {
    let digits = python_digits(text.trim())?;
    let body = digits.strip_prefix(['+', '-']).unwrap_or(&digits);
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let number = match digits.parse::<i128>() {
        Ok(int) => match (i64::try_from(int), u64::try_from(int)) {
            (Ok(int), _) => Number::from(int),
            (_, Ok(int)) => Number::from(int),
            // Beyond 64 bits the number is kept as JSON reads it.
            _ => Number::from_f64(int as f64)?,
        },
        Err(_) => Number::from_f64(digits.parse::<f64>().ok()?)?,
    };
    Some(Value::Number(number))
}

/// Python's `float(text)`: Rust's reading, with `_` between digits allowed.
fn python_float(text: &str) -> Option<f64> {
    python_digits(text.trim())?.parse().ok()
}

/// `text` without the `_`s Python allows in a number (each between two
/// digits); `None` where one stands elsewhere.
fn python_digits(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    for (i, b) in bytes.iter().enumerate() {
        if *b == b'_' {
            let digit =
                |j: Option<usize>| j.and_then(|j| bytes.get(j)).is_some_and(u8::is_ascii_digit);
            if !digit(i.checked_sub(1)) || !digit(Some(i + 1)) {
                return None;
            }
        }
    }
    Some(text.replace('_', ""))
}

/// Whether `args` (the call's arguments as read, before conversion) are a
/// lone `arguments` / `input` key the tool does not declare: the converter
/// unwraps them, but a later parameter undoes that.
fn lone_wrapper(args: &str, name: &str, tools: &[Tool]) -> bool {
    let Some(properties) = tool_properties(tools, name) else {
        return false;
    };
    matches!(
        serde_json::from_str::<Value>(args),
        Ok(Value::Object(object)) if object.len() == 1
            && object.keys().all(|k| {
                matches!(k.as_str(), "arguments" | "input") && !properties.contains_key(k)
            })
    )
}

/// vLLM's `_safe_arg_prefix` for an open call's arguments: up to the last
/// value, which later text may still change, except the text so far of a
/// string the schema types only as a string (any string without the tool's
/// schema); nothing while a lone wrapper may yet be unwrapped.
fn stable_args_prefix<'a>(args: &'a str, name: &str, tools: &[Tool]) -> &'a str {
    let properties = tool_properties(tools, name);
    let string_keys: Option<HashSet<&str>> = properties.map(|properties| {
        properties
            .iter()
            .filter(|(_, schema)| schema_types(schema) == HashSet::from(["string".to_string()]))
            .map(|(key, _)| key.as_str())
            .collect()
    });
    if let (Some(properties), Ok(Value::Object(object))) =
        (properties, serde_json::from_str::<Value>(args))
    {
        let wrapper = object.len() == 1
            && object.keys().all(|k| {
                matches!(k.as_str(), "arguments" | "input") && !properties.contains_key(k)
            });
        if wrapper {
            return "";
        }
    }
    let bytes = args.as_bytes();
    let (mut last_colon, mut last_key, mut pending_key) = (None, None, None);
    let (mut in_string, mut escape, mut string_start, mut depth) = (false, false, 0, 0i32);
    for (i, &c) in bytes.iter().enumerate() {
        if escape {
            escape = false;
        } else if in_string {
            match c {
                b'\\' => escape = true,
                b'"' => {
                    in_string = false;
                    if depth == 1 {
                        pending_key = Some(&args[string_start + 1..i]);
                    }
                }
                _ => {}
            }
        } else {
            match c {
                b'"' => {
                    in_string = true;
                    string_start = i;
                }
                b'{' | b'[' => depth += 1,
                b'}' | b']' => depth -= 1,
                b':' if depth == 1 => {
                    last_colon = Some(i);
                    last_key = pending_key.take();
                }
                _ => {}
            }
        }
    }
    let Some(colon) = last_colon else {
        return "";
    };
    let mut end = colon + 1;
    while bytes
        .get(end)
        .is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
    {
        end += 1;
    }
    let streams = bytes.get(end) == Some(&b'"')
        && match (&string_keys, last_key) {
            (None, _) => true,
            (Some(keys), Some(key)) => keys.contains(key),
            (Some(_), None) => false,
        };
    if !streams {
        return &args[..end];
    }
    let mut escape = false;
    for (i, &c) in bytes.iter().enumerate().skip(end + 1) {
        match (escape, c) {
            (true, _) => escape = false,
            (false, b'\\') => escape = true,
            (false, b'"') => return &args[..i],
            _ => {}
        }
    }
    args
}

pub struct DsmlParser {
    block_open: String,
    block_close: String,
    /// The block opener's other spelling, read as the block (V4.1: V4's block
    /// name with V4.1's spacing, as vLLM's `DSML_TOOL_START_VARIANTS`).
    block_variant: Option<String>,
    /// V4.1: read as vLLM's `DeepSeekV41Parser` reads the reply (a call
    /// without its block, a parameter without a `string` attribute, a block
    /// cut off by the length limit, a call whose name the request does not
    /// list, the text around and between the calls, the values typed by the
    /// tool's schema).
    as_vllm: bool,
    /// The opener of a call, which vLLM reads as a call with or without its
    /// block (`INVOKE_PREFIX`).
    invoke_prefix: String,
    /// Streaming, as vLLM: the reply has reached its calls (a block opener or
    /// a call); from there only calls are read.
    in_tools: bool,
    parameter_end_tag: String,
    invoke_end_tag: String,
    /// Regex for extracting full outer-block content
    tool_call_complete_regex: Regex,
    /// Regex for extracting complete invoke blocks (name + body)
    invoke_complete_regex: Regex,
    /// Regex for extracting complete parameter tags (name, string attr, value)
    parameter_complete_regex: Regex,
    /// Regex for matching partial parameter tag during streaming (no closing tag)
    partial_parameter_regex: Regex,
    /// Regex for matching invoke blocks (complete or partial, for streaming)
    invoke_regex: Regex,

    /// Buffer for accumulating incomplete patterns across chunks
    buffer: String,
    /// Stores complete tool call info for each tool being parsed
    prev_tool_call_arr: Vec<Value>,
    /// Index of currently streaming tool call (-1 means no active tool)
    current_tool_id: i32,
    /// Flag for whether current tool's name has been sent to client
    current_tool_name_sent: bool,
    /// Tracks raw JSON string content streamed to client for each tool's arguments
    streamed_args_for_tool: Vec<String>,
}

impl DsmlParser {
    /// Create a DeepSeek V4 parser (outer block token `tool_calls`).
    pub fn new() -> Self {
        Self::for_dialect("｜DSML｜", "tool_calls", false)
    }

    /// The released V4.1 dialect has a space after the sentinel and calls.
    pub fn v41() -> Self {
        Self::for_dialect("｜DSML｜ ", "calls", false)
    }

    /// The V4.1 dialect read as vLLM's `DeepSeekV41Parser` reads it
    /// (`as_vllm`), for a DeepSeek-V4.1 model whose workers are
    /// `vllm serve --grpc`.
    pub fn v41_as_vllm() -> Self {
        Self::for_dialect("｜DSML｜ ", "calls", true)
    }

    fn for_dialect(prefix: &str, section: &str, as_vllm: bool) -> Self {
        let block_open = format!("<{prefix}{section}>");
        let block_close = format!("</{prefix}{section}>");
        let block_variant = as_vllm.then(|| format!("<{prefix}tool_calls>"));
        let parameter_end_tag = format!("</{prefix}parameter>");
        let invoke_end_tag = format!("</{prefix}invoke>");
        let compile = |pattern: String| Regex::new(&pattern).expect("Valid DSML regex");
        let tool_call_complete_regex = compile(format!("(?s){block_open}(.*?){block_close}"));
        let invoke_complete_regex = compile(format!(
            r#"(?s)<{prefix}invoke\s+name="([^"]+)"\s*>(.*?){invoke_end_tag}"#
        ));
        // vLLM's V4.1 parser reads a parameter without a `string` attribute.
        let string_attr = match as_vllm {
            true => r#"(?:\s+string="([^"]*)")?"#,
            false => r#"\s+string="(true|false)""#,
        };
        let parameter_complete_regex = compile(format!(
            r#"(?s)<{prefix}parameter\s+name="([^"]+)"{string_attr}\s*>(.*?){parameter_end_tag}"#
        ));
        let partial_parameter_regex = compile(format!(
            r#"(?s)<{prefix}parameter\s+name="([^"]+)"{string_attr}\s*>(.*)$"#
        ));
        let invoke_regex = compile(format!(
            r#"(?s)<{prefix}invoke\s+name="([^"]*)"\s*>(.*?)({invoke_end_tag}|$)"#
        ));

        Self {
            block_open,
            block_close,
            block_variant,
            as_vllm,
            invoke_prefix: format!("<{prefix}invoke name=\""),
            in_tools: false,
            parameter_end_tag,
            invoke_end_tag,
            tool_call_complete_regex,
            invoke_complete_regex,
            parameter_complete_regex,
            partial_parameter_regex,
            invoke_regex,
            buffer: String::new(),
            prev_tool_call_arr: Vec::new(),
            current_tool_id: -1,
            current_tool_name_sent: false,
            streamed_args_for_tool: Vec::new(),
        }
    }

    /// Parse DSML parameters from invoke content into a JSON string.
    ///
    /// Supports two formats:
    /// 1. Direct JSON: content starts with `{` — returned as-is
    /// 2. XML parameters: `<｜DSML｜parameter name="k" string="true|false">v</｜DSML｜parameter>`
    ///
    /// When `allow_partial` is true (streaming), also matches open parameter tags
    /// and strips trailing DSML fragments.
    fn parse_parameters_from_dsml(&self, invoke_content: &str, allow_partial: bool) -> String {
        let trimmed = invoke_content.trim();

        // Direct JSON path (vLLM's V4.1 parser reads parameters only)
        if trimmed.starts_with('{') && !self.as_vllm {
            if allow_partial {
                // `strip_dsml_trailing` handles partial `</｜DSML｜invoke>` prefixes
                // but can't match the EOS sentinel (different prefix). Strip it
                // unconditionally so a truncated turn doesn't leak EOS into args.
                return strip_dsml_trailing(trimmed, &self.invoke_end_tag).replace(EOS_TOKEN, "");
            } else if trimmed.ends_with('}') {
                return trimmed.to_string();
            }
        }

        // XML parameter path
        let mut params = Map::new();

        for cap in self.parameter_complete_regex.captures_iter(invoke_content) {
            let name = cap.get(1).map_or("", |m| m.as_str());
            // Without the attribute, vLLM tries JSON and keeps the text otherwise.
            let is_string = cap.get(2).map_or("false", |m| m.as_str());
            // Strip any stray EOS marker — should never legitimately appear
            // inside a closed parameter, but defend against malformed output.
            let value = cap.get(3).map_or("", |m| m.as_str()).replace(EOS_TOKEN, "");

            let json_value = if is_string == "true" {
                Value::String(value.to_string())
            } else {
                serde_json::from_str(value.trim())
                    .unwrap_or_else(|_| Value::String(value.to_string()))
            };

            params.insert(name.to_string(), json_value);
        }

        // Partial parameter matching for streaming
        // Following SGLang: strip DSML fragments from remaining content BEFORE
        // running the partial regex, so the regex captures a clean value.
        if allow_partial {
            // Find where the last complete parameter match ended
            let last_match_end = self
                .parameter_complete_regex
                .find_iter(invoke_content)
                .last()
                .map(|m| m.end())
                .unwrap_or(0);

            let remaining = &invoke_content[last_match_end..];
            let cleaned = strip_dsml_trailing(remaining, &self.parameter_end_tag);

            if let Some(cap) = self.partial_parameter_regex.captures(&cleaned) {
                let name = cap.get(1).map_or("", |m| m.as_str());
                let is_string = cap.get(2).map_or("false", |m| m.as_str());
                // Strip EOS without trimming string values — `strip_dsml_trailing` above only
                // handles `</｜DSML｜parameter>` prefixes, so a truncated turn
                // with `value<EOS>` would otherwise stream EOS as arg bytes.
                let value = cap.get(3).map_or("", |m| m.as_str()).replace(EOS_TOKEN, "");
                let value = value.as_str();

                // Only add if we have actual content and this param isn't already complete
                if is_string == "true" && !value.is_empty() && !params.contains_key(name) {
                    params.insert(name.to_string(), Value::String(value.to_string()));
                } else if self.as_vllm && !params.contains_key(name) {
                    // vLLM's converter keeps an open non-string value that parses.
                    if let Ok(parsed) = serde_json::from_str::<Value>(value.trim()) {
                        params.insert(name.to_string(), parsed);
                    }
                }
            }
        }

        serde_json::to_string(&Value::Object(params)).unwrap_or_else(|_| "{}".to_string())
    }

    /// Whether the call body ends inside a parameter declared `string="true"`.
    fn open_parameter_is_string(&self, invoke_content: &str) -> bool {
        let last_match_end = self
            .parameter_complete_regex
            .find_iter(invoke_content)
            .last()
            .map_or(0, |m| m.end());
        let cleaned =
            strip_dsml_trailing(&invoke_content[last_match_end..], &self.parameter_end_tag);
        self.partial_parameter_regex
            .captures(&cleaned)
            .and_then(|cap| cap.get(2))
            .is_some_and(|attr| attr.as_str() == "true")
    }

    /// Where vLLM's reading of `text` leaves its content for its calls: the
    /// first block opener or call opener (`TOOL_START`, `INVOKE_PREFIX`).
    fn find_tools_start(&self, text: &str) -> Option<usize> {
        self.tools_starts()
            .into_iter()
            .filter_map(|start| text.find(start))
            .min()
    }

    /// The markers vLLM's reading leaves the content at.
    fn tools_starts(&self) -> Vec<&str> {
        [Some(&self.block_open), self.block_variant.as_ref()]
            .into_iter()
            .flatten()
            .chain([&self.invoke_prefix])
            .map(String::as_str)
            .collect()
    }

    /// Where a call's arguments end in `text`: its closer, or the block's
    /// (`INVOKE_END`, `TOOL_END`); the offset and length.
    fn find_invoke_end(&self, text: &str) -> Option<(usize, usize)> {
        [&self.invoke_end_tag, &self.block_close]
            .into_iter()
            .filter_map(|end| text.find(end.as_str()).map(|at| (at, end.len())))
            .min_by_key(|(at, _)| *at)
    }

    /// vLLM's reading of a whole reply (`DeepSeekV41Parser`'s states): the
    /// content runs to the first block or call opener, and is dropped if it
    /// is only whitespace and calls follow; each call runs from its opener to
    /// its closer or the block's, and all other text after the content is
    /// dropped, between calls and blocks or after them. A call cut off by the
    /// length limit keeps its open value, as when streaming. The arguments are
    /// typed by the tool's schema (`ParserEngine._fix_arg_types`).
    fn parse_complete_as_vllm(&self, text: &str, tools: &[Tool]) -> (String, Vec<ToolCall>) {
        let Some(start) = self.find_tools_start(text) else {
            return (text.to_string(), vec![]);
        };
        let mut calls = Vec::new();
        let mut rest = &text[start..];
        while let Some(at) = rest.find(self.invoke_prefix.as_str()) {
            let call = &rest[at + self.invoke_prefix.len()..];
            let (name, body) = match call.find(INVOKE_NAME_END) {
                Some(end) => (&call[..end], &call[end + INVOKE_NAME_END.len()..]),
                None => (call, ""),
            };
            let (args, complete) = match self.find_invoke_end(body) {
                Some((end, len)) => {
                    rest = &body[end + len..];
                    (&body[..end], true)
                }
                None => {
                    rest = "";
                    (body, false)
                }
            };
            let name = name.trim();
            if !name.is_empty() {
                let arguments = self.parse_parameters_from_dsml(args, !complete);
                calls.push(ToolCall {
                    function: FunctionCall {
                        name: name.to_string(),
                        arguments: convert_args_as_vllm(&arguments, name, tools),
                    },
                });
            }
        }
        let before = &text[..start];
        let normal_text = match before.trim().is_empty() && !calls.is_empty() {
            true => String::new(),
            false => before.to_string(),
        };
        (normal_text, calls)
    }

    /// `parse_incremental` as vLLM streams the reply: the content up to its
    /// calls, a marker's possible start held back; then each call's name, and
    /// its arguments as far as later text cannot change them
    /// (`stable_args_prefix`), the rest when the call closes.
    fn parse_incremental_as_vllm(&mut self, chunk: &str, tools: &[Tool]) -> StreamingParseResult {
        self.buffer.push_str(chunk);
        let mut normal_text = String::new();
        if !self.in_tools {
            let start = self.find_tools_start(&self.buffer);
            let ready = start.unwrap_or_else(|| {
                self.buffer.len() - held_tail(&self.buffer, &self.tools_starts())
            });
            normal_text = self.buffer.drain(..ready).collect();
            if start.is_none() {
                return StreamingParseResult {
                    normal_text,
                    calls: vec![],
                };
            }
            self.in_tools = true;
        }
        let mut calls = Vec::new();
        loop {
            // Text before a call is dropped, a call opener's possible start held.
            let at = self
                .buffer
                .find(self.invoke_prefix.as_str())
                .unwrap_or_else(|| {
                    self.buffer.len() - held_tail(&self.buffer, &[self.invoke_prefix.as_str()])
                });
            self.buffer.drain(..at);
            if !self.buffer.starts_with(self.invoke_prefix.as_str()) {
                break;
            }
            let name_at = self.invoke_prefix.len();
            let Some(name_len) = self.buffer[name_at..].find(INVOKE_NAME_END) else {
                break;
            };
            let name = self.buffer[name_at..name_at + name_len].trim().to_string();
            let body_at = name_at + name_len + INVOKE_NAME_END.len();
            let end = self.find_invoke_end(&self.buffer[body_at..]);
            let body_end = end.map_or(self.buffer.len(), |(at, _)| body_at + at);
            if !name.is_empty() {
                let body = self.buffer[body_at..body_end].to_string();
                self.stream_call(&name, &body, end.is_some(), tools, &mut calls);
            }
            let Some((at, len)) = end else {
                break;
            };
            self.buffer.drain(..body_at + at + len);
            if !name.is_empty() {
                self.current_tool_id += 1;
                self.current_tool_name_sent = false;
            }
        }
        StreamingParseResult { normal_text, calls }
    }

    /// The current call's name once, and the part of its arguments not yet
    /// streamed: all of them once it closes, else their stable prefix.
    fn stream_call(
        &mut self,
        name: &str,
        body: &str,
        complete: bool,
        tools: &[Tool],
        calls: &mut Vec<ToolCallItem>,
    ) {
        self.current_tool_id = self.current_tool_id.max(0);
        helpers::ensure_capacity(
            self.current_tool_id,
            &mut self.prev_tool_call_arr,
            &mut self.streamed_args_for_tool,
        );
        let tool_index = self.current_tool_id as usize;
        if !self.current_tool_name_sent {
            calls.push(ToolCallItem {
                tool_index,
                name: Some(name.to_string()),
                parameters: String::new(),
            });
            self.current_tool_name_sent = true;
        }
        // An open value streams only from a `string="true"` parameter, as vLLM's
        // extender streams it; any other open value can still change as a whole
        // (`"Dune"` then `"Dune" by Herbert`), so it waits for its closer.
        let partial = !complete && self.open_parameter_is_string(body);
        let raw = self.parse_parameters_from_dsml(body, partial);
        let args = convert_args_as_vllm(&raw, name, tools);
        let stable = match complete {
            true => args.as_str(),
            // Unwrapped so far, but a later parameter would undo the unwrap.
            false if lone_wrapper(&raw, name, tools) => "",
            false => stable_args_prefix(&args, name, tools),
        };
        let streamed = &mut self.streamed_args_for_tool[tool_index];
        if let Some(diff) = stable.strip_prefix(streamed.as_str()) {
            if !diff.is_empty() {
                streamed.push_str(diff);
                calls.push(ToolCallItem {
                    tool_index,
                    name: None,
                    parameters: diff.to_string(),
                });
            }
        }
        // What the call reads as so far, open value included, as the
        // non-streamed reading has it: a reply that ends here (the length cap)
        // gets the rest from `get_unstreamed_tool_args`. What was streamed
        // stops before any held value, so it is a prefix of this.
        let read = match complete || partial {
            true => args,
            false => {
                convert_args_as_vllm(&self.parse_parameters_from_dsml(body, true), name, tools)
            }
        };
        self.prev_tool_call_arr[tool_index] = serde_json::json!({
            "name": name,
            "arguments": read,
        });
    }

    /// Parse a single complete invoke block into a ToolCall
    fn parse_invoke(&self, name: &str, content: &str) -> ToolCall {
        let arguments = self.parse_parameters_from_dsml(content, false);

        ToolCall {
            function: FunctionCall {
                name: name.trim().to_string(),
                arguments,
            },
        }
    }
}

impl Default for DsmlParser {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ToolParser for DsmlParser {
    async fn parse_complete(&self, text: &str) -> ParserResult<(String, Vec<ToolCall>)> {
        if !self.has_tool_markers(text) {
            return Ok((text.to_string(), vec![]));
        }
        if self.as_vllm {
            return Ok(self.parse_complete_as_vllm(text, &[]));
        }

        let idx = text
            .find(self.block_open.as_str())
            .ok_or_else(|| ParserError::ParsingFailed("DSML marker not found".to_string()))?;
        let normal_text = text[..idx].trim_end().to_string();

        let mut tools = Vec::new();

        for fc_cap in self.tool_call_complete_regex.captures_iter(text) {
            let fc_content = fc_cap.get(1).map_or("", |m| m.as_str());

            for inv_cap in self.invoke_complete_regex.captures_iter(fc_content) {
                let func_name = inv_cap.get(1).map_or("", |m| m.as_str());
                let invoke_content = inv_cap.get(2).map_or("", |m| m.as_str());

                tools.push(self.parse_invoke(func_name, invoke_content));
            }
        }

        if tools.is_empty() {
            return Ok((normal_text, vec![]));
        }

        Ok((normal_text, tools))
    }

    async fn parse_complete_with_tools(
        &self,
        text: &str,
        tools: &[Tool],
    ) -> ParserResult<(String, Vec<ToolCall>)> {
        match self.as_vllm {
            true => Ok(self.parse_complete_as_vllm(text, tools)),
            false => self.parse_complete(text).await,
        }
    }

    async fn parse_incremental(
        &mut self,
        chunk: &str,
        tools: &[Tool],
    ) -> ParserResult<StreamingParseResult> {
        if self.as_vllm {
            return Ok(self.parse_incremental_as_vllm(chunk, tools));
        }
        self.buffer.push_str(chunk);
        let current_text = self.buffer.clone();

        // Check for DSML markers or partial DSML prefixes.
        //
        // `<｜DSML｜` is a single BPE token in DeepSeek's tokenizer (id 128793),
        // so real streams deliver it atomically. We flag the stream as DSML as
        // soon as the sentinel appears anywhere in the buffer — we don't wait
        // for a complete outer `<｜DSML｜tool_calls>` opener, because live
        // backends chunk the opener into per-token pieces after the sentinel
        // (e.g. `<｜DSML｜` + `tool` + `_c` + `all` + `s` + `>`). Without this,
        // chunk 2 of a live stream would flush the buffer on the passthrough
        // path and lose the sentinel, turning every subsequent chunk into plain
        // text.
        let has_dsml = current_text.contains("<｜DSML｜");
        let has_partial_prefix = current_text.char_indices().any(|(i, _)| {
            [
                "<｜DSML｜",
                "</｜DSML｜",
                self.block_close.as_str(),
                self.parameter_end_tag.as_str(),
                self.invoke_end_tag.as_str(),
            ]
            .iter()
            .any(|tag| tag.starts_with(&current_text[i..]))
        });

        if !has_dsml && !has_partial_prefix {
            let mut normal_text = std::mem::take(&mut self.buffer);
            for end_token in [
                self.block_close.as_str(),
                &self.invoke_end_tag,
                &self.parameter_end_tag,
                EOS_TOKEN,
            ] {
                normal_text = normal_text.replace(end_token, "");
            }
            return Ok(StreamingParseResult {
                normal_text,
                calls: vec![],
            });
        }

        // If we have partial prefix but no actual DSML content, buffer and wait
        if !has_dsml && has_partial_prefix {
            return Ok(StreamingParseResult::default());
        }

        let mut normal_text = String::new();
        if self.current_tool_id < 0 {
            if let Some(start) = self.buffer.find("<｜DSML｜") {
                normal_text.push_str(&self.buffer[..start]);
                self.buffer.drain(..start);
            }
        }
        let tool_indices = helpers::get_tool_indices(tools);
        let mut all_calls: Vec<ToolCallItem> = Vec::new();

        // Process invoke blocks in a loop (handles multiple complete invokes in buffer)
        loop {
            let buf_snapshot = self.buffer.clone();
            let invoke_match = self.invoke_regex.captures(&buf_snapshot);

            let captures = match invoke_match {
                Some(c) => c,
                None => break,
            };

            let func_name = captures
                .get(1)
                .map_or(String::new(), |m| m.as_str().trim().to_string());
            let invoke_content = captures
                .get(2)
                .map_or(String::new(), |m| m.as_str().to_string());
            let is_complete = captures
                .get(3)
                .is_some_and(|m| m.as_str().contains(self.invoke_end_tag.as_str()));
            let match_end = captures.get(0).map(|m| m.end());
            drop(captures);

            // Skip if tool name is absent or not in the provided tools list.
            // Empty names reach this branch because `invoke_regex` allows
            // `name=""` (quantifier `*` not `+`); the loosened regex + this
            // guard together ensure a malformed `name=""` block is advanced
            // past instead of trapping the buffer forever.
            let name_invalid =
                func_name.is_empty() || !tool_indices.contains_key(func_name.as_str());
            if name_invalid {
                tracing::debug!("Invalid tool name '{}' - skipping", func_name);
                if is_complete {
                    // Complete invalid invoke — advance buffer past it and try next
                    if let Some(end) = match_end {
                        self.buffer = self.buffer[end..].to_string();
                    }
                    continue;
                } else {
                    // Incomplete invalid invoke — reset state and wait for more data
                    // Return any calls already collected from previous complete invokes
                    helpers::reset_current_tool_state(
                        &mut self.buffer,
                        &mut self.current_tool_name_sent,
                        &mut self.streamed_args_for_tool,
                        &self.prev_tool_call_arr,
                    );
                    return Ok(StreamingParseResult {
                        normal_text,
                        calls: all_calls,
                    });
                }
            }

            // Initialize state on first tool
            if self.current_tool_id == -1 {
                self.current_tool_id = 0;
                self.prev_tool_call_arr = Vec::new();
                self.streamed_args_for_tool = vec![String::new()];
            }

            helpers::ensure_capacity(
                self.current_tool_id,
                &mut self.prev_tool_call_arr,
                &mut self.streamed_args_for_tool,
            );

            // Emit tool name if not sent
            if !self.current_tool_name_sent && !func_name.is_empty() {
                all_calls.push(ToolCallItem {
                    tool_index: self.current_tool_id as usize,
                    name: Some(func_name.to_string()),
                    parameters: String::new(),
                });
                self.current_tool_name_sent = true;

                let tool_id = self.current_tool_id as usize;
                if self.prev_tool_call_arr.len() <= tool_id {
                    self.prev_tool_call_arr
                        .resize_with(tool_id + 1, || Value::Null);
                }
                self.prev_tool_call_arr[tool_id] = serde_json::json!({
                    "name": func_name,
                    "arguments": {},
                });
            }

            // Parse current arguments (partial or complete)
            let current_args = self.parse_parameters_from_dsml(&invoke_content, !is_complete);
            let tool_id = self.current_tool_id as usize;

            // Compute diff against what we've already sent
            let sent_len = self
                .streamed_args_for_tool
                .get(tool_id)
                .map(|s| s.len())
                .unwrap_or(0);

            let prev_args = if tool_id < self.prev_tool_call_arr.len() {
                self.prev_tool_call_arr[tool_id]
                    .get("arguments")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            } else {
                None
            };

            let argument_diff = if is_complete {
                if sent_len < current_args.len() {
                    Some(current_args[sent_len..].to_string())
                } else {
                    Some(String::new())
                }
            } else if let Some(prev) = &prev_args {
                if current_args == *prev {
                    None
                } else {
                    let prefix = helpers::find_common_prefix(prev, &current_args);
                    if prefix.len() > sent_len {
                        Some(prefix[sent_len..].to_string())
                    } else {
                        None
                    }
                }
            } else {
                None
            };

            if let Some(diff) = argument_diff {
                if !diff.is_empty() {
                    if tool_id < self.streamed_args_for_tool.len() {
                        self.streamed_args_for_tool[tool_id].push_str(&diff);
                    }
                    all_calls.push(ToolCallItem {
                        tool_index: tool_id,
                        name: None,
                        parameters: diff,
                    });
                }
            }

            // Update prev state
            if tool_id < self.prev_tool_call_arr.len() {
                self.prev_tool_call_arr[tool_id] = serde_json::json!({
                    "name": func_name,
                    "arguments": current_args,
                });
            }

            // If invoke is complete, advance to next tool
            if is_complete {
                if let Some(end) = match_end {
                    self.buffer = self.buffer[end..].to_string();
                } else {
                    self.buffer.clear();
                }
                self.current_tool_id += 1;
                self.current_tool_name_sent = false;
                continue;
            } else {
                break;
            }
        }

        if let Some(end) = self.buffer.find(self.block_close.as_str()) {
            let tail = end + self.block_close.len();
            normal_text.push_str(&self.buffer[tail..]);
            self.buffer.clear();
        }
        Ok(StreamingParseResult {
            normal_text,
            calls: all_calls,
        })
    }

    fn has_tool_markers(&self, text: &str) -> bool {
        match self.as_vllm {
            true => self.find_tools_start(text).is_some(),
            false => text.contains(self.block_open.as_str()),
        }
    }

    fn get_unstreamed_tool_args(&self) -> Option<Vec<ToolCallItem>> {
        if !self.as_vllm {
            return helpers::get_unstreamed_args(
                &self.prev_tool_call_arr,
                &self.streamed_args_for_tool,
            );
        }
        // The arguments are kept as the JSON text streamed, not as a value:
        // the rest of the last call's text (a call cut off by the length
        // limit streams only the stable prefix of its arguments).
        let tool_index = self.prev_tool_call_arr.len().checked_sub(1)?;
        let expected = self.prev_tool_call_arr[tool_index].get("arguments")?;
        let expected = match expected {
            Value::String(text) => text.clone(),
            other => serde_json::to_string(other).ok()?,
        };
        let streamed = self.streamed_args_for_tool.get(tool_index)?;
        let remaining = expected.strip_prefix(streamed.as_str())?;
        (!remaining.is_empty()).then(|| {
            vec![ToolCallItem {
                tool_index,
                name: None,
                parameters: remaining.to_string(),
            }]
        })
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.prev_tool_call_arr.clear();
        self.current_tool_id = -1;
        self.current_tool_name_sent = false;
        self.streamed_args_for_tool.clear();
        self.in_tools = false;
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json;

    use super::DsmlParser;
    use crate::tool_parser::traits::ToolParser;

    fn create_test_tools() -> Vec<Tool> {
        vec![
            Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "search".to_string(),
                    description: Some("Search".to_string()),
                    parameters: json!({
                        "type": "object",
                        "properties": { "query": {"type": "string"} }
                    }),
                    strict: None,
                },
            },
            Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "get_weather".to_string(),
                    description: Some("Weather".to_string()),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "location": {"type": "string"}
                        }
                    }),
                    strict: None,
                },
            },
            Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "process".to_string(),
                    description: Some("Process".to_string()),
                    parameters: json!({
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "count": {"type": "number"},
                            "enabled": {"type": "boolean"}
                        }
                    }),
                    strict: None,
                },
            },
        ]
    }

    #[tokio::test]
    async fn parses_dsml_invoke_and_json_arguments() {
        let parser = DsmlParser::new();
        let (content, calls) = parser
            .parse_complete(
                "before<｜DSML｜tool_calls><｜DSML｜invoke name=\"weather\"><｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
            )
            .await
            .unwrap();

        assert_eq!(content, "before");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "weather");
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
    }

    #[tokio::test]
    async fn parse_complete_mixed_types_and_direct_json() {
        let parser = DsmlParser::new();

        let mixed = concat!(
            "<｜DSML｜tool_calls>\n",
            "<｜DSML｜invoke name=\"process\">\n",
            "<｜DSML｜parameter name=\"text\" string=\"true\">hello</｜DSML｜parameter>\n",
            "<｜DSML｜parameter name=\"count\" string=\"false\">42</｜DSML｜parameter>\n",
            "<｜DSML｜parameter name=\"enabled\" string=\"false\">true</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜tool_calls>",
        );
        let (_normal_text, tools) = parser.parse_complete(mixed).await.unwrap();
        let args: serde_json::Value = serde_json::from_str(&tools[0].function.arguments).unwrap();
        assert_eq!(args["text"], "hello");
        assert_eq!(args["count"], 42);
        assert_eq!(args["enabled"], true);

        let json_input = concat!(
            "<｜DSML｜tool_calls>\n",
            "<｜DSML｜invoke name=\"get_weather\">\n",
            "{\"location\": \"Beijing\"}\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜tool_calls>",
        );
        let (_normal_text, tools) = parser.parse_complete(json_input).await.unwrap();
        let args: serde_json::Value = serde_json::from_str(&tools[0].function.arguments).unwrap();
        assert_eq!(args["location"], "Beijing");
    }

    #[test]
    fn v4_format_detection_ignores_v32_block() {
        let parser = DsmlParser::new();
        assert!(parser.has_tool_markers("<｜DSML｜tool_calls>"));
        assert!(!parser.has_tool_markers("<｜DSML｜function_calls>"));
        assert!(!parser.has_tool_markers("plain text"));
    }

    #[tokio::test]
    async fn v32_payload_passthrough() {
        let parser = DsmlParser::new();
        let v32_input = concat!(
            "<｜DSML｜function_calls>\n",
            "<｜DSML｜invoke name=\"search\">\n",
            "<｜DSML｜parameter name=\"query\" string=\"true\">test</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜function_calls>",
        );
        let (normal_text, tools) = parser.parse_complete(v32_input).await.unwrap();
        assert!(tools.is_empty());
        assert_eq!(normal_text, v32_input);
    }

    #[tokio::test]
    async fn streaming_single_tool_emits_name_then_parameter_deltas() {
        let tools = create_test_tools();
        let mut parser = DsmlParser::new();
        let chunks = [
            "<｜DSML｜tool_calls>\n",
            "<｜DSML｜invoke name=\"get_weather\">\n",
            "<｜DSML｜parameter name=\"location\" string=\"true\">",
            "Beijing",
            "</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜tool_calls>",
        ];

        let mut found_name = false;
        let mut collected_args = String::new();
        for chunk in chunks {
            let result = parser.parse_incremental(chunk, &tools).await.unwrap();
            for call in result.calls {
                if let Some(name) = call.name {
                    assert_eq!(name, "get_weather");
                    found_name = true;
                }
                collected_args.push_str(&call.parameters);
            }
        }
        assert!(found_name);
        assert!(collected_args.contains("Beijing"));
    }

    #[tokio::test]
    async fn streaming_strips_eos_from_partial_parameter() {
        let tools = create_test_tools();
        let mut parser = DsmlParser::new();
        let chunks = [
            "<｜DSML｜tool_calls>\n",
            "<｜DSML｜invoke name=\"get_weather\">\n",
            "<｜DSML｜parameter name=\"location\" string=\"true\">Beijing",
            "<｜end▁of▁sentence｜>",
        ];

        let mut collected_args = String::new();
        for chunk in chunks {
            let result = parser.parse_incremental(chunk, &tools).await.unwrap();
            for call in result.calls {
                collected_args.push_str(&call.parameters);
            }
        }
        assert!(
            !collected_args.contains("<｜end▁of▁sentence｜>"),
            "EOS must not leak into streamed argument bytes, got: {collected_args:?}"
        );
    }

    #[tokio::test]
    async fn streaming_malformed_empty_name_does_not_trap_buffer() {
        let tools = create_test_tools();
        let mut parser = DsmlParser::new();
        let chunks = [
            "<｜DSML｜tool_calls>\n",
            "<｜DSML｜invoke name=\"\">junk</｜DSML｜invoke>\n",
            "<｜DSML｜invoke name=\"search\">\n",
            "<｜DSML｜parameter name=\"query\" string=\"true\">bar</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜tool_calls>",
        ];

        let mut tool_names: Vec<String> = Vec::new();
        for chunk in chunks {
            let result = parser.parse_incremental(chunk, &tools).await.unwrap();
            for call in result.calls {
                if let Some(name) = call.name {
                    tool_names.push(name);
                }
            }
        }
        assert_eq!(tool_names, vec!["search"]);
    }

    #[tokio::test]
    async fn streaming_bpe_chunked_opener() {
        let tools = create_test_tools();
        let mut parser = DsmlParser::new();
        let chunks = [
            "\n\n",
            "<｜DSML｜",
            "tool",
            "_c",
            "all",
            "s",
            ">\n",
            "<｜DSML｜",
            "inv",
            "oke",
            " name",
            "=\"",
            "get",
            "_",
            "weather",
            "\">\n",
            "<｜DSML｜",
            "parameter",
            " name",
            "=\"",
            "location",
            "\"",
            " string",
            "=\"",
            "true",
            "\">",
            "Tokyo",
            "</｜DSML｜",
            "parameter",
            ">\n",
            "</｜DSML｜",
            "inv",
            "oke",
            ">\n",
            "</｜DSML｜",
            "tool",
            "_c",
            "all",
            "s",
            ">",
        ];

        let mut tool_names: Vec<String> = Vec::new();
        let mut collected_args = String::new();
        let mut normal_text = String::new();
        for chunk in chunks {
            let result = parser.parse_incremental(chunk, &tools).await.unwrap();
            normal_text.push_str(&result.normal_text);
            for call in result.calls {
                if let Some(name) = call.name {
                    tool_names.push(name);
                }
                collected_args.push_str(&call.parameters);
            }
        }

        assert_eq!(tool_names, vec!["get_weather"]);
        assert!(collected_args.contains("Tokyo"));
        assert!(!normal_text.contains("<｜DSML｜"));
    }

    #[tokio::test]
    async fn reset_clears_streaming_state() {
        let tools = create_test_tools();
        let mut parser = DsmlParser::new();
        let _ = parser
            .parse_incremental(
                "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"search\">",
                &tools,
            )
            .await
            .unwrap();
        parser.reset();

        let chunks = [
            "<｜DSML｜tool_calls>\n",
            "<｜DSML｜invoke name=\"get_weather\">\n",
            "<｜DSML｜parameter name=\"location\" string=\"true\">Oslo</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜tool_calls>",
        ];
        let mut tool_names = Vec::new();
        let mut collected_args = String::new();
        for chunk in chunks {
            let result = parser.parse_incremental(chunk, &tools).await.unwrap();
            for call in result.calls {
                if let Some(name) = call.name {
                    tool_names.push(name);
                }
                collected_args.push_str(&call.parameters);
            }
        }
        assert_eq!(tool_names, vec!["get_weather"]);
        assert!(collected_args.contains("Oslo"));
    }
    #[tokio::test]
    async fn v41_shared_fixtures_at_every_utf8_boundary() {
        let fixtures: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../tests/entrypoints/fixtures/deepseek_v41_dsml.json"
        ))
        .unwrap();
        for fixture in fixtures.as_array().unwrap() {
            let text = fixture["text"].as_str().unwrap();
            let expected = fixture["calls"].as_array().unwrap();
            let tools: Vec<Tool> = expected
                .iter()
                .map(|call| Tool {
                    tool_type: "function".to_owned(),
                    function: Function {
                        name: call["name"].as_str().unwrap().to_owned(),
                        description: None,
                        parameters: json!({"type": "object"}),
                        strict: None,
                    },
                })
                .collect();
            let (content, calls) = DsmlParser::v41().parse_complete(text).await.unwrap();
            assert_eq!(content, fixture["content"].as_str().unwrap());
            assert_eq!(calls.len(), expected.len());
            for (actual, expected) in calls.iter().zip(expected) {
                assert_eq!(actual.function.name, expected["name"].as_str().unwrap());
                let args: serde_json::Value =
                    serde_json::from_str(&actual.function.arguments).unwrap();
                assert_eq!(args, expected["arguments"]);
            }
            let mut partitions: Vec<Vec<&str>> = text
                .char_indices()
                .map(|(i, _)| vec![&text[..i], &text[i..]])
                .collect();
            partitions.push(
                text.char_indices()
                    .map(|(i, c)| &text[i..i + c.len_utf8()])
                    .collect(),
            );
            for chunks in partitions {
                let mut parser = DsmlParser::v41();
                let mut content = String::new();
                let mut names: Vec<String> = Vec::new();
                let mut arguments: Vec<String> = Vec::new();
                for chunk in chunks {
                    let parsed = parser.parse_incremental(chunk, &tools).await.unwrap();
                    content.push_str(&parsed.normal_text);
                    for call in parsed.calls {
                        if let Some(name) = call.name {
                            names.push(name);
                            arguments.push(String::new());
                        }
                        arguments[call.tool_index].push_str(&call.parameters);
                    }
                }
                assert_eq!(content, fixture["content"].as_str().unwrap());
                assert_eq!(names.len(), expected.len());
                for (i, call) in expected.iter().enumerate() {
                    assert_eq!(names[i], call["name"].as_str().unwrap());
                    let actual: serde_json::Value = serde_json::from_str(&arguments[i]).unwrap();
                    assert_eq!(actual, call["arguments"]);
                }
            }
        }
    }

    /// A reply streamed in `size`-character pieces through `parser`: its
    /// content and calls.
    async fn streamed_with(
        mut parser: DsmlParser,
        text: &str,
        tools: &[Tool],
        size: usize,
    ) -> (String, Vec<(String, String)>) {
        let (mut content, mut calls) = (String::new(), Vec::<(String, String)>::new());
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        for piece in chars.chunks(size) {
            let (start, _) = piece[0];
            let (last, c) = piece[piece.len() - 1];
            let parsed = parser
                .parse_incremental(&text[start..last + c.len_utf8()], tools)
                .await
                .unwrap();
            content.push_str(&parsed.normal_text);
            for call in parsed.calls {
                if let Some(name) = call.name {
                    calls.push((name, String::new()));
                }
                calls[call.tool_index].1.push_str(&call.parameters);
            }
        }
        for item in parser.get_unstreamed_tool_args().unwrap_or_default() {
            calls[item.tool_index].1.push_str(&item.parameters);
        }
        (content, calls)
    }

    /// A V4.1 reply streamed a character at a time as vLLM reads it.
    async fn v41_streamed(text: &str, tools: &[Tool]) -> (String, Vec<(String, String)>) {
        streamed_with(DsmlParser::v41_as_vllm(), text, tools, 1).await
    }

    fn parsed_calls(calls: Vec<(String, String)>) -> Vec<(String, serde_json::Value)> {
        calls
            .into_iter()
            .map(|(name, args)| {
                let args = serde_json::from_str(&args)
                    .unwrap_or_else(|e| panic!("{name} arguments {args:?}: {e}"));
                (name, args)
            })
            .collect()
    }

    /// Checks `text`'s content and calls, read whole and streamed a character
    /// at a time (the streamed content may keep whitespace only, which the
    /// reasoning parser drops before the calls).
    async fn assert_v41_reads(
        text: &str,
        tools: &[Tool],
        content: &str,
        calls: &[(&str, serde_json::Value)],
    ) {
        let calls: Vec<(String, serde_json::Value)> = calls
            .iter()
            .map(|(name, args)| (name.to_string(), args.clone()))
            .collect();
        let (got_content, got_calls) = DsmlParser::v41_as_vllm()
            .parse_complete_with_tools(text, tools)
            .await
            .unwrap();
        let got_calls: Vec<_> = got_calls
            .into_iter()
            .map(|c| (c.function.name, c.function.arguments))
            .collect();
        assert_eq!(
            (got_content.as_str(), &parsed_calls(got_calls)),
            (content, &calls),
            "{text}"
        );
        for size in [1, 3, usize::MAX] {
            let size = size.min(text.chars().count()).max(1);
            let (got_content, got_calls) =
                streamed_with(DsmlParser::v41_as_vllm(), text, tools, size).await;
            let content_agrees =
                got_content == content || (content.is_empty() && got_content.trim().is_empty());
            assert!(content_agrees, "streamed by {size} {text}: {got_content:?}");
            assert_eq!(parsed_calls(got_calls), calls, "streamed by {size} {text}");
        }
    }

    /// V4.1 reads the block as vLLM's `DeepSeekV41Parser` does.
    #[tokio::test]
    async fn v41_reads_the_block_as_vllm() {
        let tools = create_test_tools();
        let cases = [
            // No `string` attribute: JSON where it parses, else the text.
            (
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"process\">\n<｜DSML｜ parameter name=\"count\">3</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"text\">hi</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                "",
                vec![("process", json!({"count": 3, "text": "hi"}))],
            ),
            // V4's block name with V4.1's spacing; text after the block dropped.
            (
                "Let me check.\n\n<｜DSML｜ tool_calls>\n<｜DSML｜ invoke name=\"search\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ tool_calls>\n\nTrailing.",
                "Let me check.\n\n",
                vec![("search", json!({"query": "x"}))],
            ),
            // Cut off by the length limit: the open value recovered.
            (
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">杭州</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3",
                "",
                vec![("get_weather", json!({"city": "杭州", "days": 3}))],
            ),
            // A name the request does not list is kept.
            (
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"unknown\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                "",
                vec![("unknown", json!({"a": "b"}))],
            ),
        ];
        for (text, content, calls) in cases {
            assert_v41_reads(text, &tools, content, &calls).await;
        }
    }

    /// The registry's `dsml_v41` (ATOM's workers, the `deepseek-v4.1*` names)
    /// reads V4.1 as before; `dsml_v41_vllm` reads it as vLLM does.
    #[tokio::test]
    async fn dsml_v41_keeps_its_reading_beside_vllms() {
        let tools = create_test_tools();
        let json_body = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n{\"city\": \"Oslo\"}\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (_, calls) = DsmlParser::v41().parse_complete(json_body).await.unwrap();
        assert_eq!(
            (
                calls[0].function.name.as_str(),
                calls[0].function.arguments.as_str()
            ),
            ("get_weather", r#"{"city": "Oslo"}"#)
        );
        let (_, calls) = DsmlParser::v41_as_vllm()
            .parse_complete(json_body)
            .await
            .unwrap();
        assert_eq!(calls[0].function.arguments, "{}");
        // Streamed: an unlisted name is skipped, the text between the calls and
        // after the block kept.
        let reply = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"unknown\">\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"search\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>after";
        let (content, calls) = streamed_with(DsmlParser::v41(), reply, &tools, 1).await;
        assert_eq!(
            (content.as_str(), parsed_calls(calls)),
            (
                "\n\n\nafter",
                vec![("search".to_string(), json!({"query": "x"}))]
            )
        );
        let (content, calls) = v41_streamed(reply, &tools).await;
        assert_eq!(
            (content.as_str(), calls.len()),
            ("", 2),
            "as vLLM: every call, nothing after them"
        );
        let factory = crate::tool_parser::ParserFactory::new();
        assert!(factory.registry().has_parser("dsml_v41_vllm"));
        assert_eq!(
            crate::routers::prepare::V41_TOOL_PARSER,
            "dsml_v41_vllm",
            "a vLLM gRPC worker's DeepSeek-V4.1 reply is read as vLLM reads it"
        );
    }

    /// Tools whose schemas type the values as vLLM's `_fix_arg_types` does.
    fn typed_tools() -> Vec<Tool> {
        serde_json::from_value(json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"}, "days": {"type": "integer"},
                    "temp": {"type": "number"}, "flag": {"type": "boolean"},
                    "opt": {"type": ["string", "null"]}, "obj": {"type": "object"},
                    "arr": {"type": "array", "items": {"type": "integer"}}
                }
            }}},
            {"type": "function", "function": {"name": "f", "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"}, "b": {"type": "integer"},
                    "c": {"type": "string"}, "d": {"type": "string"},
                    "e": {"type": "integer"}, "g": {"type": "number"},
                    "h": {"type": "boolean"}, "i": {"type": "array"},
                    "j": {"type": "string"}, "k": {"type": "integer"},
                    "l": {"type": "weird"},
                    "m": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "n": {"enum": [1, 2]}, "o": {"type": "int"},
                    "p": {"type": "object", "properties": {"q": {"type": "integer"}}},
                    "r": {"type": "object", "properties": {"q": {"type": "integer"}}}
                }
            }}}
        ]))
        .unwrap()
    }

    const D: &str = "｜DSML｜ ";

    fn param(name: &str, value: &str, string: Option<bool>) -> String {
        match string {
            Some(string) => {
                format!("<{D}parameter name=\"{name}\" string=\"{string}\">{value}</{D}parameter>")
            }
            None => format!("<{D}parameter name=\"{name}\">{value}</{D}parameter>"),
        }
    }

    fn invoke(name: &str, params: &[String]) -> String {
        format!(
            "<{D}invoke name=\"{name}\">\n{}\n</{D}invoke>",
            params.join("\n")
        )
    }

    fn block(invokes: &[String], name: &str) -> String {
        format!("\n\n<{D}{name}>\n{}\n</{D}{name}>", invokes.join("\n"))
    }

    fn weather() -> String {
        invoke(
            "get_weather",
            &[
                param("city", "杭州", Some(true)),
                param("days", "3", Some(false)),
            ],
        )
    }

    /// A call without its block opens the calls, as vLLM's `INVOKE_PREFIX`
    /// does in content (expectations: vLLM's `DeepSeekV41Parser.parse`).
    #[tokio::test]
    async fn v41_as_vllm_reads_a_call_without_its_block() {
        let tools = typed_tools();
        let w = json!({"city": "杭州", "days": 3});
        let text = format!("Let me check.\n{}", weather());
        assert_v41_reads(
            &text,
            &tools,
            "Let me check.\n",
            &[("get_weather", w.clone())],
        )
        .await;
        assert_v41_reads(&weather(), &tools, "", &[("get_weather", w.clone())]).await;
        assert_v41_reads(
            &format!("\n\n{}", weather()),
            &tools,
            "",
            &[("get_weather", w)],
        )
        .await;
    }

    /// After a block vLLM keeps reading calls, in further blocks or bare, and
    /// drops all other text (expectations: vLLM's `DeepSeekV41Parser.parse`).
    #[tokio::test]
    async fn v41_as_vllm_reads_calls_after_a_block() {
        let tools = typed_tools();
        let w = ("get_weather", json!({"city": "杭州", "days": 3}));
        let city = |c: &str| invoke("get_weather", &[param("city", c, Some(true))]);
        let two_blocks = format!(
            "Hi.{}\nmiddle text\n{}\ntrailing",
            block(&[weather()], "calls"),
            block(&[city("Paris")], "calls")
        );
        let paris = ("get_weather", json!({"city": "Paris"}));
        assert_v41_reads(&two_blocks, &tools, "Hi.\n\n", &[w.clone(), paris]).await;
        let oslo = ("get_weather", json!({"city": "Oslo"}));
        let then_bare = format!(
            "Hi.{}\nmid\n{}\nafter",
            block(&[weather()], "calls"),
            city("Oslo")
        );
        assert_v41_reads(&then_bare, &tools, "Hi.\n\n", &[w.clone(), oslo.clone()]).await;
        let variant = format!("{}\nx\n{}", block(&[weather()], "tool_calls"), city("Oslo"));
        assert_v41_reads(&variant, &tools, "", &[w.clone(), oslo]).await;
        let between = format!(
            "<{D}calls>\n{}\nnoise\n{}\n</{D}calls>",
            weather(),
            city("Rome")
        );
        let rome = ("get_weather", json!({"city": "Rome"}));
        assert_v41_reads(&between, &tools, "", &[w.clone(), rome]).await;
        // A block's closer ends an open call; `<think>` after the calls is text.
        let closed_by_block = format!(
            "<{D}calls>\n<{D}invoke name=\"get_weather\">\n{}\n</{D}calls>",
            param("city", "A", Some(true))
        );
        let a = ("get_weather", json!({"city": "A"}));
        assert_v41_reads(&closed_by_block, &tools, "", &[a]).await;
        let think_after = format!("{}<think>r</think>after", block(&[weather()], "calls"));
        assert_v41_reads(&think_after, &tools, "", &[w]).await;
        // An empty block and the text after it: the content.
        let empty = format!("Hi <{D}calls>\n</{D}calls>\nafter");
        assert_v41_reads(&empty, &tools, "Hi ", &[]).await;
    }

    /// The values typed by the tool's schema, as vLLM's `_fix_arg_types`
    /// types them, and a lone undeclared wrapper unwrapped as its
    /// `_unwrap_wrapper_args` does (expectations: vLLM's
    /// `DeepSeekV41Parser.parse`).
    #[tokio::test]
    async fn v41_as_vllm_types_values_by_the_schema() {
        let tools = typed_tools();
        let one = |params: &[String]| block(&[invoke("get_weather", params)], "calls");
        let t = Some(true);
        let f = Some(false);
        let cases = [
            (one(&[param("days", "3", t)]), json!({"days": 3})),
            (
                one(&[param("city", "false", f), param("days", "12", f)]),
                json!({"city": "false", "days": 12}),
            ),
            (
                one(&[
                    param("temp", "3.0", t),
                    param("flag", "True", t),
                    param("opt", "null", t),
                    param("obj", "{\"a\": 1}", t),
                    param("arr", "[\"1\", 2]", f),
                    param("days", "1_000", t),
                    param("city", "5", f),
                ]),
                json!({"temp": 3, "flag": true, "opt": null, "obj": {"a": 1}, "arr": [1, 2], "days": 1000, "city": "5"}),
            ),
            (
                one(&[
                    param("days", "three", t),
                    param("temp", "inf", t),
                    param("flag", "yes", t),
                ]),
                json!({"days": "three", "temp": "inf", "flag": "yes"}),
            ),
            // An open untyped value that parses as JSON so far (`"Dune"`) and
            // then does not: streamed, it must not go out before its closer.
            (
                one(&[param("city", "\"Dune\" by Herbert", f)]),
                json!({"city": "\"Dune\" by Herbert"}),
            ),
            (
                one(&[param("arguments", "{\"city\": \"Oslo\"}", f)]),
                json!({"city": "Oslo"}),
            ),
            // A wrapper followed by another parameter is not unwrapped: nothing
            // of the unwrapped reading may have streamed.
            (
                one(&[
                    param("arguments", "{\"city\": \"Oslo\"}", t),
                    param("days", "3", f),
                ]),
                json!({"arguments": "{\"city\": \"Oslo\"}", "days": 3}),
            ),
            (
                one(&[param("arguments", "{\"city\": \"Oslo\"}", t)]),
                json!({"city": "Oslo"}),
            ),
        ];
        for (text, args) in cases {
            assert_v41_reads(&text, &tools, "", &[("get_weather", args)]).await;
        }
        let forms = block(
            &[invoke(
                "f",
                &[
                    param("a", " 2.50 ", t),
                    param("b", " 7 ", t),
                    param("c", "1.5", f),
                    param("d", "{\"x\": 1}", f),
                    param("e", "1e3", t),
                    param("g", "1e400", t),
                    param("h", "1", t),
                    param("i", "[1,", t),
                    param("j", "null", f),
                    param("k", "-0", t),
                    param("l", "5", t),
                    param("m", "NULL", t),
                    param("n", "2", t),
                    param("o", "+4", t),
                    param("p", "{\"q\": \"5\"}", f),
                    // Text read as an object is not typed further.
                    param("r", "{\"q\": \"5\"}", t),
                ],
            )],
            "calls",
        );
        let args = json!({
            "a": 2.5, "b": 7, "c": "1.5", "d": {"x": 1}, "e": 1000.0, "g": "1e400",
            "h": true, "i": "[1,", "j": "null", "k": 0, "l": 5, "m": null, "n": 2,
            "o": 4, "p": {"q": 5}, "r": {"q": "5"}
        });
        assert_v41_reads(&forms, &tools, "", &[("f", args)]).await;
        // Without the tool's schema the values stay as written.
        let untyped = one(&[param("days", "3", t), param("city", "false", f)]);
        let args = json!({"days": "3", "city": false});
        assert_v41_reads(&untyped, &[], "", &[("get_weather", args.clone())]).await;
        let unknown = block(&[invoke("nope", &[param("days", "3", t)])], "calls");
        assert_v41_reads(&unknown, &tools, "", &[("nope", json!({"days": "3"}))]).await;
    }
}
