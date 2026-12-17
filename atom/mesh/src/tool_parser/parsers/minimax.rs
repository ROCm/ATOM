//! MiniMax-M3 tool-call parser.
//!
//! Wire format (ATOM MiniMax M3) is preserved:
//! `]<]minimax[>[` namespace tokens interleaved with
//! `<tool_call><invoke name="...">` + `<param>value</param>` tags.
//!
//! Streaming/schema behavior is adapted from SMG `minimax_m2.rs` ideas only
//! (coercion, tool-name checks, reset/boundary handling).
//!
//! Parameters are elements named after the argument and may nest, as vLLM's
//! `vllm/parser/minimax_m3.py` reads them: only a namespaced `<` opens a tag; an
//! element holding child elements is an object, or an array when its schema says
//! so (the chat template renders list items as `<item>`); repeated names collect
//! into a list. As in vLLM, a streamed call's arguments come whole once its
//! `</invoke>` closes: converted values are not prefix-stable while elements
//! arrive (a repeated name turns a streamed scalar into a list).

use async_trait::async_trait;
use openai_protocol::common::Tool;
use regex::Regex;
use serde_json::{Map, Value};

use crate::tool_parser::{
    errors::{ParserError, ParserResult},
    parsers::helpers,
    traits::ToolParser,
    types::{FunctionCall, StreamingParseResult, ToolCall, ToolCallItem},
};

pub const MINIMAX_NS: &str = "]<]minimax[>[";
const INVOKE_START: &str = "]<]minimax[>[<invoke";
const ELEMENT_START: &str = "]<]minimax[>[<";
const ELEMENT_END_START: &str = "]<]minimax[>[</";

pub struct MiniMaxParser {
    invoke: Regex,
    /// Complete invoke only (streaming); incomplete trailing invoke is ignored.
    invoke_complete: Regex,
    invoke_name_attr: Regex,
    buffer: String,
    prev_tool_call_arr: Vec<Value>,
    current_tool_id: i32,
    streamed_args_for_tool: Vec<String>,
    current_function_name: String,
    /// The parameter schema of the call being streamed.
    current_schema: Option<Value>,
    in_tool_call: bool,
    function_name_sent: bool,
    tool_call_start_token: &'static str,
    tool_call_end_token: &'static str,
    invoke_end_token: &'static str,
}

impl MiniMaxParser {
    pub fn new() -> Self {
        let ns = regex::escape(MINIMAX_NS);
        Self {
            invoke: Regex::new(&format!(
                r#"(?s){ns}<invoke\s+name="([^"]+)"\s*>(.*?){ns}</invoke>|{ns}<invoke\s+name="([^"]+)"\s*>(.*)$"#
            ))
            .expect("valid MiniMax invoke pattern"),
            invoke_complete: Regex::new(&format!(
                r#"(?s){ns}<invoke\s+name="([^"]+)"\s*>(.*?){ns}</invoke>"#
            ))
            .expect("valid MiniMax complete invoke pattern"),
            invoke_name_attr: Regex::new(r#"name="([^"]+)""#)
                .expect("valid MiniMax invoke name attribute pattern"),
            buffer: String::new(),
            prev_tool_call_arr: Vec::new(),
            current_tool_id: -1,
            streamed_args_for_tool: Vec::new(),
            current_function_name: String::new(),
            current_schema: None,
            in_tool_call: false,
            function_name_sent: false,
            tool_call_start_token: "]<]minimax[>[<tool_call>",
            tool_call_end_token: "]<]minimax[>[</tool_call>",
            invoke_end_token: "]<]minimax[>[</invoke>",
        }
    }

    /// Infer a JSON value when no schema type is available.
    fn parse_value(text: &str) -> Value {
        let text = text.trim();
        match text {
            "true" | "True" => return Value::Bool(true),
            "false" | "False" => return Value::Bool(false),
            "null" | "None" => return Value::Null,
            _ => {}
        }
        if let Ok(num) = text.parse::<i64>() {
            return Value::Number(num.into());
        }
        if let Ok(num) = text.parse::<f64>() {
            if let Some(n) = serde_json::Number::from_f64(num) {
                return Value::Number(n);
            }
        }
        serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()))
    }

    /// `text` as the first of `types` it reads as, in vLLM's order (null,
    /// integer, number, boolean, object, array, string); inferred when none fits.
    /// Entities stay as written: M3's chat template renders values unescaped, and
    /// vLLM decodes none.
    fn coerce_parameter(text: &str, types: &[&str]) -> Value {
        let coerced = [
            "null", "integer", "number", "boolean", "object", "array", "string",
        ]
        .into_iter()
        .filter(|t| types.contains(t))
        .find_map(|t| match t {
            "null" => text
                .trim()
                .eq_ignore_ascii_case("null")
                .then_some(Value::Null),
            _ => helpers::coerce_by_schema_type(text, Some(t)),
        });
        coerced.unwrap_or_else(|| {
            if text.starts_with('{') || text.starts_with('[') {
                serde_json::from_str::<Value>(text).unwrap_or_else(|_| Self::parse_value(text))
            } else {
                Self::parse_value(text)
            }
        })
    }

    /// The complete parameter elements at the start of an `<invoke>` body,
    /// converted by the function's parameter schema.
    fn parse_parameters(params_text: &str, schema: Option<&Value>) -> Map<String, Value> {
        convert_object(&parse_elements(params_text), schema, true)
    }

    fn parse_calls(&self, text: &str, tools: &[Tool]) -> ParserResult<(String, Vec<ToolCall>)> {
        if !text.contains(MINIMAX_NS) {
            return Ok((text.to_string(), Vec::new()));
        }
        let tool_start = text.find(self.tool_call_start_token).unwrap_or(text.len());
        let content = text[..tool_start]
            .replace(MINIMAX_NS, "")
            .trim()
            .to_string();
        let mut calls = Vec::new();
        for invoke in self.invoke.captures_iter(text) {
            let name = invoke
                .get(1)
                .or_else(|| invoke.get(3))
                .map(|capture| capture.as_str().trim())
                .unwrap_or_default();
            if name.is_empty() {
                continue;
            }
            let body = invoke
                .get(2)
                .or_else(|| invoke.get(4))
                .map(|capture| capture.as_str())
                .unwrap_or_default();
            let args = Self::parse_parameters(body, function_schema(tools, name));
            calls.push(ToolCall {
                function: FunctionCall {
                    name: name.to_string(),
                    arguments: serde_json::to_string(&args)
                        .map_err(|error| ParserError::ParsingFailed(error.to_string()))?,
                },
            });
        }
        Ok((content, calls))
    }
}

/// The index of the `>` closing the first `<invoke …` opening tag in `text`.
fn invoke_open_end(text: &str) -> Option<usize> {
    let name_start = text.find(INVOKE_START)? + INVOKE_START.len();
    text[name_start..].find('>').map(|rel| name_start + rel)
}

/// The parameter schema of `name` among `tools`.
fn function_schema<'a>(tools: &'a [Tool], name: &str) -> Option<&'a Value> {
    tools
        .iter()
        .find(|tool| tool.function.name == name)
        .map(|tool| &tool.function.parameters)
}

/// Deepest element nesting read; a deeper parameter is dropped, as vLLM drops it.
const MAX_ELEMENT_DEPTH: usize = 128;
/// The field a mixed element's own text goes under, beside its children; `$` is
/// prepended while a child already has that name. vLLM's MiniMax-M3 tool parser
/// does the same (`MIXED_TEXT_FIELD` and `push_mixed_text_element` in
/// `rust/src/parser/src/tool/minimax_m3.rs`), so both routers return one shape.
const MIXED_TEXT_FIELD: &str = "$text";

/// An element's value: its text, or its `(name, value)` children in order.
#[derive(Debug, PartialEq)]
enum Element {
    Text(String),
    Children(Vec<(String, Element)>),
}

/// The complete elements at the start of `text`, up to the first one that is not
/// complete (still streaming, malformed, or not an element at all).
fn parse_elements(text: &str) -> Vec<(String, Element)> {
    let mut elements = Vec::new();
    let mut pos = 0;
    loop {
        pos = text.len() - text[pos..].trim_start().len();
        if !text[pos..].starts_with(ELEMENT_START) {
            return elements;
        }
        match parse_element(text, pos, 1) {
            Some((name, value, end)) => {
                elements.push((name, value));
                pos = end;
            }
            None => return elements,
        }
    }
}

/// The element whose namespaced tag starts at `pos` and the index past its closing
/// tag; None while unclosed or malformed. Only a namespaced `<` opens a tag, as in
/// vLLM: any other `<` is text, so nothing is parsed twice.
fn parse_element(text: &str, pos: usize, depth: usize) -> Option<(String, Element, usize)> {
    if depth > MAX_ELEMENT_DEPTH {
        return None;
    }
    let name_start = pos + ELEMENT_START.len();
    let name_len = text.get(name_start..)?.find('>').filter(|&len| len > 0)?;
    let name = &text[name_start..name_start + name_len];
    if name.starts_with('/') || name.trim().is_empty() {
        return None;
    }
    let close = format!("{ELEMENT_END_START}{name}>");
    let mut pos = name_start + name_len + 1;
    let mut own_text = String::new();
    let mut children = Vec::new();
    loop {
        let marker = pos + text[pos..].find(MINIMAX_NS)?;
        own_text.push_str(&text[pos..marker]);
        if text[marker..].starts_with(&close) {
            pos = marker + close.len();
            break;
        }
        if !text[marker..].starts_with(ELEMENT_START) {
            return None;
        }
        let (child, value, end) = parse_element(text, marker, depth + 1)?;
        children.push((child, value));
        pos = end;
    }
    let value = if children.is_empty() {
        Element::Text(own_text)
    } else {
        if !own_text.trim().is_empty() {
            let mut field = MIXED_TEXT_FIELD.to_string();
            while children.iter().any(|(child, _)| *child == field) {
                field.insert(0, '$');
            }
            children.push((field, Element::Text(own_text)));
        }
        Element::Children(children)
    };
    Some((name.to_string(), value, pos))
}

/// The first `array` or `object` alternative of `schema`.
fn container_schema(schema: &Value) -> Option<(&'static str, &Value)> {
    let types = schema.get("type");
    for kind in ["array", "object"] {
        let declared = match types {
            Some(Value::String(t)) => t == kind,
            Some(Value::Array(ts)) => ts.iter().any(|t| t == kind),
            _ => false,
        };
        if declared {
            return Some((kind, schema));
        }
    }
    if types.is_none() {
        if schema.get("items").is_some() {
            return Some(("array", schema));
        }
        if schema.get("properties").is_some() || schema.get("additionalProperties").is_some() {
            return Some(("object", schema));
        }
    }
    ["anyOf", "oneOf"]
        .iter()
        .filter_map(|field| schema.get(*field)?.as_array())
        .flatten()
        .find_map(container_schema)
}

/// The JSON types `schema` admits, as vLLM's `extract_types_from_schema` reads
/// them: its `type`, its `enum` values' and its `anyOf`/`oneOf`/`allOf`
/// alternatives'; `string` when none.
fn schema_types(schema: &Value) -> Vec<&str> {
    fn collect<'a>(schema: &'a Value, types: &mut Vec<&'a str>) {
        match schema.get("type") {
            Some(Value::String(t)) => types.push(t.as_str()),
            Some(Value::Array(ts)) => types.extend(ts.iter().filter_map(Value::as_str)),
            _ => {}
        }
        if let Some(Value::Array(values)) = schema.get("enum") {
            types.extend(values.iter().map(|value| match value {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(n) if n.is_f64() => "number",
                Value::Number(_) => "integer",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            }));
        }
        for field in ["anyOf", "oneOf", "allOf"] {
            if let Some(Value::Array(choices)) = schema.get(field) {
                choices.iter().for_each(|choice| collect(choice, types));
            }
        }
    }
    let mut types = Vec::new();
    collect(schema, &mut types);
    if types.is_empty() {
        types.push("string");
    }
    types
}

/// `value` by `schema`; a leaf with no schema is inferred at the `top_level`, and
/// kept as written below it, as vLLM keeps it.
fn convert_element(value: &Element, schema: Option<&Value>, top_level: bool) -> Value {
    let container = schema.and_then(container_schema);
    match value {
        Element::Text(text) => {
            let Some(schema) = schema else {
                return match top_level {
                    true => MiniMaxParser::coerce_parameter(text, &[]),
                    false => Value::String(text.clone()),
                };
            };
            let types = schema_types(schema);
            if let Some((kind, _)) = container {
                // The template renders an empty list or dict as an empty element.
                if !types.contains(&"string") && text.trim().is_empty() {
                    return if kind == "array" {
                        Value::Array(Vec::new())
                    } else {
                        Value::Object(Map::new())
                    };
                }
            }
            MiniMaxParser::coerce_parameter(text, &types)
        }
        Element::Children(children) => match container {
            Some(("array", schema)) => Value::Array(
                children
                    .iter()
                    .map(|(_, child)| convert_element(child, schema.get("items"), false))
                    .collect(),
            ),
            _ => Value::Object(convert_object(children, container.map(|(_, s)| s), false)),
        },
    }
}

/// Named elements as an object by `schema`'s properties; repeated names collect
/// into a list.
fn convert_object(
    elements: &[(String, Element)],
    schema: Option<&Value>,
    top_level: bool,
) -> Map<String, Value> {
    let properties = schema.and_then(|s| s.get("properties"));
    let additional = schema.and_then(|s| s.get("additionalProperties"));
    let mut result = Map::new();
    let mut repeated = std::collections::HashSet::new();
    for (name, element) in elements {
        let property = properties.and_then(|p| p.get(name)).or(additional);
        let converted = convert_element(element, property, top_level);
        match result.get_mut(name) {
            None => {
                result.insert(name.clone(), converted);
            }
            Some(Value::Array(items)) if repeated.contains(name) => items.push(converted),
            Some(first) => {
                *first = Value::Array(vec![first.take(), converted]);
                repeated.insert(name.clone());
            }
        }
    }
    result
}

impl Default for MiniMaxParser {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ToolParser for MiniMaxParser {
    async fn parse_complete(&self, output: &str) -> ParserResult<(String, Vec<ToolCall>)> {
        self.parse_calls(output, &[])
    }

    async fn parse_complete_with_tools(
        &self,
        output: &str,
        tools: &[Tool],
    ) -> ParserResult<(String, Vec<ToolCall>)> {
        self.parse_calls(output, tools)
    }

    async fn parse_incremental(
        &mut self,
        chunk: &str,
        tools: &[Tool],
    ) -> ParserResult<StreamingParseResult> {
        self.buffer.push_str(chunk);

        let mut normal_text = String::new();
        let mut calls = Vec::new();
        let tool_indices = helpers::get_tool_indices(tools);

        loop {
            if !self.in_tool_call {
                let Some(start) = self.buffer.find(self.tool_call_start_token) else {
                    // Hold back a trailing partial `<tool_call>` opener.
                    let hold =
                        helpers::ends_with_partial_token(&self.buffer, self.tool_call_start_token)
                            .unwrap_or(0);
                    let end = self.buffer.len() - hold;
                    normal_text.push_str(&self.buffer[..end]);
                    self.buffer.drain(..end);
                    break;
                };
                normal_text.push_str(&self.buffer[..start]);
                self.buffer
                    .drain(..start + self.tool_call_start_token.len());
                self.in_tool_call = true;
                self.function_name_sent = false;
                self.current_function_name.clear();
                continue;
            }

            // Inside a `<tool_call>` wrapper.
            if !self.function_name_sent {
                if let Some(end_pos) = self.buffer.find(self.tool_call_end_token) {
                    let next_invoke = self.buffer.find(INVOKE_START);
                    if next_invoke.is_none_or(|i| end_pos < i) {
                        self.buffer
                            .drain(..end_pos + self.tool_call_end_token.len());
                        self.in_tool_call = false;
                        self.current_function_name.clear();
                        continue;
                    }
                }

                // Prefer a complete invoke match so we do not treat a partial
                // opening tag as done; fall back to name-attr scan only when
                // the opening `>` of `<invoke …>` is already present.
                let open_end = invoke_open_end(&self.buffer);
                let function_name =
                    if let Some(captures) = self.invoke_complete.captures(&self.buffer) {
                        captures
                            .get(1)
                            .map_or("", |m| m.as_str())
                            .trim()
                            .to_string()
                    } else if let Some(open_end) = open_end {
                        let open = &self.buffer[..=open_end];
                        self.invoke_name_attr
                            .captures(open)
                            .and_then(|c| c.get(1).map(|m| m.as_str().trim().to_string()))
                            .unwrap_or_default()
                    } else {
                        String::new()
                    };

                if function_name.is_empty() {
                    break;
                }

                // Tool-name validation when a tool list is provided.
                if !tools.is_empty() && !tool_indices.contains_key(&function_name) {
                    if let Some(invoke_end) = self.buffer.find(self.invoke_end_token) {
                        self.buffer
                            .drain(..invoke_end + self.invoke_end_token.len());
                        self.current_function_name.clear();
                        continue;
                    }
                    break;
                }

                self.current_function_name.clone_from(&function_name);
                self.function_name_sent = true;
                self.current_schema = function_schema(tools, &function_name).cloned();

                if self.current_tool_id == -1 {
                    self.current_tool_id = 0;
                }
                helpers::ensure_capacity(
                    self.current_tool_id,
                    &mut self.prev_tool_call_arr,
                    &mut self.streamed_args_for_tool,
                );

                calls.push(ToolCallItem {
                    tool_index: self.current_tool_id as usize,
                    name: Some(function_name),
                    parameters: String::new(),
                });

                if let Some(open_end) = open_end {
                    // Advance past the opening `<invoke …>` only.
                    self.buffer.drain(..=open_end);
                }
                continue;
            }

            // The arguments, whole once the invoke closes.
            let Some(invoke_end) = self.buffer.find(self.invoke_end_token) else {
                break;
            };
            let schema = self.current_schema.as_ref();
            let args = Value::Object(Self::parse_parameters(&self.buffer[..invoke_end], schema));
            let tool_id = self.current_tool_id as usize;
            let args_json = args.to_string();
            calls.push(ToolCallItem {
                tool_index: tool_id,
                name: None,
                parameters: args_json.clone(),
            });
            self.streamed_args_for_tool[tool_id] = args_json;
            self.prev_tool_call_arr[tool_id] = serde_json::json!({
                "name": self.current_function_name,
                "arguments": args,
            });
            self.buffer
                .drain(..invoke_end + self.invoke_end_token.len());
            self.function_name_sent = false;
            self.current_function_name.clear();
            self.current_tool_id += 1;
        }

        Ok(StreamingParseResult {
            normal_text: normal_text.replace(MINIMAX_NS, ""),
            calls,
        })
    }

    fn has_tool_markers(&self, text: &str) -> bool {
        text.contains(MINIMAX_NS)
    }

    fn get_unstreamed_tool_args(&self) -> Option<Vec<ToolCallItem>> {
        // A stream cut before `</invoke>`: the parameters that closed, as
        // `parse_complete` reads the same text.
        if self.function_name_sent && self.current_tool_id >= 0 {
            let args = Self::parse_parameters(&self.buffer, self.current_schema.as_ref());
            return Some(vec![ToolCallItem {
                tool_index: self.current_tool_id as usize,
                name: None,
                parameters: Value::Object(args).to_string(),
            }]);
        }
        helpers::get_unstreamed_args(&self.prev_tool_call_arr, &self.streamed_args_for_tool)
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.prev_tool_call_arr.clear();
        self.current_tool_id = -1;
        self.streamed_args_for_tool.clear();
        self.current_function_name.clear();
        self.current_schema = None;
        self.in_tool_call = false;
        self.function_name_sent = false;
    }
}

#[cfg(test)]
mod tests {
    use super::{
        parse_elements, MiniMaxParser, ELEMENT_END_START, ELEMENT_START, MAX_ELEMENT_DEPTH,
        MINIMAX_NS,
    };
    use crate::tool_parser::traits::ToolParser;
    use openai_protocol::common::{Function, Tool};
    use serde_json::json;

    fn m3(parts: &[&str]) -> String {
        parts.join(MINIMAX_NS)
    }

    fn weather_tools() -> Vec<Tool> {
        vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "weather".to_string(),
                description: None,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    }
                }),
                strict: None,
            },
        }]
    }

    #[tokio::test]
    async fn parses_minimax_m3_namespace_format() {
        let parser = MiniMaxParser::new();
        let output = format!(
            "answer{ns}<tool_call>{ns}<invoke name=\"weather\">{ns}<city>Paris{ns}</city>{ns}</invoke>{ns}</tool_call>",
            ns = MINIMAX_NS
        );
        let (content, calls) = parser.parse_complete(&output).await.unwrap();

        assert_eq!(content, "answer");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "weather");
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
    }

    #[tokio::test]
    async fn schema_keeps_numeric_looking_string() {
        let parser = MiniMaxParser::new();
        let tools = weather_tools();
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="weather">"#,
            "<city>42",
            "</city>",
            "</invoke>",
            "</tool_call>",
        ]);
        let (_content, calls) = parser
            .parse_complete_with_tools(&output, &tools)
            .await
            .unwrap();
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["city"], json!("42"));
    }

    #[tokio::test]
    async fn schema_coerces_integer_parameter() {
        let parser = MiniMaxParser::new();
        let tools = weather_tools();
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="weather">"#,
            "<days>3",
            "</days>",
            "</invoke>",
            "</tool_call>",
        ]);
        let (_content, calls) = parser
            .parse_complete_with_tools(&output, &tools)
            .await
            .unwrap();
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["days"], json!(3));
    }

    #[tokio::test]
    async fn without_schema_infers_number() {
        let parser = MiniMaxParser::new();
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="weather">"#,
            "<days>3",
            "</days>",
            "</invoke>",
            "</tool_call>",
        ]);
        let (_content, calls) = parser.parse_complete(&output).await.unwrap();
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args["days"], json!(3));
    }

    #[tokio::test]
    async fn streaming_emits_name_then_arguments_at_invoke_end() {
        let mut parser = MiniMaxParser::new();
        let tools = weather_tools();
        let chunks = [
            format!("pre{MINIMAX_NS}"),
            "<tool_call>".to_string(),
            format!(r#"{MINIMAX_NS}<invoke name="weather">"#),
            format!("{MINIMAX_NS}<city>Paris{MINIMAX_NS}</city>"),
            format!("{MINIMAX_NS}<days>2{MINIMAX_NS}</days>"),
            format!("{MINIMAX_NS}</invoke>{MINIMAX_NS}</tool_call>"),
        ];

        let mut normal = String::new();
        let mut names = Vec::new();
        let mut args_json = String::new();
        for chunk in &chunks {
            let result = parser.parse_incremental(chunk, &tools).await.unwrap();
            normal.push_str(&result.normal_text);
            for call in result.calls {
                if let Some(name) = call.name {
                    names.push(name);
                } else {
                    args_json.push_str(&call.parameters);
                }
            }
        }

        assert_eq!(normal, "pre");
        assert_eq!(names, vec!["weather"]);
        let args: serde_json::Value = serde_json::from_str(&args_json).unwrap();
        assert_eq!(args["city"], json!("Paris"));
        assert_eq!(args["days"], json!(2));
    }

    #[tokio::test]
    async fn streaming_skips_unknown_tool_name() {
        let mut parser = MiniMaxParser::new();
        let tools = weather_tools();
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="not_a_tool">"#,
            "<city>X",
            "</city>",
            "</invoke>",
            r#"<invoke name="weather">"#,
            "<city>Paris",
            "</city>",
            "</invoke>",
            "</tool_call>",
        ]);
        let result = parser.parse_incremental(&output, &tools).await.unwrap();
        let names: Vec<_> = result
            .calls
            .iter()
            .filter_map(|c| c.name.as_deref())
            .collect();
        assert_eq!(names, vec!["weather"]);
    }

    #[tokio::test]
    async fn reset_clears_streaming_state() {
        let mut parser = MiniMaxParser::new();
        let tools = weather_tools();
        let _ = parser
            .parse_incremental(&format!("{MINIMAX_NS}<tool_call>"), &tools)
            .await
            .unwrap();
        assert!(parser.in_tool_call);
        parser.reset();
        assert!(!parser.in_tool_call);
        assert!(parser.buffer.is_empty());
        assert_eq!(parser.current_tool_id, -1);
        assert!(parser.prev_tool_call_arr.is_empty());
        assert!(parser.streamed_args_for_tool.is_empty());
    }

    #[tokio::test]
    async fn holds_partial_namespace_token_at_boundary() {
        let mut parser = MiniMaxParser::new();
        let first = parser
            .parse_incremental("hello ]<]minim", &[])
            .await
            .unwrap();
        assert_eq!(first.normal_text, "hello ");
        assert_eq!(parser.buffer, "]<]minim");

        // Complete the partial NS, then open/close an empty tool_call wrapper.
        let second = parser
            .parse_incremental(&format!("ax[>[<tool_call>{MINIMAX_NS}</tool_call>"), &[])
            .await
            .unwrap();
        assert!(second.calls.is_empty());
        assert!(!parser.in_tool_call);
    }

    #[tokio::test]
    async fn parallel_invokes_in_one_tool_call() {
        let parser = MiniMaxParser::new();
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="weather">"#,
            "<city>Paris",
            "</city>",
            "</invoke>",
            r#"<invoke name="weather">"#,
            "<city>London",
            "</city>",
            "</invoke>",
            "</tool_call>",
        ]);
        let (_content, calls) = parser.parse_complete(&output).await.unwrap();
        assert_eq!(calls.len(), 2);
        assert!(calls[0].function.arguments.contains("Paris"));
        assert!(calls[1].function.arguments.contains("London"));
    }

    fn order_tools() -> Vec<Tool> {
        vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "create_order".to_string(),
                description: None,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "user_id": {"type": "integer"},
                        "items": {"type": "array", "items": {
                            "type": "object",
                            "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}}
                        }},
                        "address": {"type": "object", "properties": {"zip": {"type": "string"}}},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "note": {"type": "string"}
                    }
                }),
                strict: None,
            },
        }]
    }

    /// The example of vLLM's `vllm/parser/minimax_m3.py`, with an object, an empty
    /// list and text holding `<`.
    fn order_output() -> String {
        m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="create_order">"#,
            "<user_id>42",
            "</user_id>",
            "<items>",
            "<item>",
            "<sku>book-001",
            "</sku>",
            "<qty>2",
            "</qty>",
            "</item>",
            "<item>",
            "<sku>pen",
            "</sku>",
            "</item>",
            "</items>",
            "<address>",
            "<zip>02139",
            "</zip>",
            "</address>",
            "<tags>",
            "</tags>",
            "<note>use Vec<String> & a < b",
            "</note>",
            "</invoke>",
            "</tool_call>",
        ])
    }

    #[tokio::test]
    async fn nested_parameters_follow_the_schema() {
        let parser = MiniMaxParser::new();
        let (_content, calls) = parser
            .parse_complete_with_tools(&order_output(), &order_tools())
            .await
            .unwrap();
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(
            args,
            json!({
                "user_id": 42,
                "items": [{"sku": "book-001", "qty": 2}, {"sku": "pen"}],
                "address": {"zip": "02139"},
                "tags": [],
                "note": "use Vec<String> & a < b"
            })
        );
    }

    #[tokio::test]
    async fn repeated_elements_without_schema_collect_into_a_list() {
        let parser = MiniMaxParser::new();
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="f">"#,
            "<paths>",
            "<path>a",
            "</path>",
            "<path>b",
            "</path>",
            "</paths>",
            "</invoke>",
            "</tool_call>",
        ]);
        let (_content, calls) = parser.parse_complete(&output).await.unwrap();
        let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args, json!({"paths": {"path": ["a", "b"]}}));
    }

    /// `output` fed `step` bytes at a time: its normal text and its calls' joined
    /// arguments.
    async fn streamed(output: &str, tools: &[Tool], step: usize) -> (String, String) {
        let mut parser = MiniMaxParser::new();
        let (mut normal, mut args_json) = (String::new(), String::new());
        let mut start = 0;
        while start < output.len() {
            let mut end = (start + step).min(output.len());
            while !output.is_char_boundary(end) {
                end += 1;
            }
            let result = parser
                .parse_incremental(&output[start..end], tools)
                .await
                .unwrap();
            normal.push_str(&result.normal_text);
            for call in result.calls {
                if call.name.is_none() {
                    args_json.push_str(&call.parameters);
                }
            }
            start = end;
        }
        (normal, args_json)
    }

    /// The arguments of `output`'s first call, parsed whole.
    async fn complete_args(output: &str, tools: &[Tool]) -> serde_json::Value {
        let (_content, calls) = MiniMaxParser::new()
            .parse_complete_with_tools(output, tools)
            .await
            .unwrap();
        serde_json::from_str(&calls[0].function.arguments).unwrap()
    }

    #[tokio::test]
    async fn streaming_emits_a_nested_parameter_once_it_closes() {
        let tools = order_tools();
        let output = order_output();
        let complete = complete_args(&output, &tools).await;
        // Every split of tags and namespace tokens.
        for step in 1..=7 {
            let (normal, args_json) = streamed(&output, &tools, step).await;
            assert_eq!(normal, "", "step {step}");
            let streamed: serde_json::Value = serde_json::from_str(&args_json).unwrap();
            assert_eq!(streamed, complete, "step {step}");
        }
    }

    /// The streamed arguments close when the last parameter is an object.
    #[tokio::test]
    async fn streaming_closes_arguments_ending_on_an_object() {
        let tools = order_tools();
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="create_order">"#,
            "<address>",
            "<zip>02139",
            "</zip>",
            "</address>",
            "</invoke>",
            "</tool_call>",
        ]);
        let (_normal, args_json) = streamed(&output, &tools, 5).await;
        let streamed: serde_json::Value = serde_json::from_str(&args_json).unwrap();
        assert_eq!(streamed, json!({"address": {"zip": "02139"}}));
    }

    /// A parameter name repeated at the top level streams as unary reads it: a list.
    #[tokio::test]
    async fn streaming_a_repeated_parameter_name_gives_its_list() {
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="f">"#,
            "<path>a",
            "</path>",
            "<path>b",
            "</path>",
            "</invoke>",
            "</tool_call>",
        ]);
        let (_normal, args_json) = streamed(&output, &[], 5).await;
        let streamed: serde_json::Value = serde_json::from_str(&args_json).unwrap();
        assert_eq!(streamed, json!({"path": ["a", "b"]}));
        assert_eq!(complete_args(&output, &[]).await, streamed);
    }

    /// Only namespaced tags are elements: unclosed markup in a string is text, read in
    /// linear time.
    #[tokio::test]
    async fn unclosed_markup_in_a_string_parameter_is_read_fast() {
        let note = format!("{}x", "<br>".repeat(40));
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="create_order">"#,
            &format!("<note>{note}"),
            "</note>",
            "</invoke>",
            "</tool_call>",
        ]);
        let started = std::time::Instant::now();
        let args = complete_args(&output, &order_tools()).await;
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        assert_eq!(args, json!({ "note": note }));
    }

    #[tokio::test]
    async fn html_in_a_string_parameter_stays_text() {
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="create_order">"#,
            "<note><b>bold</b> text",
            "</note>",
            "</invoke>",
            "</tool_call>",
        ]);
        let args = complete_args(&output, &order_tools()).await;
        assert_eq!(args, json!({"note": "<b>bold</b> text"}));
    }

    /// An entity stays as written, top-level and nested: M3 renders values unescaped.
    #[tokio::test]
    async fn an_entity_in_a_value_stays_as_written() {
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="create_order">"#,
            "<note>a &amp;&amp; b &lt;p&gt;",
            "</note>",
            "<address>",
            "<zip>&quot;x&quot;",
            "</zip>",
            "</address>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(
            complete_args(&output, &order_tools()).await,
            json!({"note": "a &amp;&amp; b &lt;p&gt;", "address": {"zip": "&quot;x&quot;"}})
        );
    }

    /// A stream cut before `</invoke>` flushes the parameters that closed, as
    /// `parse_complete` reads the same text.
    #[tokio::test]
    async fn a_stream_cut_mid_invoke_flushes_its_closed_parameters() {
        let tools = order_tools();
        let output = order_output();
        let cut = &output[..output.find("<sku>pen").unwrap()];
        let mut parser = MiniMaxParser::new();
        let result = parser.parse_incremental(cut, &tools).await.unwrap();
        assert!(result.calls.iter().all(|call| call.parameters.is_empty()));
        let flushed = parser.get_unstreamed_tool_args().unwrap();
        let args: serde_json::Value = serde_json::from_str(&flushed[0].parameters).unwrap();
        assert_eq!(args, json!({"user_id": 42}));
        assert_eq!(complete_args(cut, &tools).await, args);
        // Once the invoke closes there is nothing left to flush.
        let mut parser = MiniMaxParser::new();
        parser.parse_incremental(&output, &tools).await.unwrap();
        assert!(parser.get_unstreamed_tool_args().is_none());
    }

    /// Types come from `anyOf`/`oneOf`/`allOf` too, as vLLM's
    /// `extract_types_from_schema` reads them.
    #[tokio::test]
    async fn an_optional_string_keeps_its_leading_zero() {
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "f".to_string(),
                description: None,
                parameters: json!({"type": "object", "properties": {
                    "zip": {"anyOf": [{"type": "string"}, {"type": "null"}]}
                }}),
                strict: None,
            },
        }];
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="f">"#,
            "<zip>02139",
            "</zip>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(
            complete_args(&output, &tools).await,
            json!({"zip": "02139"})
        );
    }

    fn one_tool(parameters: serde_json::Value) -> Vec<Tool> {
        vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "f".to_string(),
                description: None,
                parameters,
                strict: None,
            },
        }]
    }

    /// An `Optional[list]` schema (`anyOf` [array, null]) reads its `<item>`s as a
    /// list, typed by the array alternative's `items`.
    #[tokio::test]
    async fn an_optional_list_reads_its_items_by_the_array_alternative() {
        let tools = one_tool(json!({"type": "object", "properties": {
            "ids": {"anyOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "null"}]}
        }}));
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="f">"#,
            "<ids>",
            "<item>1",
            "</item>",
            "<item>2",
            "</item>",
            "</ids>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(complete_args(&output, &tools).await, json!({"ids": [1, 2]}));
    }

    /// A `type` array (OpenAI strict mode's optional field) reads a list by its
    /// `array` member and a leaf by its first type that parses.
    #[tokio::test]
    async fn a_type_array_reads_an_optional_list_and_an_optional_integer() {
        let tools = one_tool(json!({"type": "object", "properties": {
            "ids": {"type": ["array", "null"], "items": {"type": "integer"}},
            "count": {"type": ["integer", "null"]}
        }}));
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="f">"#,
            "<ids>",
            "<item>1",
            "</item>",
            "<item>2",
            "</item>",
            "</ids>",
            "<count>5",
            "</count>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(
            complete_args(&output, &tools).await,
            json!({"ids": [1, 2], "count": 5})
        );
    }

    /// A schema without `type` is a list by its `items` and an object by its
    /// `properties`.
    #[tokio::test]
    async fn a_schema_without_type_is_a_container_by_items_or_properties() {
        let tools = one_tool(json!({"type": "object", "properties": {
            "ids": {"items": {"type": "integer"}},
            "point": {"properties": {"x": {"type": "integer"}}}
        }}));
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="f">"#,
            "<ids>",
            "<item>1",
            "</item>",
            "<item>2",
            "</item>",
            "</ids>",
            "<point>",
            "<x>3",
            "</x>",
            "</point>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(
            complete_args(&output, &tools).await,
            json!({"ids": [1, 2], "point": {"x": 3}})
        );
    }

    /// An `enum` of integers types its value, as vLLM's `extract_types_from_schema`.
    #[tokio::test]
    async fn an_enum_of_integers_reads_an_integer() {
        let tools = one_tool(json!({"type": "object", "properties": {
            "level": {"enum": [1, 2, 3]}
        }}));
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="f">"#,
            "<level>2",
            "</level>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(complete_args(&output, &tools).await, json!({"level": 2}));
    }

    /// Names an object's `properties` do not list are typed by its
    /// `additionalProperties` schema.
    #[tokio::test]
    async fn undeclared_names_take_the_additional_properties_schema() {
        let tools = one_tool(json!({"type": "object", "properties": {
            "limits": {"type": "object", "additionalProperties": {"type": "integer"}}
        }}));
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="f">"#,
            "<limits>",
            "<cpu>4",
            "</cpu>",
            "<mem>16",
            "</mem>",
            "</limits>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(
            complete_args(&output, &tools).await,
            json!({"limits": {"cpu": 4, "mem": 16}})
        );
    }

    /// A schema with `additionalProperties` and no `type` is an object too.
    #[tokio::test]
    async fn a_schema_with_only_additional_properties_is_an_object() {
        let tools = one_tool(json!({"type": "object", "properties": {
            "limits": {"additionalProperties": {"type": "integer"}}
        }}));
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="f">"#,
            "<limits>",
            "<cpu>4",
            "</cpu>",
            "<mem>16",
            "</mem>",
            "</limits>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(
            complete_args(&output, &tools).await,
            json!({"limits": {"cpu": 4, "mem": 16}})
        );
    }

    #[tokio::test]
    async fn a_nested_leaf_without_schema_stays_text() {
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="f">"#,
            "<range>",
            "<lo>3",
            "</lo>",
            "</range>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(
            complete_args(&output, &[]).await,
            json!({"range": {"lo": "3"}})
        );
    }

    /// A tool call MiniMax-M3.1-Flash generated, captured raw from `/v1/completions`
    /// (no server-side parser): every tag carries the namespace token, and nested
    /// list items arrive as repeated `<item>` elements.
    #[tokio::test]
    async fn a_captured_m3_tool_call_with_nested_lists_parses_by_schema() {
        let output = r#"]<]minimax[>[<tool_call>
]<]minimax[>[<invoke name="create_tasks">]<]minimax[>[<project>atlas]<]minimax[>[</project>]<]minimax[>[<tasks>]<]minimax[>[<item>]<]minimax[>[<title>fix login]<]minimax[>[</title>]<]minimax[>[<priority>1]<]minimax[>[</priority>]<]minimax[>[<tags>]<]minimax[>[<item>auth]<]minimax[>[</item>]<]minimax[>[<item>bug]<]minimax[>[</item>]<]minimax[>[</tags>]<]minimax[>[</item>]<]minimax[>[<item>]<]minimax[>[<title>write docs]<]minimax[>[</title>]<]minimax[>[<priority>3]<]minimax[>[</priority>]<]minimax[>[<tags>]<]minimax[>[<item>docs]<]minimax[>[</item>]<]minimax[>[</tags>]<]minimax[>[</item>]<]minimax[>[</tasks>]<]minimax[>[</invoke>
]<]minimax[>[</tool_call>"#;
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "create_tasks".to_string(),
                description: None,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "project": {"type": "string"},
                        "tasks": {"type": "array", "items": {"type": "object", "properties": {
                            "title": {"type": "string"},
                            "priority": {"type": "integer"},
                            "tags": {"type": "array", "items": {"type": "string"}}
                        }}}
                    }
                }),
                strict: None,
            },
        }];
        assert_eq!(
            complete_args(output, &tools).await,
            json!({"project": "atlas", "tasks": [
                {"title": "fix login", "priority": 1, "tags": ["auth", "bug"]},
                {"title": "write docs", "priority": 3, "tags": ["docs"]}
            ]})
        );
    }

    /// An element holding both text and children keeps its text under `$text`,
    /// as vLLM's `minimax_m3_mixed_content_is_preserved_as_text_field`.
    #[tokio::test]
    async fn mixed_content_keeps_its_text_under_a_reserved_field() {
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="convert">"#,
            "<payload>text before ",
            "<child>value",
            "</child> text after",
            "</payload>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(
            complete_args(&output, &[]).await,
            json!({"payload": {"child": "value", "$text": "text before  text after"}})
        );
    }

    /// A child named `$text` pushes the mixed text to `$$text`, as vLLM's
    /// `minimax_m3_mixed_text_field_avoids_child_name_collision`.
    #[tokio::test]
    async fn mixed_text_field_avoids_a_child_of_the_same_name() {
        let output = m3(&[
            "",
            "<tool_call>",
            r#"<invoke name="convert">"#,
            "<payload>text",
            "<$text>child text",
            "</$text>",
            "<child>value",
            "</child>",
            "</payload>",
            "</invoke>",
            "</tool_call>",
        ]);
        assert_eq!(
            complete_args(&output, &[]).await,
            json!({"payload": {"$text": "child text", "$$text": "text", "child": "value"}})
        );
    }

    /// `depth` well-formed nested `<a>` elements around `x`.
    fn nested_elements(depth: usize) -> String {
        let open = format!("{ELEMENT_START}a>");
        let close = format!("{ELEMENT_END_START}a>");
        format!("{}x{}", open.repeat(depth), close.repeat(depth))
    }

    /// Elements nest down to `MAX_ELEMENT_DEPTH`; one level more is dropped, as
    /// vLLM drops it, instead of recursing once more per level.
    #[test]
    fn nesting_is_read_to_the_depth_limit_and_dropped_past_it() {
        assert_eq!(parse_elements(&nested_elements(MAX_ELEMENT_DEPTH)).len(), 1);
        assert!(parse_elements(&nested_elements(MAX_ELEMENT_DEPTH + 1)).is_empty());
    }

    /// A parameter nested past the depth limit is dropped; the call keeps the rest.
    #[tokio::test]
    async fn a_too_deep_parameter_is_dropped() {
        let output = format!(
            "{}{}",
            m3(&[
                "",
                "<tool_call>",
                r#"<invoke name="f">"#,
                "<city>Paris",
                "</city>"
            ]),
            m3(&[
                &nested_elements(MAX_ELEMENT_DEPTH + 2),
                "</invoke>",
                "</tool_call>",
            ])
        );
        assert_eq!(complete_args(&output, &[]).await, json!({"city": "Paris"}));
    }

    #[test]
    fn has_markers_requires_m3_namespace() {
        let parser = MiniMaxParser::new();
        assert!(!parser.has_tool_markers("<tool_call></tool_call>"));
        assert!(parser.has_tool_markers(&format!("{MINIMAX_NS}<tool_call>")));
    }
}
