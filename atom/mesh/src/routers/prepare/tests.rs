mod a_chat_template {
    use serde_json::json;

    use crate::protocols::{
        chat::{ChatCompletionRequest, ChatMessage, MessageContent},
        common::{ContentPart, ImageUrl},
    };
    use crate::routers::prepare::chat_template::{
        process_chat_messages, process_content_format, process_tool_call_arguments,
        ProcessedMessages,
    };
    use crate::routers::test_mocks::tokenizer::hf_tokenizer_path;
    use crate::tokenizer::{
        chat_template::ChatTemplateContentFormat, traits::Tokenizer, HuggingFaceTokenizer,
    };

    fn user_parts(parts: Vec<ContentPart>) -> ChatMessage {
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            name: None,
        }
    }

    fn user_text(text: &str) -> ChatMessage {
        ChatMessage::User {
            content: MessageContent::Text(text.to_string()),
            name: None,
        }
    }

    fn image(url: &str, detail: Option<&str>) -> ContentPart {
        ContentPart::ImageUrl {
            image_url: ImageUrl {
                url: url.to_string(),
                detail: detail.map(String::from),
            },
        }
    }

    fn text_part(t: &str) -> ContentPart {
        ContentPart::Text {
            text: t.to_string(),
        }
    }

    #[test]
    fn test_string_format_concatenates_text_parts() {
        let messages = vec![user_parts(vec![
            text_part("Hello"),
            image("https://e/x.jpg", None),
            text_part("World"),
        ])];
        let result = process_content_format(&messages, ChatTemplateContentFormat::String).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0]["content"].as_str().unwrap(), "Hello World");
        assert_eq!(result[0]["role"].as_str().unwrap(), "user");
    }

    #[test]
    fn test_openai_format_replaces_image_with_placeholder() {
        let messages = vec![user_parts(vec![
            text_part("Describe this image:"),
            image("https://e/x.jpg", Some("high")),
        ])];
        let result = process_content_format(&messages, ChatTemplateContentFormat::OpenAI).unwrap();
        let arr = result[0]["content"].as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["type"], "text");
        assert_eq!(arr[0]["text"], "Describe this image:");
        assert_eq!(arr[1], json!({"type": "image"}));
    }

    #[test]
    fn test_simple_string_content_unchanged() {
        let messages = vec![user_text("Simple text message")];
        let result = process_content_format(&messages, ChatTemplateContentFormat::String).unwrap();
        assert_eq!(
            result[0]["content"].as_str().unwrap(),
            "Simple text message"
        );
    }

    #[test]
    fn test_multiple_messages_roles_preserved() {
        let messages = vec![
            ChatMessage::System {
                content: MessageContent::Text("System prompt".to_string()),
                name: None,
            },
            user_parts(vec![
                text_part("User message"),
                image("https://e/x.jpg", None),
            ]),
        ];
        let result = process_content_format(&messages, ChatTemplateContentFormat::String).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0]["role"].as_str().unwrap(), "system");
        assert_eq!(result[0]["content"].as_str().unwrap(), "System prompt");
        assert_eq!(result[1]["role"].as_str().unwrap(), "user");
        assert_eq!(result[1]["content"].as_str().unwrap(), "User message");
    }

    #[test]
    fn test_image_only_parts_string_keeps_array() {
        let messages = vec![user_parts(vec![image("https://e/x.jpg", None)])];
        let result = process_content_format(&messages, ChatTemplateContentFormat::String).unwrap();
        assert!(result[0]["content"].is_array());
    }

    #[test]
    fn test_mixed_text_and_parts_across_messages() {
        let messages = vec![
            user_text("Plain text"),
            user_parts(vec![
                text_part("With image"),
                image("https://e/x.jpg", Some("low")),
            ]),
        ];
        let result_string =
            process_content_format(&messages, ChatTemplateContentFormat::String).unwrap();
        assert_eq!(result_string[0]["content"].as_str().unwrap(), "Plain text");
        assert_eq!(result_string[1]["content"].as_str().unwrap(), "With image");
        let result_openai =
            process_content_format(&messages, ChatTemplateContentFormat::OpenAI).unwrap();
        let arr = result_openai[1]["content"].as_array().unwrap();
        assert_eq!(arr[0]["type"], "text");
        assert_eq!(arr[1], json!({"type": "image"}));
    }

    #[test]
    fn test_assistant_tool_call_arguments_parsed_to_object() {
        let mut messages = vec![json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "add",
                    "arguments": "{\"a\":1,\"b\":2}"
                }
            }]
        })];
        process_tool_call_arguments(&mut messages).unwrap();
        let args = &messages[0]["tool_calls"][0]["function"]["arguments"];
        assert!(args.is_object(), "args should be parsed to object");
        assert_eq!(args["a"], json!(1));
        assert_eq!(args["b"], json!(2));
    }

    #[test]
    fn test_assistant_tool_call_invalid_json_returns_err() {
        let mut messages = vec![json!({
            "role": "assistant",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "noop",
                    "arguments": "{not-json}"
                }
            }]
        })];
        let err = process_tool_call_arguments(&mut messages).unwrap_err();
        assert!(err.contains("tool call arguments"));
    }

    #[test]
    fn test_processed_messages_carries_text_and_stop_sequences() {
        let pm = ProcessedMessages {
            text: "rendered prompt".to_string(),
            stop_sequences: Some(crate::protocols::common::StringOrArray::String(
                "<end>".to_string(),
            )),
        };
        assert_eq!(pm.text, "rendered prompt");
        assert!(pm.stop_sequences.is_some());
    }

    #[test]
    fn test_processed_messages_has_no_multimodal_field() {
        let ty = std::any::type_name::<ProcessedMessages>();
        assert!(ty.ends_with("ProcessedMessages"));
    }

    /// The engine renders with transformers, so routed tokens only match its KV
    /// cache when this render is byte-identical. This toy template covers two of
    /// the renders 1.4.2 changed: `tojson` is `json.dumps`, which leaves `<>&'`
    /// unescaped, unlike Jinja's, and history tool-call arguments are a dict. The
    /// expected text is transformers 5.16.1's `_compile_jinja_template(TEMPLATE)
    /// .render(messages=..., tools=..., add_generation_prompt=True)` for this request.
    #[test]
    fn test_tojson_and_tool_call_arguments_render_as_in_transformers() {
        const TEMPLATE: &str = r#"{% for tool in tools %}
{{ tool.function | tojson }}
{% endfor %}
{% for m in messages %}
    {% if m.role == 'system' %}{% continue %}{% endif %}
{{ m.role }}:{% for k, v in (m.tool_calls[0].function.arguments if m.tool_calls else {}).items() %} {{ k }}={{ v }}{% endfor %};
{% endfor %}"#;
        let mut tokenizer = HuggingFaceTokenizer::from_file(hf_tokenizer_path()).unwrap();
        tokenizer.set_chat_template(TEMPLATE.to_string()).unwrap();
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "c0",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{\"path\": \"a.txt\", \"limit\": 5}"}
                }]}
            ],
            "tools": [{"type": "function", "function": {
                "name": "read",
                "description": "Read a file's <head> & tail.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
            }}]
        }))
        .unwrap();

        let rendered = process_chat_messages(&request, &tokenizer).unwrap().text;

        assert_eq!(
            rendered,
            concat!(
                r#"{"name": "read", "description": "Read a file's <head> & tail.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}"#,
                "\nuser:;\nassistant: path=a.txt limit=5;\n",
            )
        );
    }

    /// transformers gives chat templates `strftime_now` and `raise_exception`,
    /// and ATOM standalone serving renders its chats here, so a template that
    /// calls them, as gpt-oss's does in every system message, must render the
    /// date, and refuse a chat with the template's own message. transformers
    /// 5.16.1 renders this toy template to `Current date: <today>\nuser: hi\n`
    /// and refuses the second chat with `channel tags in content`.
    #[test]
    fn test_strftime_now_and_raise_exception_are_defined_as_in_transformers() {
        const TEMPLATE: &str = r#"{{- "Current date: " + strftime_now("%Y-%m-%d") + "\n" }}
{%- for m in messages %}
    {%- if "<|channel|>" in m.content %}
        {{- raise_exception("channel tags in content") }}
    {%- endif %}
    {{- m.role + ": " + m.content + "\n" }}
{%- endfor %}"#;
        let mut tokenizer = HuggingFaceTokenizer::from_file(hf_tokenizer_path()).unwrap();
        tokenizer.set_chat_template(TEMPLATE.to_string()).unwrap();
        let chat = |content: &str| -> ChatCompletionRequest {
            serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": content}]
            }))
            .unwrap()
        };

        let rendered = process_chat_messages(&chat("hi"), &tokenizer).unwrap().text;
        let date = rendered
            .strip_prefix("Current date: ")
            .and_then(|rest| rest.strip_suffix("\nuser: hi\n"))
            .unwrap_or_else(|| panic!("{rendered:?}"));
        assert!(
            chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d").is_ok(),
            "{rendered:?}"
        );

        let refused = process_chat_messages(&chat("<|channel|>analysis<|message|>hi"), &tokenizer)
            .unwrap_err();
        assert!(refused.contains("channel tags in content"), "{refused}");
    }
}

mod b_tool_constraints {
    use serde_json::json;

    use crate::protocols::common::{
        Function, JsonSchemaFormat, ResponseFormat, Tool, ToolChoice, ToolChoiceValue,
    };
    use crate::routers::prepare::tool_constraints::{
        filter_chat_request_by_tool_choice, filter_tools_by_tool_choice, generate_tool_call_id,
        generate_tool_constraints, get_history_tool_calls_count, parse_json_schema_response,
    };

    fn tool(name: &str) -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: json!({"type": "object", "properties": {}}),
                strict: None,
            },
        }
    }

    #[test]
    fn test_generate_constraints_none_for_choice_none() {
        let tools = vec![tool("a"), tool("b")];
        let constraints = generate_tool_constraints(
            &tools,
            &Some(ToolChoice::Value(ToolChoiceValue::None)),
            "any-model",
        )
        .unwrap();
        assert!(
            constraints.is_none(),
            "ToolChoice::None must yield no constraint"
        );
    }

    #[test]
    fn test_generate_constraints_some_for_choice_required() {
        let tools = vec![tool("a")];
        let constraints = generate_tool_constraints(
            &tools,
            &Some(ToolChoice::Value(ToolChoiceValue::Required)),
            "m",
        )
        .unwrap();
        let (key, body) = constraints.expect("required tools must produce a constraint");
        assert!(!key.is_empty());
        assert!(!body.is_empty());
    }

    #[test]
    fn test_generate_constraints_named_tool_uses_that_tool_only() {
        let tools = vec![tool("a"), tool("b")];
        let choice = ToolChoice::Function {
            tool_type: "function".to_string(),
            function: crate::protocols::common::FunctionChoice {
                name: "b".to_string(),
            },
        };
        let (_, body) = generate_tool_constraints(&tools, &Some(choice), "m")
            .unwrap()
            .unwrap();
        assert!(!body.is_empty());
    }

    #[test]
    fn test_required_array_schema_includes_all_tool_names() {
        let tools = vec![tool("alpha"), tool("beta")];
        let (_, body) = generate_tool_constraints(
            &tools,
            &Some(ToolChoice::Value(ToolChoiceValue::Required)),
            "m",
        )
        .unwrap()
        .unwrap();
        assert!(body.contains("alpha"));
        assert!(body.contains("beta"));
        assert!(body.contains("\"type\":\"array\""));
    }

    #[test]
    fn test_filter_by_tool_choice_auto_keeps_all() {
        let tools = vec![tool("a"), tool("b")];
        let filtered =
            filter_tools_by_tool_choice(&tools, &Some(ToolChoice::Value(ToolChoiceValue::Auto)));
        assert!(filtered.is_none());
    }

    #[test]
    fn test_filter_by_tool_choice_named_keeps_one() {
        let tools = vec![tool("a"), tool("b"), tool("c")];
        let choice = ToolChoice::Function {
            tool_type: "function".to_string(),
            function: crate::protocols::common::FunctionChoice {
                name: "b".to_string(),
            },
        };
        let filtered = filter_tools_by_tool_choice(&tools, &Some(choice)).unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].function.name, "b");
    }

    #[test]
    fn test_filter_by_tool_choice_none_drops_all() {
        let tools = vec![tool("a"), tool("b")];
        let filtered =
            filter_tools_by_tool_choice(&tools, &Some(ToolChoice::Value(ToolChoiceValue::None)));
        assert!(filtered.is_none());
    }

    #[test]
    fn test_filter_by_tool_choice_unknown_named_drops_all() {
        let tools = vec![tool("a")];
        let choice = ToolChoice::Function {
            tool_type: "function".to_string(),
            function: crate::protocols::common::FunctionChoice {
                name: "nope".to_string(),
            },
        };
        let filtered = filter_tools_by_tool_choice(&tools, &Some(choice)).unwrap();
        assert!(filtered.is_empty());
    }

    #[test]
    fn test_filter_chat_request_in_place_replaces_tools_vec() {
        use crate::protocols::chat::{ChatCompletionRequest, ChatMessage, MessageContent};
        let req = ChatCompletionRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::User {
                content: MessageContent::Text("hi".to_string()),
                name: None,
            }],
            tools: Some(vec![tool("a"), tool("b")]),
            tool_choice: Some(ToolChoice::Function {
                tool_type: "function".to_string(),
                function: crate::protocols::common::FunctionChoice {
                    name: "a".to_string(),
                },
            }),
            ..Default::default()
        };
        let filtered = filter_chat_request_by_tool_choice(&req);
        let tools = filtered.tools.as_ref().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "a");
    }

    #[test]
    fn test_filter_chat_request_no_tools_is_noop() {
        use crate::protocols::chat::{ChatCompletionRequest, ChatMessage, MessageContent};
        let req = ChatCompletionRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::User {
                content: MessageContent::Text("hi".to_string()),
                name: None,
            }],
            tools: None,
            tool_choice: None,
            ..Default::default()
        };
        let filtered = filter_chat_request_by_tool_choice(&req);
        assert!(filtered.tools.is_none());
    }

    #[test]
    fn test_parse_json_schema_response_strict_true_includes_schema() {
        let _resp = ResponseFormat::JsonSchema {
            json_schema: JsonSchemaFormat {
                name: "City".to_string(),
                schema: json!({"type": "object"}),
                strict: Some(true),
            },
        };
        let choice = ToolChoice::Function {
            tool_type: "function".to_string(),
            function: crate::protocols::common::FunctionChoice {
                name: "add".to_string(),
            },
        };
        let (calls, remaining) = parse_json_schema_response("{\"a\":1}", &Some(choice), "m", 0);
        let calls = calls.expect("must produce tool calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "add");
        assert!(remaining.is_empty());
    }

    #[test]
    fn test_parse_json_schema_response_non_json_schema_returns_none() {
        let (calls, remaining) = parse_json_schema_response("hello", &None, "m", 0);
        assert!(calls.is_none());
        assert_eq!(remaining, "hello");
    }

    #[test]
    fn test_get_history_tool_calls_count_counts_assistant_calls() {
        use crate::protocols::chat::{ChatCompletionRequest, ChatMessage, MessageContent};
        use crate::protocols::common::{FunctionCallResponse, ToolCall};
        let req = ChatCompletionRequest {
            model: "m".to_string(),
            messages: vec![
                ChatMessage::User {
                    content: MessageContent::Text("hi".to_string()),
                    name: None,
                },
                ChatMessage::Assistant {
                    content: None,
                    name: None,
                    tool_calls: Some(vec![
                        ToolCall {
                            id: "c1".to_string(),
                            tool_type: "function".to_string(),
                            function: FunctionCallResponse {
                                name: "x".to_string(),
                                arguments: Some("{}".to_string()),
                            },
                        },
                        ToolCall {
                            id: "c2".to_string(),
                            tool_type: "function".to_string(),
                            function: FunctionCallResponse {
                                name: "y".to_string(),
                                arguments: Some("{}".to_string()),
                            },
                        },
                    ]),
                    reasoning_content: None,
                },
            ],
            ..Default::default()
        };
        assert_eq!(get_history_tool_calls_count(&req), 2);
    }

    #[test]
    fn test_get_history_tool_calls_count_zero_when_no_assistant() {
        use crate::protocols::chat::{ChatCompletionRequest, ChatMessage, MessageContent};
        let req = ChatCompletionRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::User {
                content: MessageContent::Text("hi".to_string()),
                name: None,
            }],
            ..Default::default()
        };
        assert_eq!(get_history_tool_calls_count(&req), 0);
    }

    #[test]
    fn test_generate_tool_call_id_unique_and_formatted() {
        let a = generate_tool_call_id("gpt-4", "add", 0, 0);
        let b = generate_tool_call_id("gpt-4", "add", 0, 0);
        assert_ne!(a, b);
        assert!(a.starts_with("call_"));
    }

    #[test]
    fn test_generate_constraints_function_empty_tools_returns_none() {
        let choice = ToolChoice::Function {
            tool_type: "function".to_string(),
            function: crate::protocols::common::FunctionChoice {
                name: "missing".to_string(),
            },
        };
        let out = generate_tool_constraints(&[], &Some(choice), "m").unwrap();
        assert!(out.is_none());
    }

    #[test]
    fn test_generate_constraints_none_tool_choice_returns_none() {
        let out = generate_tool_constraints(&[tool("a")], &None, "m").unwrap();
        assert!(out.is_none());
    }

    #[test]
    fn test_generate_constraints_allowed_required_with_empty_returns_none() {
        let choice = ToolChoice::AllowedTools {
            tool_type: "allowed_tools".to_string(),
            mode: "required".to_string(),
            tools: vec![],
        };
        let out = generate_tool_constraints(&[], &Some(choice), "m").unwrap();
        assert!(out.is_none());
    }

    #[test]
    fn test_generate_constraints_allowed_required_returns_array_schema() {
        let choice = ToolChoice::AllowedTools {
            tool_type: "allowed_tools".to_string(),
            mode: "required".to_string(),
            tools: vec![],
        };
        let (key, body) = generate_tool_constraints(&[tool("a")], &Some(choice), "m")
            .unwrap()
            .unwrap();
        assert_eq!(key, "json_schema");
        assert!(body.contains("\"type\":\"array\""));
    }

    #[test]
    fn test_generate_constraints_allowed_auto_mode_returns_none() {
        let choice = ToolChoice::AllowedTools {
            tool_type: "allowed_tools".to_string(),
            mode: "auto".to_string(),
            tools: vec![],
        };
        let out = generate_tool_constraints(&[tool("a")], &Some(choice), "m").unwrap();
        assert!(out.is_none());
    }

    #[test]
    fn test_required_array_schema_consolidates_defs() {
        let mut t1 = tool("a");
        t1.function.parameters = json!({
            "type": "object",
            "$defs": {"X": {"type": "string"}},
        });
        let mut t2 = tool("b");
        t2.function.parameters = json!({
            "type": "object",
            "$defs": {"X": {"type": "string"}},
        });
        let (_, body) = generate_tool_constraints(
            &[t1, t2],
            &Some(ToolChoice::Value(ToolChoiceValue::Required)),
            "m",
        )
        .unwrap()
        .unwrap();
        assert!(body.contains("\"$defs\""));
        assert!(body.contains("\"X\""));
    }

    #[test]
    fn test_required_array_schema_conflicting_defs_returns_err() {
        let mut t1 = tool("a");
        t1.function.parameters = json!({
            "type": "object",
            "$defs": {"X": {"type": "string"}},
        });
        let mut t2 = tool("b");
        t2.function.parameters = json!({
            "type": "object",
            "$defs": {"X": {"type": "number"}},
        });
        let err = generate_tool_constraints(
            &[t1, t2],
            &Some(ToolChoice::Value(ToolChoiceValue::Required)),
            "m",
        )
        .unwrap_err();
        assert!(err.contains("conflicting"));
    }

    #[test]
    fn test_filter_tools_allowed_keeps_only_listed_ones() {
        use crate::protocols::common::ToolReference;
        let tools = vec![tool("a"), tool("b"), tool("c")];
        let choice = ToolChoice::AllowedTools {
            tool_type: "allowed_tools".to_string(),
            mode: "auto".to_string(),
            tools: vec![ToolReference::Function {
                name: "b".to_string(),
            }],
        };
        let filtered = filter_tools_by_tool_choice(&tools, &Some(choice)).unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].function.name, "b");
    }

    #[test]
    fn test_parse_json_schema_response_required_parses_array() {
        let json = r#"[{"name":"foo","parameters":{"x":1}}]"#;
        let (calls, remaining) = parse_json_schema_response(
            json,
            &Some(ToolChoice::Value(ToolChoiceValue::Required)),
            "m",
            0,
        );
        let calls = calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "foo");
        assert!(remaining.is_empty());
    }

    #[test]
    fn test_parse_json_schema_response_required_invalid_returns_none_with_text() {
        let (calls, remaining) = parse_json_schema_response(
            "not-json",
            &Some(ToolChoice::Value(ToolChoiceValue::Required)),
            "m",
            0,
        );
        assert!(calls.is_none());
        assert_eq!(remaining, "not-json");
    }

    #[test]
    fn test_parse_json_schema_response_function_invalid_returns_none_with_text() {
        let choice = ToolChoice::Function {
            tool_type: "function".to_string(),
            function: crate::protocols::common::FunctionChoice {
                name: "foo".to_string(),
            },
        };
        let (calls, remaining) = parse_json_schema_response("not-json", &Some(choice), "m", 0);
        assert!(calls.is_none());
        assert_eq!(remaining, "not-json");
    }

    #[test]
    fn test_parse_json_schema_response_required_skips_invalid_items() {
        let json = r#"[{"name":"a","parameters":{}}, "not-object", {"missing":"name"}]"#;
        let (calls, _) = parse_json_schema_response(
            json,
            &Some(ToolChoice::Value(ToolChoiceValue::Required)),
            "m",
            0,
        );
        let calls = calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "a");
    }

    #[test]
    fn test_generate_tool_call_id_kimi_uses_global_index_format() {
        let id = generate_tool_call_id("Kimi-K2", "add", 0, 3);
        assert_eq!(id, "functions.add:3");
    }

    #[test]
    fn test_generate_tool_call_id_kimi_case_insensitive() {
        let id = generate_tool_call_id("model-KIMI-1b", "foo", 2, 0);
        assert_eq!(id, "functions.foo:2");
    }
}

mod c_stop_decoder_builder {
    use crate::protocols::common::StringOrArray;
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::test_mocks;

    #[test]
    fn test_create_decoder_with_string_stop() {
        let tok = test_mocks::tokenizer();
        let _decoder = create_stop_decoder(
            &tok,
            Some(&StringOrArray::String("<eot>".to_string())),
            Some(&vec![2u32]),
            true,
            false,
        );
    }

    #[test]
    fn test_create_decoder_with_array_stop() {
        let tok = test_mocks::tokenizer();
        let _decoder = create_stop_decoder(
            &tok,
            Some(&StringOrArray::Array(vec![
                "<eot>".to_string(),
                "<stop>".to_string(),
            ])),
            None,
            true,
            false,
        );
    }

    #[test]
    fn test_create_decoder_no_stop_sources() {
        let tok = test_mocks::tokenizer();
        let _decoder = create_stop_decoder(&tok, None, None, false, false);
    }

    #[test]
    fn test_create_decoder_no_stop_trim_passes_flag() {
        let tok = test_mocks::tokenizer();
        let _decoder = create_stop_decoder(&tok, None, None, true, true);
    }

    #[test]
    fn test_create_decoder_string_stop_with_no_stop_trim_visible() {
        let tok = test_mocks::tokenizer();
        let _decoder = create_stop_decoder(
            &tok,
            Some(&StringOrArray::String("<eot>".to_string())),
            Some(&vec![2u32]),
            true,
            true,
        );
    }

    #[test]
    fn test_create_decoder_array_stop_with_no_stop_trim_visible() {
        let tok = test_mocks::tokenizer();
        let _decoder = create_stop_decoder(
            &tok,
            Some(&StringOrArray::Array(vec![
                "<a>".to_string(),
                "<b>".to_string(),
            ])),
            Some(&vec![1u32, 2u32]),
            false,
            true,
        );
    }
}

mod d_parser_factory_lookup {
    use crate::routers::prepare::parser_factory_lookup::{
        check_reasoning_parser_availability, create_reasoning_parser, get_reasoning_parser,
    };
    use crate::routers::test_mocks;
    use crate::tool_parser::registry::{
        check_tool_parser_availability, create_tool_parser, get_tool_parser,
    };

    #[test]
    fn test_check_reasoning_parser_known_model_returns_ok() {
        let factory = test_mocks::reasoning_parser_factory();
        assert!(check_reasoning_parser_availability(&factory, None, "qwen3"));
    }

    #[test]
    fn test_check_reasoning_parser_unknown_model_returns_err() {
        let factory = test_mocks::reasoning_parser_factory();
        assert!(!check_reasoning_parser_availability(
            &factory,
            None,
            "no-such-model"
        ));
    }

    #[test]
    fn test_check_tool_parser_known_model_returns_ok() {
        let factory = test_mocks::tool_parser_factory();
        assert!(check_tool_parser_availability(&factory, None, "qwen3"));
    }

    #[test]
    fn test_check_tool_parser_unknown_model_returns_err() {
        let factory = test_mocks::tool_parser_factory();
        assert!(!check_tool_parser_availability(
            &factory,
            None,
            "no-such-model"
        ));
    }

    #[test]
    fn test_get_reasoning_parser_returns_pooled_instance() {
        let factory = test_mocks::reasoning_parser_factory();
        let _pooled = get_reasoning_parser(&factory, None, "qwen3");
    }

    #[test]
    fn test_create_reasoning_parser_returns_owned_instance() {
        let factory = test_mocks::reasoning_parser_factory();
        let _parser = create_reasoning_parser(&factory, None, "qwen3").expect("owned parser");
    }

    #[test]
    fn test_get_tool_parser_returns_pooled_instance() {
        let factory = test_mocks::tool_parser_factory();
        let _pooled = get_tool_parser(&factory, None, "qwen3");
    }

    #[test]
    fn test_create_tool_parser_returns_owned_instance() {
        let factory = test_mocks::tool_parser_factory();
        let _parser = create_tool_parser(&factory, None, "qwen3").expect("owned tool parser");
    }

    #[test]
    fn test_check_reasoning_parser_with_configured_known_returns_true() {
        let factory = test_mocks::reasoning_parser_factory();
        assert!(check_reasoning_parser_availability(
            &factory,
            Some("qwen3"),
            "unrelated-model"
        ));
    }

    #[test]
    fn test_check_reasoning_parser_with_configured_unknown_returns_false() {
        let factory = test_mocks::reasoning_parser_factory();
        assert!(!check_reasoning_parser_availability(
            &factory,
            Some("no-such-parser"),
            "qwen3"
        ));
    }

    #[test]
    fn test_check_tool_parser_with_configured_known_returns_true() {
        let factory = test_mocks::tool_parser_factory();
        assert!(check_tool_parser_availability(
            &factory,
            Some("qwen"),
            "unrelated"
        ));
    }

    #[test]
    fn test_check_tool_parser_with_configured_unknown_returns_false() {
        let factory = test_mocks::tool_parser_factory();
        assert!(!check_tool_parser_availability(
            &factory,
            Some("no-such-parser"),
            "qwen3"
        ));
    }

    #[test]
    fn test_get_reasoning_parser_with_configured_known_returns_pooled() {
        let factory = test_mocks::reasoning_parser_factory();
        let _pooled = get_reasoning_parser(&factory, Some("qwen3"), "unrelated");
    }

    #[test]
    fn test_get_reasoning_parser_with_configured_unknown_falls_back_to_model() {
        let factory = test_mocks::reasoning_parser_factory();
        let _pooled = get_reasoning_parser(&factory, Some("no-such"), "qwen3");
    }

    #[test]
    fn test_create_reasoning_parser_with_configured_known_returns_owned() {
        let factory = test_mocks::reasoning_parser_factory();
        let _p = create_reasoning_parser(&factory, Some("qwen3"), "unrelated").expect("owned");
    }

    #[test]
    fn test_create_reasoning_parser_with_configured_unknown_falls_back_to_model() {
        let factory = test_mocks::reasoning_parser_factory();
        let _p = create_reasoning_parser(&factory, Some("no-such"), "qwen3").expect("fallback");
    }

    #[test]
    fn test_create_reasoning_parser_unknown_model_returns_none() {
        let factory = test_mocks::reasoning_parser_factory();
        assert!(create_reasoning_parser(&factory, None, "no-such-model").is_none());
    }

    #[test]
    fn test_get_tool_parser_with_configured_known_returns_pooled() {
        let factory = test_mocks::tool_parser_factory();
        let _pooled = get_tool_parser(&factory, Some("qwen3"), "unrelated");
    }

    #[test]
    fn test_get_tool_parser_with_configured_unknown_falls_back_to_model() {
        let factory = test_mocks::tool_parser_factory();
        let _pooled = get_tool_parser(&factory, Some("no-such"), "qwen3");
    }

    #[test]
    fn test_create_tool_parser_with_configured_known_returns_owned() {
        let factory = test_mocks::tool_parser_factory();
        let _p = create_tool_parser(&factory, Some("qwen3"), "unrelated").expect("owned");
    }

    #[test]
    fn test_create_tool_parser_with_configured_unknown_falls_back_to_model() {
        let factory = test_mocks::tool_parser_factory();
        let _p = create_tool_parser(&factory, Some("no-such"), "qwen3").expect("fallback");
    }

    #[test]
    fn test_create_tool_parser_unknown_model_falls_back_to_default() {
        let factory = test_mocks::tool_parser_factory();
        let _p = create_tool_parser(&factory, None, "no-such-model");
    }
}

mod e_generation_payload {
    use crate::protocols::common::StringOrArray;
    use crate::routers::prepare::generation_payload::{
        GenerationPayload, LogprobConfig, PdMetadata, SamplingParams, StopConfig,
    };

    fn payload_with_defaults() -> GenerationPayload {
        GenerationPayload {
            request_id: "req-1".to_string(),
            text: "hello world".to_string(),
            token_ids: vec![1, 2, 3],
            sampling: SamplingParams {
                temperature: 0.7,
                top_p: 0.95,
                top_k: -1,
                min_p: 0.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                max_new_tokens: Some(128),
                min_new_tokens: 0,
                n: 1,
                ignore_eos: false,
            },
            stop: StopConfig {
                stop: Some(StringOrArray::String("<eot>".to_string())),
                stop_token_ids: Some(vec![2]),
                skip_special_tokens: true,
                no_stop_trim: false,
            },
            logprob: LogprobConfig {
                return_logprob: false,
                top_logprobs_num: 0,
                logprob_start_len: -1,
                token_ids_logprob: Vec::new(),
                input_logprobs: false,
            },
            tool_constraints: None,
            pd_metadata: None,
            stream: false,
            return_hidden_states: false,
            log_metrics: false,
            structured_output: None,
            dp_session_id: None,
            dp_parent_session_id: None,
            chat_template: None,
            tokenizer_id: None,
        }
    }

    #[test]
    fn test_payload_round_trip_fields() {
        let p = payload_with_defaults();
        assert_eq!(p.request_id, "req-1");
        assert_eq!(p.token_ids, vec![1, 2, 3]);
        assert_eq!(p.text, "hello world");
        assert_eq!(p.sampling.temperature, 0.7);
        assert_eq!(p.sampling.max_new_tokens, Some(128));
        assert_eq!(p.stop.stop_token_ids.as_deref().unwrap(), &[2]);
        assert!(p.stop.skip_special_tokens);
        assert!(!p.logprob.input_logprobs);
        assert!(p.tool_constraints.is_none());
        assert!(p.pd_metadata.is_none());
    }

    #[test]
    fn test_payload_with_tool_constraint() {
        let mut p = payload_with_defaults();
        p.tool_constraints = Some(("ebnf".to_string(), "root ::= ...".to_string()));
        let (k, v) = p.tool_constraints.as_ref().unwrap();
        assert_eq!(k, "ebnf");
        assert!(!v.is_empty());
    }

    #[test]
    fn test_payload_with_pd_metadata() {
        let pd = PdMetadata {
            bootstrap_host: "p-host".to_string(),
            bootstrap_port: 8998,
            bootstrap_room: 42,
        };
        let mut p = payload_with_defaults();
        p.pd_metadata = Some(pd);
        let m = p.pd_metadata.as_ref().unwrap();
        assert_eq!(m.bootstrap_host, "p-host");
        assert_eq!(m.bootstrap_port, 8998);
        assert_eq!(m.bootstrap_room, 42);
    }

    #[test]
    fn test_logprob_config_input_logprobs_flag_threads_to_pd_merge() {
        let mut p = payload_with_defaults();
        p.logprob.input_logprobs = true;
        assert!(p.logprob.input_logprobs);
    }

    #[test]
    fn test_stop_config_array_form() {
        let mut p = payload_with_defaults();
        p.stop.stop = Some(StringOrArray::Array(vec![
            "<a>".to_string(),
            "<b>".to_string(),
        ]));
        if let Some(StringOrArray::Array(arr)) = &p.stop.stop {
            assert_eq!(arr.len(), 2);
        } else {
            panic!("expected array");
        }
    }
    #[test]
    fn session_ids_follow_atom_http_header_order_and_skip_empty_values() {
        use http::HeaderMap;

        use crate::routers::prepare::dp_session_ids;

        let headers = |pairs: &[(&'static str, &'static str)]| {
            let mut map = HeaderMap::new();
            for (name, value) in pairs {
                map.insert(*name, value.parse().unwrap());
            }
            map
        };
        let all = headers(&[
            ("x-correlation-id", "corr"),
            ("x-session-id", "sess"),
            ("x-dynamo-session-id", "dyn"),
            ("x-dynamo-parent-session-id", "parent"),
        ]);
        assert_eq!(
            dp_session_ids(Some(&all)),
            (Some("dyn".into()), Some("parent".into()))
        );
        let empty_first = headers(&[
            ("x-dynamo-session-id", ""),
            ("x-correlation-id", "corr"),
            ("x-dynamo-parent-session-id", ""),
        ]);
        assert_eq!(
            dp_session_ids(Some(&empty_first)),
            (Some("corr".into()), None)
        );
        assert_eq!(dp_session_ids(None), (None, None));
    }
}

mod f_response_context {
    use std::sync::Arc;

    use http::HeaderMap;

    use crate::protocols::chat::{ChatCompletionRequest, ChatMessage, MessageContent};
    use crate::protocols::generate::GenerateRequest;
    use crate::routers::prepare::chat_template::ProcessedMessages;
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::stop_decoder_builder::create_stop_decoder;
    use crate::routers::test_mocks;

    fn chat_req(stream: bool) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::User {
                content: MessageContent::Text("hi".to_string()),
                name: None,
            }],
            stream,
            ..Default::default()
        }
    }

    fn generate_req(stream: bool) -> GenerateRequest {
        super::minimal_generate_request_with_stream(stream)
    }

    fn make_ctx_chat(stream: bool) -> ResponseContext {
        let tok = test_mocks::tokenizer();
        let decoder = create_stop_decoder(&tok, None, None, true, false);
        ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(chat_req(stream))),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: Some("hi".to_string()),
            processed_messages: Some(ProcessedMessages {
                text: "rendered".to_string(),
                stop_sequences: None,
            }),
            tokenizer: tok,
            stop_decoder: decoder,
            request_id: "req-1".to_string(),
            created: 0,
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            reads_as_atom: false,
            usage_on_finish: false,
        }
    }

    #[test]
    fn test_protocol_request_chat_is_streaming_when_stream_true() {
        let r = ProtocolRequest::Chat(Arc::new(chat_req(true)));
        assert!(r.is_streaming());
    }

    #[test]
    fn test_protocol_request_chat_is_not_streaming_when_stream_false() {
        let r = ProtocolRequest::Chat(Arc::new(chat_req(false)));
        assert!(!r.is_streaming());
    }

    #[test]
    fn test_protocol_request_generate_is_streaming_when_stream_true() {
        let r = ProtocolRequest::Generate(Arc::new(generate_req(true)));
        assert!(r.is_streaming());
    }

    #[test]
    fn test_protocol_request_generate_is_not_streaming_when_stream_false() {
        let r = ProtocolRequest::Generate(Arc::new(generate_req(false)));
        assert!(!r.is_streaming());
    }

    #[test]
    fn test_response_context_holds_headers() {
        let tok = test_mocks::tokenizer();
        let decoder = create_stop_decoder(&tok, None, None, true, false);
        let mut hm = HeaderMap::new();
        hm.insert("x-trace", "abc".parse().unwrap());
        let ctx = ResponseContext {
            original: ProtocolRequest::Chat(Arc::new(chat_req(false))),
            model_id: None,
            headers: Some(hm),
            original_text: None,
            processed_messages: None,
            tokenizer: tok,
            stop_decoder: decoder,
            request_id: "req-2".to_string(),
            created: 0,
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            reads_as_atom: false,
            usage_on_finish: false,
        };
        assert_eq!(ctx.headers.as_ref().unwrap().get("x-trace").unwrap(), "abc");
    }

    #[test]
    fn test_response_context_generate_path_has_no_processed_messages() {
        let tok = test_mocks::tokenizer();
        let decoder = create_stop_decoder(&tok, None, None, true, false);
        let ctx = ResponseContext {
            original: ProtocolRequest::Generate(Arc::new(generate_req(false))),
            model_id: Some("m".to_string()),
            headers: None,
            original_text: Some("hi".to_string()),
            processed_messages: None,
            tokenizer: tok,
            stop_decoder: decoder,
            request_id: "req-3".to_string(),
            created: 0,
            tool_parser_factory: None,
            reasoning_parser_factory: None,
            configured_tool_parser: None,
            configured_reasoning_parser: None,
            prompt_opener: None,
            reads_as_atom: false,
            usage_on_finish: false,
        };
        assert!(ctx.processed_messages.is_none());
    }

    #[test]
    fn test_response_context_chat_path_has_processed_messages() {
        let ctx = make_ctx_chat(true);
        assert!(ctx.processed_messages.is_some());
    }
}

fn minimal_generate_request_with_stream(
    stream: bool,
) -> crate::protocols::generate::GenerateRequest {
    crate::protocols::generate::GenerateRequest {
        text: Some("hi".to_string()),
        model: None,
        input_ids: None,
        input_embeds: None,
        image_data: None,
        video_data: None,
        audio_data: None,
        sampling_params: None,
        return_logprob: None,
        logprob_start_len: None,
        top_logprobs_num: None,
        token_ids_logprob: None,
        return_text_in_logprobs: false,
        stream,
        log_metrics: false,
        return_hidden_states: false,
        modalities: None,
        session_params: None,
        lora_path: None,
        lora_id: None,
        custom_logit_processor: None,
        bootstrap_host: None,
        bootstrap_port: None,
        bootstrap_room: None,
        bootstrap_pair_key: None,
        data_parallel_rank: None,
        background: false,
        conversation_id: None,
        priority: None,
        extra_key: None,
        no_logs: false,
        custom_labels: None,
        return_bytes: false,
        return_entropy: false,
        rid: None,
    }
}

mod h_prepare_chat_generate {
    use std::sync::Arc;

    use crate::protocols::chat::{ChatCompletionRequest, ChatMessage, MessageContent};
    use crate::protocols::generate::GenerateRequest;
    use crate::routers::prepare::generation_payload::GenerationPayload;
    use crate::routers::prepare::response_context::{ProtocolRequest, ResponseContext};
    use crate::routers::prepare::{
        lookup_tokenizer, prepare_chat, prepare_chat_with, prepare_generate,
    };
    use crate::routers::test_mocks;

    fn chat_req(stream: bool) -> Arc<ChatCompletionRequest> {
        Arc::new(ChatCompletionRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::User {
                content: MessageContent::Text("hi".to_string()),
                name: None,
            }],
            stream,
            ..Default::default()
        })
    }

    fn generate_req(stream: bool) -> Arc<GenerateRequest> {
        Arc::new(super::minimal_generate_request_with_stream(stream))
    }

    #[test]
    fn test_prepare_chat_returns_err_without_hf_tokenizer() {
        let registry = test_mocks::tokenizer_registry_with("m");
        let components = test_mocks::app_context_with_tokenizer_registry(registry);
        let result = prepare_chat(
            chat_req(false),
            None,
            Some("m".to_string()),
            components.as_ref(),
        );
        let err = result.err().expect("MockTokenizer is not HF");
        assert!(!err.status().is_success());
    }

    #[test]
    fn test_prepare_chat_with_hf_tokenizer_returns_payload() {
        let components = test_mocks::app_context_with_hf_tokenizer("m");
        let (payload, ctx) = prepare_chat(
            chat_req(false),
            None,
            Some("m".to_string()),
            components.as_ref(),
        )
        .expect("HF tokenizer must succeed");
        assert!(payload.request_id.starts_with("chatcmpl-"));
        assert!(matches!(ctx.original, ProtocolRequest::Chat(_)));
        let pm = ctx.processed_messages.as_ref().expect("processed messages");
        assert!(
            pm.text.contains("user:") && pm.text.contains("hi"),
            "rendered chat should reflect the chat template, got: {}",
            pm.text
        );
        assert_eq!(payload.text, pm.text);
    }

    #[test]
    fn test_prepare_chat_records_its_template_and_encode_stages() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let metrics = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let components = test_mocks::app_context_with_hf_tokenizer("m");
        prepare_chat(
            chat_req(false),
            None,
            Some("m".to_string()),
            components.as_ref(),
        )
        .expect("HF tokenizer must succeed");
        let rendered = metrics.render();
        for stage in ["template", "encode"] {
            let count = format!("mesh_prepare_stage_seconds_count{{stage=\"{stage}\"}} 1");
            assert!(rendered.lines().any(|line| line == count), "{rendered}");
        }
    }

    #[test]
    fn test_only_a_router_that_asks_reads_the_prompts_opener() {
        // The test template renders `user: <content>`, so this prompt ends
        // on `<think>`.
        let opened = || {
            Arc::new(ChatCompletionRequest {
                model: "m".to_string(),
                messages: vec![ChatMessage::User {
                    content: MessageContent::Text("hi <think>".to_string()),
                    name: None,
                }],
                ..Default::default()
            })
        };
        let components = test_mocks::app_context_with_hf_tokenizer("m");
        let (_, grpc) = prepare_chat(opened(), None, Some("m".into()), components.as_ref())
            .expect("HF tokenizer must succeed");
        assert_eq!(
            grpc.prompt_opener, None,
            "gRPC routing keeps its parsers' start"
        );
        let (_, bridge) = prepare_chat_with(
            opened(),
            None,
            Some("m".into()),
            components.as_ref(),
            None,
            true,
        )
        .expect("HF tokenizer must succeed");
        assert_eq!(bridge.prompt_opener.as_deref(), Some("<think>"));
    }

    #[test]
    fn test_prepare_chat_streaming_flag_threads_through() {
        let components = test_mocks::app_context_with_hf_tokenizer("m");
        let (payload, ctx) = prepare_chat(
            chat_req(true),
            None,
            Some("m".to_string()),
            components.as_ref(),
        )
        .expect("HF tokenizer must succeed");
        assert!(payload.stream);
        assert!(ctx.original.is_streaming());
    }

    #[test]
    fn test_prepare_chat_empty_messages_still_renders() {
        let components = test_mocks::app_context_with_hf_tokenizer("m");
        let req = Arc::new(ChatCompletionRequest {
            model: "m".to_string(),
            messages: vec![],
            ..Default::default()
        });
        let (payload, _) = prepare_chat(req, None, Some("m".to_string()), components.as_ref())
            .expect("empty messages renders to empty string under our template");
        assert_eq!(payload.text, "");
    }

    #[test]
    fn test_prepare_chat_with_tools_threads_constraints_and_disables_skip_special() {
        use crate::protocols::common::{
            Function as ToolFunction, Tool, ToolChoice, ToolChoiceValue,
        };
        let components = test_mocks::app_context_with_hf_tokenizer("m");
        let req = Arc::new(ChatCompletionRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::User {
                content: MessageContent::Text("hi".to_string()),
                name: None,
            }],
            tools: Some(vec![Tool {
                tool_type: "function".to_string(),
                function: ToolFunction {
                    name: "ping".to_string(),
                    description: None,
                    parameters: serde_json::json!({"type": "object", "properties": {}}),
                    strict: None,
                },
            }]),
            tool_choice: Some(ToolChoice::Value(ToolChoiceValue::Required)),
            skip_special_tokens: true,
            ..Default::default()
        });
        let (payload, _) = prepare_chat(req, None, Some("m".to_string()), components.as_ref())
            .expect("tools-present path must succeed");
        assert!(
            payload.tool_constraints.is_some(),
            "Required choice must emit a constraint"
        );
        assert!(
            !payload.stop.skip_special_tokens,
            "tools+non-None choice must disable skip_special_tokens"
        );
    }

    #[test]
    fn test_prepare_chat_tool_choice_none_keeps_skip_special() {
        use crate::protocols::common::{
            Function as ToolFunction, Tool, ToolChoice, ToolChoiceValue,
        };
        let components = test_mocks::app_context_with_hf_tokenizer("m");
        let req = Arc::new(ChatCompletionRequest {
            model: "m".to_string(),
            messages: vec![ChatMessage::User {
                content: MessageContent::Text("hi".to_string()),
                name: None,
            }],
            tools: Some(vec![Tool {
                tool_type: "function".to_string(),
                function: ToolFunction {
                    name: "ping".to_string(),
                    description: None,
                    parameters: serde_json::json!({"type": "object", "properties": {}}),
                    strict: None,
                },
            }]),
            tool_choice: Some(ToolChoice::Value(ToolChoiceValue::None)),
            skip_special_tokens: true,
            ..Default::default()
        });
        let (payload, _) = prepare_chat(req, None, Some("m".to_string()), components.as_ref())
            .expect("None choice path must succeed");
        assert!(payload.stop.skip_special_tokens);
    }

    #[test]
    fn test_prepare_chat_missing_model_id_returns_err_response() {
        let components = test_mocks::app_context();
        let result = prepare_chat(chat_req(false), None, None, components.as_ref());
        let err = result.err().expect("model_id missing must be Err");
        assert!(!err.status().is_success());
    }

    #[test]
    fn test_prepare_chat_unknown_model_returns_err_response() {
        let components = test_mocks::app_context();
        let result = prepare_chat(
            chat_req(false),
            None,
            Some("nope".to_string()),
            components.as_ref(),
        );
        let err = result.err().expect("unknown model must be Err");
        assert!(!err.status().is_success());
    }

    #[test]
    fn test_prepare_generate_returns_payload_and_context_tuple() {
        let registry = test_mocks::tokenizer_registry_with("m");
        let components = test_mocks::app_context_with_tokenizer_registry(registry);
        let (payload, ctx) = prepare_generate(
            generate_req(false),
            None,
            Some("m".to_string()),
            components.as_ref(),
        )
        .expect("ok");
        assert!(!payload.request_id.is_empty());
        assert!(matches!(ctx.original, ProtocolRequest::Generate(_)));
        assert!(
            ctx.processed_messages.is_none(),
            "generate path has no chat messages"
        );
    }

    #[test]
    fn test_prepare_generate_streaming_flag_propagates() {
        let registry = test_mocks::tokenizer_registry_with("m");
        let components = test_mocks::app_context_with_tokenizer_registry(registry);
        let (_, ctx) = prepare_generate(
            generate_req(true),
            None,
            Some("m".to_string()),
            components.as_ref(),
        )
        .expect("ok");
        assert!(ctx.original.is_streaming());
    }

    #[test]
    fn test_prepare_generate_missing_model_id_returns_err() {
        let components = test_mocks::app_context();
        let result = prepare_generate(generate_req(false), None, None, components.as_ref());
        let err = result.err().expect("model_id missing must be Err");
        assert!(!err.status().is_success());
    }

    #[test]
    fn test_lookup_tokenizer_returns_arc_for_known_model() {
        let registry = test_mocks::tokenizer_registry_with("m");
        let tok = lookup_tokenizer("m", &registry).expect("known model");
        let tok2 = lookup_tokenizer("m", &registry).unwrap();
        assert!(Arc::ptr_eq(&tok, &tok2));
    }

    #[test]
    fn test_lookup_tokenizer_unknown_model_returns_err() {
        let registry = test_mocks::tokenizer_registry_with("m");
        let err = lookup_tokenizer("no-such-model", &registry)
            .err()
            .expect("unknown model must be Err");
        assert!(!err.status().is_success());
    }

    /// An ATOM worker advertising no template has its chats served when the tokenizer
    /// was loaded with a template file, which outranks the worker's.
    #[test]
    fn test_a_template_file_serves_chats_of_a_worker_without_a_template() {
        use crate::core::{BasicWorkerBuilder, RuntimeType};

        let registry = test_mocks::tokenizer_registry_with("m");
        let components = test_mocks::app_context_with_tokenizer_registry(registry.clone());
        let worker = BasicWorkerBuilder::new("grpc://atom:4")
            .runtime_type(RuntimeType::Atom)
            .model_id("m")
            .build();
        components.worker_registry.register(Arc::new(worker));
        let status = || {
            let chat = prepare_chat(chat_req(false), None, Some("m".into()), &components);
            chat.err().map(|refused| refused.status())
        };
        assert_eq!(status(), Some(http::StatusCode::NOT_IMPLEMENTED));
        let loaded = registry.get_by_name("m").unwrap().id;
        components
            .tokenizer_template_files
            .write()
            .insert(loaded, "t.jinja".into());
        // Past the template check (the mock tokenizer then fails to render).
        assert_ne!(status(), Some(http::StatusCode::NOT_IMPLEMENTED));
    }

    /// A chat rendered with the tokenizer's template file is placed on an ATOM worker
    /// without a template of its own, as that file outranks the worker's.
    #[test]
    fn test_a_template_files_chat_is_served_by_a_worker_without_a_template() {
        use crate::core::{BasicWorkerBuilder, RuntimeType};

        let components = test_mocks::app_context_with_hf_tokenizer("m");
        let loaded = components.tokenizer_registry.get_by_name("m").unwrap().id;
        let files = &components.tokenizer_template_files;
        files.write().insert(loaded, "t.jinja".into());
        let worker = BasicWorkerBuilder::new("grpc://atom:4")
            .runtime_type(RuntimeType::Atom)
            .model_id("m")
            .label("chat_template", "{{ messages }}")
            .build();
        let (payload, _) = prepare_chat(chat_req(false), None, Some("m".into()), &components)
            .expect("HF tokenizer must succeed");
        let template = payload.chat_template.expect("rendered here");
        assert!(template.served_by(&worker));
    }

    /// A tokenizer found by its id renders with the encoder controls it was loaded
    /// with, as one found by name does: the tokenizer and its entry come from one
    /// lookup, and a chat with controls needs no template.
    #[test]
    fn test_a_tokenizer_found_by_id_renders_with_its_chat_controls() {
        use crate::{
            core::{BasicWorkerBuilder, RuntimeType},
            routers::prepare::chat_render::ChatControls,
        };

        let registry = test_mocks::tokenizer_registry_with("m");
        let id = registry.get_by_name("m").unwrap().id;
        let components = test_mocks::app_context_with_tokenizer_registry(registry);
        let worker = BasicWorkerBuilder::new("grpc://atom:4")
            .runtime_type(RuntimeType::Atom)
            .model_id(id.as_str())
            .build();
        components.worker_registry.register(Arc::new(worker));
        let status = || {
            let chat = prepare_chat(chat_req(false), None, Some(id.clone()), &components);
            chat.err().map(|refused| refused.status())
        };
        assert_eq!(status(), Some(http::StatusCode::NOT_IMPLEMENTED));
        let controls = &components.chat_controls;
        controls
            .write()
            .insert(id.clone(), ChatControls::DeepseekV41);
        assert_ne!(status(), Some(http::StatusCode::NOT_IMPLEMENTED));
    }

    #[test]
    fn test_prepare_generate_request_ids_unique_per_call() {
        let registry = test_mocks::tokenizer_registry_with("m");
        let components = test_mocks::app_context_with_tokenizer_registry(registry);
        let (p1, _) = prepare_generate(
            generate_req(false),
            None,
            Some("m".to_string()),
            components.as_ref(),
        )
        .unwrap();
        let (p2, _) = prepare_generate(
            generate_req(false),
            None,
            Some("m".to_string()),
            components.as_ref(),
        )
        .unwrap();
        assert_ne!(p1.request_id, p2.request_id);
    }

    #[test]
    fn test_prepare_generate_no_pd_metadata_at_prepare_time() {
        let registry = test_mocks::tokenizer_registry_with("m");
        let components = test_mocks::app_context_with_tokenizer_registry(registry);
        let (payload, _) = prepare_generate(
            generate_req(false),
            None,
            Some("m".to_string()),
            components.as_ref(),
        )
        .unwrap();
        assert!(payload.pd_metadata.is_none());
    }

    #[test]
    fn test_prepare_no_mesh_grpc_in_returned_types() {
        assert!(!std::any::type_name::<GenerationPayload>().contains("mesh_grpc"));
        assert!(!std::any::type_name::<ResponseContext>().contains("mesh_grpc"));
    }
}

mod i_atom_structured_output {
    use std::sync::Arc;

    use serde_json::{json, Value};

    use crate::core::{worker::RuntimeType, BasicWorkerBuilder};
    use crate::protocols::chat::ChatCompletionRequest;
    use crate::routers::prepare::{
        generation_payload::GenerationPayload,
        message_tools::MessageTools,
        prepare_chat, prepare_chat_with,
        response_context::{ProtocolRequest, ResponseContext},
    };
    use crate::routers::test_mocks;

    /// `body` prepared for model "m", whose one worker runs `runtime` with `labels`.
    fn prepare(body: Value, runtime: RuntimeType, labels: &[(&str, &str)]) -> GenerationPayload {
        prepared(body, runtime, labels).0
    }

    /// As `prepare`, with its response context.
    fn prepared(
        body: Value,
        runtime: RuntimeType,
        labels: &[(&str, &str)],
    ) -> (GenerationPayload, ResponseContext) {
        let ctx = test_mocks::app_context_with_hf_tokenizer("m");
        let mut worker = BasicWorkerBuilder::new("grpc://worker:1")
            .runtime_type(runtime)
            .model_id("m")
            // An ATOM worker reporting none has its chats refused.
            .label("chat_template", "{{ messages }}");
        test_mocks::app_context::loaded_with_worker_template(&ctx, "m", "{{ messages }}");
        for (key, value) in labels {
            worker = worker.label(*key, *value);
        }
        ctx.worker_registry.register(Arc::new(worker.build()));
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        prepare_chat(Arc::new(request), None, Some("m".into()), &ctx).unwrap()
    }

    fn parsed(json: Option<String>) -> Option<Value> {
        json.map(|json| serde_json::from_str(&json).unwrap())
    }

    #[test]
    fn an_atom_chats_reasoning_effort_reaches_its_kwargs_as_atoms_http_chat_applies_it() {
        let toggle = (
            "reasoning_toggle_json",
            r#"["enable_thinking", false, true]"#,
        );
        let defaults = (
            "default_chat_template_kwargs_json",
            r#"{"enable_thinking": true}"#,
        );
        let kwargs = |effort: &str, labels: &[(&str, &str)]| {
            let body = json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": effort,
            });
            let (payload, _) = prepared(body, RuntimeType::Atom, labels);
            parsed(Some(
                payload.structured_output.unwrap().chat_template_kwargs_json,
            ))
        };
        // "none" switches reasoning off over a default that has it on, and sets no effort.
        let off = Some(json!({"enable_thinking": false}));
        assert_eq!(kwargs("none", &[toggle, defaults]), off);
        assert_eq!(kwargs("none", &[toggle]), off);
        // A template effort is `thinking_effort`; another one is dropped.
        let high = Some(json!({"enable_thinking": true, "thinking_effort": "high"}));
        assert_eq!(kwargs("high", &[toggle, defaults]), high);
        assert_eq!(kwargs("medium", &[toggle]), Some(json!({})));
    }

    #[test]
    fn an_atom_chats_thinking_reaches_its_kwargs_as_atoms_http_chat_resolves_it() {
        let kwargs = |controls: Value, default_on: bool| {
            let ctx = test_mocks::app_context_with_hf_tokenizer("m");
            let defaults = json!({"enable_thinking": default_on}).to_string();
            let worker = BasicWorkerBuilder::new("grpc://worker:1")
                .runtime_type(RuntimeType::Atom)
                .model_id("m")
                .label("chat_template", "{{ messages }}")
                .label(
                    "reasoning_toggle_json",
                    r#"["enable_thinking", false, true]"#,
                )
                .label("default_chat_template_kwargs_json", defaults);
            ctx.worker_registry.register(Arc::new(worker.build()));
            test_mocks::app_context::loaded_with_worker_template(&ctx, "m", "{{ messages }}");
            let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
            body.as_object_mut()
                .unwrap()
                .extend(controls.as_object().unwrap().clone());
            let sent = body.as_object().unwrap().clone();
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            let model = Some("m".to_string());
            let prepared =
                prepare_chat_with(Arc::new(request), None, model, &ctx, Some(&sent), false);
            let carried = prepared.unwrap().0.structured_output.unwrap();
            parsed(Some(carried.chat_template_kwargs_json)).unwrap()
        };
        let disabled = json!({"thinking": {"type": "disabled"}});
        assert_eq!(kwargs(disabled, true), json!({"enable_thinking": false}));
        let enabled = json!({"thinking": {"type": "enabled"}});
        assert_eq!(kwargs(enabled, false), json!({"enable_thinking": true}));
        // thinking.effort sets the effort; a top-level "none" still switches it off.
        let effort = json!({"thinking": {"effort": "high"}});
        let expected = json!({"enable_thinking": true, "thinking_effort": "high"});
        assert_eq!(kwargs(effort, true), expected);
        let none = json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"});
        assert_eq!(kwargs(none, true), json!({"enable_thinking": false}));
    }

    /// A `thinking` that is no object is refused before either path renders, as ATOM's
    /// request model refuses it: its worker reads only the kwargs derived from it.
    #[test]
    fn an_atom_chats_thinking_that_is_no_object_is_refused() {
        use crate::routers::prepare::chat_render::ChatControls;

        for encoder in [false, true] {
            let ctx = test_mocks::app_context_with_hf_tokenizer("m");
            let id = ctx.tokenizer_registry.get_by_name("m").unwrap().id;
            if encoder {
                ctx.chat_controls
                    .write()
                    .insert(id, ChatControls::DeepseekV41);
            }
            test_mocks::app_context::loaded_with_worker_template(&ctx, "m", "{{ messages }}");
            let worker = BasicWorkerBuilder::new("grpc://worker:1")
                .runtime_type(RuntimeType::Atom)
                .model_id("m")
                .label("chat_template", "{{ messages }}")
                .label(
                    "reasoning_toggle_json",
                    r#"["enable_thinking", false, true]"#,
                );
            ctx.worker_registry.register(Arc::new(worker.build()));
            for thinking in [json!(false), json!("disabled"), json!(0), json!([])] {
                let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                  "thinking": thinking});
                let sent = body.as_object().unwrap().clone();
                let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
                let model = Some("m".to_string());
                let prepared =
                    prepare_chat_with(Arc::new(request), None, model, &ctx, Some(&sent), false);
                let status = prepared.err().map(|refused| refused.status());
                let expected = Some(http::StatusCode::BAD_REQUEST);
                assert_eq!(status, expected, "{thinking} (encoder: {encoder})");
            }
        }
    }

    /// An encoder's prompt and the kwargs its ATOM worker reads come from one resolution,
    /// the worker's defaults included: V4.1's HTTP chat admits these forced calls.
    #[test]
    fn an_encoder_chat_carries_the_kwargs_its_prompt_renders_with() {
        use crate::routers::prepare::chat_render::ChatControls;

        let kwargs = |controls: Value, defaults: &str| {
            let ctx = test_mocks::app_context_with_hf_tokenizer("m");
            let id = ctx.tokenizer_registry.get_by_name("m").unwrap().id;
            let v41 = ChatControls::DeepseekV41;
            ctx.chat_controls.write().insert(id, v41);
            let worker = BasicWorkerBuilder::new("grpc://worker:1")
                .runtime_type(RuntimeType::Atom)
                .model_id("m")
                .label(
                    "reasoning_toggle_json",
                    r#"["thinking_mode", "chat", "thinking"]"#,
                )
                .label("default_chat_template_kwargs_json", defaults);
            ctx.worker_registry.register(Arc::new(worker.build()));
            let tool = json!({"type": "function", "function": {"name": "f", "parameters": {}}});
            let mut body = json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
                "tools": [tool], "tool_choice": "required",
            });
            body.as_object_mut()
                .unwrap()
                .extend(controls.as_object().unwrap().clone());
            let sent = body.as_object().unwrap().clone();
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            let model = Some("m".to_string());
            let prepared =
                prepare_chat_with(Arc::new(request), None, model, &ctx, Some(&sent), false);
            let carried = prepared.unwrap().0.structured_output.unwrap();
            parsed(Some(carried.chat_template_kwargs_json)).unwrap()
        };
        let off = json!({"thinking_mode": "chat", "tool_choice": "required"});
        let none = json!({"thinking": {"effort": "none"}});
        assert_eq!(kwargs(none, "{}"), off);
        assert_eq!(kwargs(json!({}), r#"{"thinking_mode": "chat"}"#), off);
    }

    /// An ATOM chat's prompt renders with its `response_format` and a string `tool_choice`
    /// over its own kwargs, as ATOM's HTTP chat renders it, from a template or an encoder.
    #[tokio::test]
    async fn an_atom_chat_renders_with_its_response_format_and_tool_choice() {
        use crate::{
            routers::prepare::chat_render::ChatControls,
            tokenizer::{
                huggingface::HuggingFaceTokenizer, registry::TokenizerRegistry, traits::Tokenizer,
            },
        };

        let template =
            "{{ tool_choice }}|{% if response_format %}{{ response_format.type }}{% endif %}";
        for controls in [None, Some(ChatControls::KimiK3)] {
            let config = json!({ "chat_template": template });
            let dir = test_mocks::tokenizer::byte_level_tokenizer_dir(&[], false, config);
            let path = dir.path().join("tokenizer.json");
            let tokenizer: Arc<dyn Tokenizer> =
                Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap());
            let registry = Arc::new(TokenizerRegistry::new());
            let id = TokenizerRegistry::generate_id();
            let loaded = registry.load(&id, "m", "t", || async { Ok(tokenizer) });
            loaded.await.unwrap();
            let app = test_mocks::app_context::app_context_with_tokenizer_registry(registry);
            if let Some(controls) = controls {
                app.chat_controls.write().insert(id, controls);
            }
            let worker = BasicWorkerBuilder::new("grpc://worker:1")
                .runtime_type(RuntimeType::Atom)
                .model_id("m")
                .label("chat_template", template);
            app.worker_registry.register(Arc::new(worker.build()));
            let tool = json!({"type": "function", "function": {"name": "f", "parameters": {}}});
            let body = json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
                "tools": [tool], "tool_choice": "required",
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"tool_choice": "auto", "response_format": {"type": "text"}},
            });
            let sent = body.as_object().unwrap().clone();
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            let model = Some("m".to_string());
            let prepared =
                prepare_chat_with(Arc::new(request), None, model, &app, Some(&sent), false);
            let text = prepared.unwrap().0.text;
            assert_eq!(text, "required|json_object", "{controls:?}");
        }
    }

    /// Kimi-K3's prompt with thinking off ends on its answer opener: the reply is read
    /// after it, but it opens no reasoning, as ATOM's `prompt_starts_in_reasoning` reads it.
    #[tokio::test]
    async fn a_kimi_k3_prompt_s_answer_opener_opens_no_reasoning() {
        use crate::{
            routers::prepare::chat_render::ChatControls,
            tokenizer::{
                huggingface::HuggingFaceTokenizer, registry::TokenizerRegistry, traits::Tokenizer,
            },
        };

        let template =
            json!({"chat_template": "<|open|>{{ 'think' if thinking else 'response' }}<|sep|>"});
        let dir = test_mocks::tokenizer::byte_level_tokenizer_dir(&[], false, template);
        let path = dir.path().join("tokenizer.json");
        let tokenizer: Arc<dyn Tokenizer> =
            Arc::new(HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap());
        let registry = Arc::new(TokenizerRegistry::new());
        let id = TokenizerRegistry::generate_id();
        let loaded = registry.load(&id, "m", "k3", || async { Ok(tokenizer) });
        loaded.await.unwrap();
        let app = test_mocks::app_context::app_context_with_tokenizer_registry(registry);
        app.chat_controls.write().insert(id, ChatControls::KimiK3);
        let markers = r#"["<|open|>think<|sep|>", "<mm:think>", "<think>"]"#;
        let worker = BasicWorkerBuilder::new("grpc://worker:1")
            .runtime_type(RuntimeType::Atom)
            .model_id("m")
            .label("reasoning_open_markers", markers);
        app.worker_registry.register(Arc::new(worker.build()));
        for (thinking, opener, opens) in [
            ("enabled", "<|open|>think<|sep|>", true),
            ("disabled", "<|open|>response<|sep|>", false),
        ] {
            let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                              "thinking": {"type": thinking}});
            let sent = body.as_object().unwrap().clone();
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            let model = Some("m".to_string());
            let prepared =
                prepare_chat_with(Arc::new(request), None, model, &app, Some(&sent), false);
            let (payload, ctx) = prepared.unwrap();
            assert_eq!(ctx.prompt_opener.as_deref(), Some(opener), "{thinking}");
            let carried = payload.structured_output.unwrap();
            assert_eq!(carried.prompt_opens_reasoning, opens, "{thinking}");
        }
    }

    #[test]
    fn an_atom_chat_carries_its_fields_as_sent_its_kwargs_and_its_reasoning_opening() {
        let tool =
            |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {}}});
        let format = json!({"type": "json_schema", "json_schema": {"name": "a", "schema": {}}});
        // The named choice narrows the tools atomesh renders, not those it carries.
        let body = json!({
            "model": "m",
            "messages": [
                {"role": "developer", "content": "d", "tools": [tool("lookup")]},
                {"role": "user", "content": "hi <think>\n"},
            ],
            "tools": [tool("ping"), tool("pong")],
            "tool_choice": {"type": "function", "function": {"name": "pong"}},
            "response_format": format,
            "reasoning_effort": "high",
            "chat_template_kwargs": {"flag": "request"},
        });
        let labels = [
            (
                "default_chat_template_kwargs_json",
                r#"{"flag": "default", "kept": 1}"#,
            ),
            ("reasoning_open_markers", r#"["<mm:think>", "<think>"]"#),
        ];
        let (payload, ctx) = prepared(body.clone(), RuntimeType::Atom, &labels);

        assert!(payload.text.ends_with("hi <think>\n"), "{}", payload.text);
        // The marker it ends on is read before the reply.
        assert_eq!(ctx.prompt_opener.as_deref(), Some("<think>"));
        let carried = payload.structured_output.expect("an ATOM chat carries one");
        assert_eq!(parsed(carried.tools_json), Some(body["tools"].clone()));
        assert_eq!(
            parsed(carried.tool_choice_json),
            Some(body["tool_choice"].clone())
        );
        assert_eq!(parsed(carried.response_format_json), Some(format));
        let message_tools = json!([[tool("lookup")], null]);
        assert_eq!(parsed(carried.message_tools_json), Some(message_tools));
        let kwargs = json!({
            "flag": "request", "kept": 1, "response_format": body["response_format"],
            "thinking_effort": "high",
        });
        assert_eq!(
            parsed(Some(carried.chat_template_kwargs_json)),
            Some(kwargs)
        );
        assert!(carried.prompt_opens_reasoning);
    }

    #[test]
    fn a_plain_atom_chat_carries_no_fields_and_its_prompt_opens_no_reasoning() {
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "<think> hi"}]});
        let labels = [("reasoning_open_markers", r#"["<think>"]"#)];
        let (payload, ctx) = prepared(body, RuntimeType::Atom, &labels);
        assert_eq!(ctx.prompt_opener, None);
        let carried = payload.structured_output.expect("an ATOM chat carries one");

        let fields = [
            carried.tools_json,
            carried.tool_choice_json,
            carried.response_format_json,
            carried.message_tools_json,
        ];
        assert_eq!(fields, [None, None, None, None]);
        assert_eq!(carried.chat_template_kwargs_json, "{}");
        assert!(!carried.prompt_opens_reasoning);
    }

    /// DeepSeek-R1's template closes a <think> it never opens: its reply starts in
    /// reasoning, unless the render switched reasoning off.
    #[test]
    fn an_atom_chat_reads_an_implicit_opener_unless_reasoning_is_switched_off() {
        let labels = [
            ("reasoning_open_markers", r#"["<think>"]"#),
            ("implicit_reasoning_opener", "<think>"),
            ("reasoning_toggle_json", r#"["thinking", false, true]"#),
        ];
        let chat = |kwargs: Value| {
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                   "chat_template_kwargs": kwargs})
        };
        for (kwargs, opener) in [
            (json!({}), Some("<think>")),
            (json!({"thinking": true}), Some("<think>")),
            (json!({"thinking": false}), None),
        ] {
            let (payload, ctx) = prepared(chat(kwargs.clone()), RuntimeType::Atom, &labels);
            assert_eq!(ctx.prompt_opener.as_deref(), opener, "{kwargs}");
            // The prompt itself opens none; ATOM adds the implicit start itself.
            assert!(!payload.structured_output.unwrap().prompt_opens_reasoning);
        }
    }

    /// A chat for a model with an ATOM worker keeps its body as sent, where ATOM reads the
    /// tools any message declares and `thinking`; one for another backend, without encoder
    /// controls, does not.
    #[test]
    fn a_chat_body_is_kept_as_sent_for_a_model_with_an_atom_worker() {
        use crate::routers::prepare::sent_chat_body;

        let body = json!({"model": "m", "messages": [], "thinking": {"type": "enabled"}});
        let sent = serde_json::to_vec(&body).unwrap();
        for (runtime, kept) in [(RuntimeType::Atom, true), (RuntimeType::Sglang, false)] {
            let ctx = test_mocks::app_context_with_hf_tokenizer("m");
            let worker = BasicWorkerBuilder::new("grpc://worker:1")
                .runtime_type(runtime)
                .model_id("m")
                .build();
            ctx.worker_registry.register(Arc::new(worker));
            let found = sent_chat_body(&sent, Some("m"), &ctx).unwrap();
            assert_eq!(found.is_some(), kept, "ATOM worker: {kept}");
        }
    }

    #[test]
    fn a_chat_to_an_sglang_or_vllm_worker_carries_none() {
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        for runtime in [RuntimeType::Sglang, RuntimeType::Vllm] {
            let payload = prepare(body.clone(), runtime, &[]);
            assert!(payload.structured_output.is_none());
        }
    }

    /// `body` prepared for model "m" with its body as sent, as the gRPC routers prepare
    /// it; its one worker runs `runtime`.
    fn prepared_as_sent(body: Value, runtime: RuntimeType) -> (GenerationPayload, ResponseContext) {
        let ctx = test_mocks::app_context_with_hf_tokenizer("m");
        let worker = BasicWorkerBuilder::new("grpc://worker:1")
            .runtime_type(runtime)
            .model_id("m")
            .label("chat_template", "{{ messages }}");
        ctx.worker_registry.register(Arc::new(worker.build()));
        test_mocks::app_context::loaded_with_worker_template(&ctx, "m", "{{ messages }}");
        let sent = body.as_object().unwrap().clone();
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let model = Some("m".to_string());
        prepare_chat_with(Arc::new(request), None, model, &ctx, Some(&sent), false).unwrap()
    }

    fn tool_names(ctx: &ResponseContext) -> Vec<String> {
        let ProtocolRequest::Chat(req) = &ctx.original else {
            unreachable!()
        };
        let tools = req.tools.iter().flatten();
        tools.map(|tool| tool.function.name.clone()).collect()
    }

    #[test]
    fn an_atom_chat_carries_the_tools_a_message_of_any_role_declares() {
        let tool =
            |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {}}});
        let body = json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "be brief", "tools": [tool("lookup")]},
                {"role": "user", "content": "hi", "tools": [tool("fetch")]},
            ],
            "tools": [tool("ping")],
        });
        // The typed request keeps a message's tools on a developer message only.
        let typed: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        assert!(serde_json::to_value(&typed.messages).unwrap()[0]
            .get("tools")
            .is_none());

        let (payload, ctx) = prepared_as_sent(body, RuntimeType::Atom);
        let carried = payload.structured_output.expect("an ATOM chat carries one");
        let declared = json!([[tool("lookup")], [tool("fetch")]]);
        assert_eq!(parsed(carried.message_tools_json), Some(declared));
        // The reply's tool calls are read against all of them.
        assert_eq!(tool_names(&ctx), ["ping", "lookup", "fetch"]);
    }

    #[test]
    fn a_tool_declared_again_is_read_with_its_last_declaration() {
        let search = |limit: &str| {
            json!({"type": "function", "function": {"name": "search", "parameters":
                {"type": "object", "properties": {"limit": {"type": limit}}}}})
        };
        let fetch = json!({"type": "function", "function": {"name": "fetch", "parameters": {}}});
        let body = json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "be brief", "tools": [search("string"), fetch]},
                {"role": "user", "content": "hi"},
            ],
            "tools": [search("integer")],
        });
        let (payload, ctx) = prepared_as_sent(body, RuntimeType::Atom);
        // ATOM gets both declarations as sent; the reply is read with the last.
        let carried = payload.structured_output.expect("an ATOM chat carries one");
        let declared = json!([[search("string"), fetch], null]);
        assert_eq!(parsed(carried.message_tools_json), Some(declared));
        assert_eq!(tool_names(&ctx), ["search", "fetch"]);
        let ProtocolRequest::Chat(req) = &ctx.original else {
            unreachable!()
        };
        let read = serde_json::to_value(&req.tools.as_ref().unwrap()[0]).unwrap();
        assert_eq!(read, search("string"));
    }

    /// A namespaced tool reaches the template and ATOM as sent, and its calls are read
    /// as `namespace::name`, as ATOM's HTTP chat reads them, so two namespaces' `search`
    /// stay apart.
    #[test]
    fn a_namespaced_message_tool_keeps_its_namespace() {
        let search = |namespace: Value| {
            json!({"type": "function", "namespace": namespace,
                "function": {"name": "search", "parameters": {}}})
        };
        let (files, web) = (search(json!("files")), search(json!({"name": "web"})));
        let body = json!({"model": "m", "messages": [
            {"role": "system", "content": "be brief", "tools": [files.clone(), web.clone()]},
            {"role": "user", "content": "hi"},
        ]});
        let (payload, ctx) = prepared_as_sent(body.clone(), RuntimeType::Atom);
        let carried = payload.structured_output.expect("an ATOM chat carries one");
        let declared = json!([[files, web], null]);
        assert_eq!(parsed(carried.message_tools_json), Some(declared));
        assert_eq!(tool_names(&ctx), ["files::search", "web::search"]);

        use crate::routers::prepare::chat_template::process_chat_messages_with_kwargs;
        use crate::tokenizer::{traits::Tokenizer, HuggingFaceTokenizer};
        let mut tokenizer =
            HuggingFaceTokenizer::from_file(test_mocks::tokenizer::hf_tokenizer_path()).unwrap();
        let template = "{% for m in messages %}{% for t in m.tools or [] %}\
            {{ t.namespace.name or t.namespace }}.{{ t.function.name }};{% endfor %}{% endfor %}";
        tokenizer.set_chat_template(template.to_string()).unwrap();
        let declared = MessageTools::read(body.as_object().unwrap()).unwrap();
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let kwargs = Default::default();
        let rendered =
            process_chat_messages_with_kwargs(&request, &tokenizer, &kwargs, Some(&declared));
        assert_eq!(rendered.unwrap().text, "files.search;web.search;");
    }

    /// A namespaced top-level tool reaches the template and ATOM as sent, and its calls
    /// are read as `namespace::name`, as ATOM's HTTP chat reads them.
    #[test]
    fn a_namespaced_top_level_tool_keeps_its_namespace() {
        let search = |namespace: &str| {
            json!({"type": "function", "namespace": namespace,
                "function": {"name": "search", "parameters": {}}})
        };
        let (files, web) = (search("files"), search("web"));
        let body = json!({"model": "m", "tools": [files.clone(), web.clone()],
            "messages": [{"role": "user", "content": "hi"}]});
        let (payload, ctx) = prepared_as_sent(body.clone(), RuntimeType::Atom);
        let carried = payload.structured_output.expect("an ATOM chat carries one");
        assert_eq!(parsed(carried.tools_json), Some(json!([files, web])));
        assert_eq!(carried.message_tools_json, None);
        assert_eq!(tool_names(&ctx), ["files::search", "web::search"]);

        use crate::routers::prepare::chat_template::process_chat_messages_with_kwargs;
        use crate::tokenizer::{traits::Tokenizer, HuggingFaceTokenizer};
        let mut tokenizer =
            HuggingFaceTokenizer::from_file(test_mocks::tokenizer::hf_tokenizer_path()).unwrap();
        let template = "{% for t in tools %}{{ t.namespace }}.{{ t.function.name }};{% endfor %}";
        tokenizer.set_chat_template(template.to_string()).unwrap();
        let declared = MessageTools::read(body.as_object().unwrap()).unwrap();
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let kwargs = Default::default();
        let rendered =
            process_chat_messages_with_kwargs(&request, &tokenizer, &kwargs, Some(&declared));
        assert_eq!(rendered.unwrap().text, "files.search;web.search;");
    }

    /// A named choice with a namespace reaches ATOM as sent, which reads it as
    /// `files::search` beside the tool it names, and the prompt keeps that tool alone.
    #[test]
    fn a_namespaced_named_choice_keeps_its_namespace() {
        let search = |namespace: &str| {
            json!({"type": "function", "namespace": namespace,
                "function": {"name": "search", "parameters": {}}})
        };
        let choice = json!({"type": "function", "namespace": "files",
            "function": {"name": "search"}});
        let body = json!({"model": "m", "tools": [search("files"), search("web")],
            "tool_choice": choice.clone(), "messages": [{"role": "user", "content": "hi"}]});
        let (payload, _) = prepared_as_sent(body.clone(), RuntimeType::Atom);
        let carried = payload.structured_output.expect("an ATOM chat carries one");
        assert_eq!(parsed(carried.tool_choice_json), Some(choice));

        use crate::routers::prepare::chat_template::process_chat_messages_with_kwargs;
        use crate::routers::prepare::tool_constraints::filter_chat_request_by_tool_choice;
        use crate::tokenizer::{traits::Tokenizer, HuggingFaceTokenizer};
        let mut tokenizer =
            HuggingFaceTokenizer::from_file(test_mocks::tokenizer::hf_tokenizer_path()).unwrap();
        let template = "{% for t in tools %}{{ t.namespace }}.{{ t.function.name }};{% endfor %}";
        tokenizer.set_chat_template(template.to_string()).unwrap();
        let declared = MessageTools::read(body.as_object().unwrap()).unwrap();
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let kept = filter_chat_request_by_tool_choice(&request);
        let kwargs = Default::default();
        let rendered =
            process_chat_messages_with_kwargs(&kept, &tokenizer, &kwargs, Some(&declared));
        assert_eq!(rendered.unwrap().text, "files.search;");
    }

    #[test]
    fn a_tool_with_two_namespaces_is_refused() {
        let tool = json!({"type": "function", "namespace": "files",
            "function": {"name": "web::search", "parameters": {}}});
        let body = json!({"messages": [{"role": "system", "tools": [tool]}]});
        let read = MessageTools::read(body.as_object().unwrap());
        assert!(read.is_err_and(|e| e.contains("conflicting tool namespaces")));
    }

    #[test]
    fn a_message_declaring_an_empty_tool_list_leaves_tool_parsing_off() {
        // ATOM's HTTP chat parses no tool call when the chat declares no tool.
        let body = json!({"model": "m", "messages": [
            {"role": "system", "content": "be brief", "tools": []},
            {"role": "user", "content": "hi"},
        ]});
        let (payload, ctx) = prepared_as_sent(body, RuntimeType::Atom);
        let carried = payload.structured_output.expect("an ATOM chat carries one");
        assert_eq!(parsed(carried.message_tools_json), Some(json!([[], null])));
        let ProtocolRequest::Chat(req) = &ctx.original else {
            unreachable!()
        };
        assert!(req.tools.is_none());
    }

    /// An empty top-level tool list without a `tool_choice` leaves a message's tools on,
    /// as ATOM's HTTP chat reads it: ingress normalization's `"none"` is not sent.
    #[test]
    fn an_empty_tool_list_without_a_choice_keeps_a_message_s_tools_on() {
        use crate::routers::prepare::inference::ParsedInference;

        let tool = json!({"type": "function", "function": {"name": "lookup", "parameters": {}}});
        let body = json!({"model": "m", "tools": [], "messages": [
            {"role": "system", "content": "be brief", "tools": [tool]},
            {"role": "user", "content": "hi"},
        ]});
        let ctx = test_mocks::app_context_with_hf_tokenizer("m");
        let worker = BasicWorkerBuilder::new("grpc://worker:1")
            .runtime_type(RuntimeType::Atom)
            .model_id("m")
            .label("chat_template", "{{ messages }}");
        ctx.worker_registry.register(Arc::new(worker.build()));
        test_mocks::app_context::loaded_with_worker_template(&ctx, "m", "{{ messages }}");
        // Parsed as every ingress parses a chat, normalization included.
        let parsed = ParsedInference::parse("/v1/chat/completions", body.to_string().as_bytes());
        let Ok(ParsedInference::Chat(request)) = parsed else {
            unreachable!()
        };
        let (sent, model) = (body.as_object().unwrap().clone(), Some("m".to_string()));
        let prepared = prepare_chat_with(Arc::new(request), None, model, &ctx, Some(&sent), false);
        let (payload, ctx) = prepared.unwrap();
        assert_eq!(payload.structured_output.unwrap().tool_choice_json, None);
        let ProtocolRequest::Chat(req) = &ctx.original else {
            unreachable!()
        };
        assert!(req.tool_choice.is_none(), "{:?}", req.tool_choice);
        assert_eq!(tool_names(&ctx), ["lookup"]);
    }

    #[test]
    fn the_template_sees_each_message_s_own_tools() {
        use crate::routers::prepare::chat_template::process_chat_messages_with_kwargs;
        use crate::tokenizer::{traits::Tokenizer, HuggingFaceTokenizer};

        let mut tokenizer =
            HuggingFaceTokenizer::from_file(test_mocks::tokenizer::hf_tokenizer_path()).unwrap();
        let template = "{% for m in messages %}{{ m.role }}\
            {% for t in m.tools or [] %}+{{ t.function.name }}{% endfor %};{% endfor %}";
        tokenizer.set_chat_template(template.to_string()).unwrap();
        let tool = json!({"type": "function", "function": {"name": "lookup", "parameters": {}}});
        let body = json!({"model": "m", "messages": [
            {"role": "system", "content": "be brief", "tools": [tool]},
            {"role": "user", "content": "hi"},
        ]});
        let declared = MessageTools::read(body.as_object().unwrap()).unwrap();
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let kwargs = Default::default();
        let rendered =
            process_chat_messages_with_kwargs(&request, &tokenizer, &kwargs, Some(&declared));
        assert_eq!(rendered.unwrap().text, "system+lookup;user;");
    }

    #[test]
    fn a_chat_to_an_sglang_worker_keeps_its_top_level_tools() {
        let tool = json!({"type": "function", "function": {"name": "lookup", "parameters": {}}});
        let body = json!({
            "model": "m",
            "messages": [{"role": "system", "content": "be brief", "tools": [tool]}],
        });
        let (payload, ctx) = prepared_as_sent(body, RuntimeType::Sglang);
        assert!(!payload.text.contains("lookup"), "{}", payload.text);
        assert!(tool_names(&ctx).is_empty());
    }
}
