// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors

//! Chat prefix completion, as ATOM's `prefix_completion.py` serves it on
//! `/beta/chat/completions` (DeepSeek's beta contract): the last message is
//! an assistant message with `prefix: true`, the model's reply begins with
//! its `content` (in thinking mode, `reasoning_content` begins the chain of
//! thought), and the response carries only what the model adds.
//!
//! The prompt is the render of every earlier message -- which ends by
//! opening an assistant turn, as for any chat -- with the prefix appended, so
//! no template or encoder is asked to render a partial turn.

use serde_json::Value;

use super::{
    chat_render::{ChatControls, K3_RESPONSE_OPEN, K3_THINK_OPEN},
    response_context::THINK_OPEN,
};

/// DeepSeek-V4.1's image placeholder, which its `process_image_messages`
/// refuses in a message's text.
const V41_IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

/// The start of the assistant turn the model is asked to continue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AssistantPrefix {
    pub content: String,
    pub reasoning_content: Option<String>,
}

/// The trailing `prefix: true` assistant message of a chat's `messages` (as
/// sent), checked as `take_assistant_prefix` checks it, or `None` where no
/// message asks for prefix completion. Its text is joined as the render joins
/// a message's (DeepSeek-V4.1's encoder: a blank line apart).
pub(crate) fn take_assistant_prefix(
    messages: &[Value],
    controls: Option<ChatControls>,
) -> Result<Option<AssistantPrefix>, String> {
    let mut flagged = Vec::new();
    for (i, message) in messages.iter().enumerate() {
        match message.get("prefix") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => {}
            Some(Value::Bool(true)) => flagged.push(i),
            Some(_) => return Err("'prefix' must be a boolean".into()),
        }
    }
    if flagged.is_empty() {
        return Ok(None);
    }
    let role = |m: &Value| m.get("role").and_then(Value::as_str).map(str::to_string);
    let last = &messages[messages.len() - 1];
    if flagged != [messages.len() - 1] || role(last).as_deref() != Some("assistant") {
        return Err(
            "'prefix' may be set only on the last message, which must be an assistant message"
                .into(),
        );
    }
    if messages.len() < 2 || role(&messages[messages.len() - 2]).as_deref() == Some("assistant") {
        return Err("an assistant prefix must follow a user, system or tool message".into());
    }
    if last
        .get("tool_calls")
        .is_some_and(|calls| !calls.is_null() && calls.as_array().is_none_or(|c| !c.is_empty()))
    {
        return Err("an assistant prefix cannot carry tool_calls".into());
    }
    let reasoning_content = match last.get("reasoning_content") {
        None | Some(Value::Null) => None,
        Some(Value::String(r)) => Some(r.clone()),
        Some(_) => return Err("an assistant prefix's reasoning_content must be a string".into()),
    };
    let v41 = controls == Some(ChatControls::DeepseekV41);
    let content = match last.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => {
            let texts = parts
                .iter()
                .map(|part| match part.get("type").and_then(Value::as_str) {
                    Some("text") => Some(part.get("text").and_then(Value::as_str).unwrap_or("")),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
                .ok_or("an assistant prefix may contain only text")?;
            texts.join(if v41 { "\n\n" } else { "\n" })
        }
        _ => String::new(),
    };
    if v41 {
        let placeholder = |text: &str| text.contains(V41_IMAGE_PLACEHOLDER);
        if placeholder(&content) || reasoning_content.as_deref().is_some_and(placeholder) {
            return Err(format!(
                "Message content contains image special token '{V41_IMAGE_PLACEHOLDER}'. \
                 Images should be provided as image content blocks."
            ));
        }
    }
    Ok(Some(AssistantPrefix {
        content,
        reasoning_content,
    }))
}

/// A continued prompt and how its reply reads.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Continued {
    pub prompt: String,
    /// The opener the reply is read after, as for an ordinary chat: Kimi-K3's
    /// answer channel where the prefix began the answer there.
    pub opener: Option<String>,
    /// The prefix began an unframed answer: the reply is all answer, a think
    /// marker in it the model's own words (`ReasoningChannel.answer_started`),
    /// so it is read without the reasoning parser.
    pub answer_started: bool,
}

/// `prefix` appended to a `prompt` that has just opened the assistant turn,
/// ending on `opener` (`continue_prompt`). A content prefix in a reply that
/// begins in reasoning has the channel closed empty first; a format that
/// frames the answer in a channel of its own (Kimi-K3) has it opened.
pub(crate) fn continue_prompt(
    prompt: String,
    opener: Option<String>,
    prefix: &AssistantPrefix,
) -> Result<Continued, String> {
    let closer = match opener.as_deref() {
        Some(THINK_OPEN) => Some("</think>"),
        Some(K3_THINK_OPEN) => Some("<|close|>think<|sep|>"),
        _ => None,
    };
    let Some(closer) = closer else {
        if prefix.reasoning_content.is_some() {
            return Err(
                "reasoning_content in an assistant prefix requires thinking mode, \
                 in which the reply begins in the reasoning channel"
                    .into(),
            );
        }
        let answer_started = !prefix.content.is_empty() && opener.is_none();
        return Ok(Continued {
            prompt: prompt + &prefix.content,
            opener,
            answer_started,
        });
    };
    let reasoning = prefix.reasoning_content.as_deref().unwrap_or("");
    if prefix.reasoning_content.is_some() && prefix.content.is_empty() {
        return Ok(Continued {
            prompt: prompt + reasoning,
            opener,
            answer_started: false,
        });
    }
    if opener.as_deref() == Some(K3_THINK_OPEN) {
        return Ok(Continued {
            prompt: format!(
                "{prompt}{reasoning}{closer}{K3_RESPONSE_OPEN}{}",
                prefix.content
            ),
            opener: Some(K3_RESPONSE_OPEN.to_string()),
            answer_started: false,
        });
    }
    Ok(Continued {
        prompt: format!("{prompt}{reasoning}{closer}{}", prefix.content),
        opener: None,
        answer_started: true,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn prefix(content: &str, reasoning: Option<&str>) -> AssistantPrefix {
        AssistantPrefix {
            content: content.into(),
            reasoning_content: reasoning.map(str::to_string),
        }
    }

    #[test]
    fn the_trailing_prefix_message_is_taken_as_the_server_takes_it() {
        let user = json!({"role": "user", "content": "q"});
        let take = |last: Value, controls| take_assistant_prefix(&[user.clone(), last], controls);
        assert_eq!(
            take(json!({"role": "assistant", "content": "a"}), None),
            Ok(None)
        );
        let parts = json!({"role": "assistant", "prefix": true, "reasoning_content": "r",
            "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]});
        assert_eq!(
            take(parts.clone(), None),
            Ok(Some(prefix("a\nb", Some("r"))))
        );
        let v41 = Some(ChatControls::DeepseekV41);
        assert_eq!(take(parts, v41), Ok(Some(prefix("a\n\nb", Some("r")))));
        for (last, refusal) in [
            (
                json!({"role": "assistant", "prefix": "yes"}),
                "must be a boolean",
            ),
            (
                json!({"role": "user", "prefix": true}),
                "only on the last message",
            ),
            (
                json!({"role": "assistant", "prefix": true, "tool_calls": [{}]}),
                "cannot carry tool_calls",
            ),
            (
                json!({"role": "assistant", "prefix": true, "content": [{"type": "image_url"}]}),
                "only text",
            ),
        ] {
            assert!(take(last, None).unwrap_err().contains(refusal));
        }
        let two = [
            json!({"role": "assistant", "content": "a"}),
            json!({"role": "assistant", "prefix": true, "content": "b"}),
        ];
        assert!(take_assistant_prefix(&two, None).is_err());
    }

    #[test]
    fn a_prefix_continues_the_prompt_in_the_channel_it_begins() {
        let k3_think = Some(K3_THINK_OPEN.to_string());
        let think = Some(THINK_OPEN.to_string());
        let k3_response = Some(K3_RESPONSE_OPEN.to_string());
        let cases = [
            // Thinking off: the content continues; reasoning cannot.
            (None, prefix("Hi", None), Some(("P|Hi", None, true))),
            (
                k3_response.clone(),
                prefix("Hi", None),
                Some(("P|Hi", k3_response.as_deref(), false)),
            ),
            (None, prefix("", None), Some(("P|", None, false))),
            (None, prefix("", Some("r")), None),
            // Thinking on: reasoning alone continues the chain of thought...
            (
                think.clone(),
                prefix("", Some("r")),
                Some(("P|r", think.as_deref(), false)),
            ),
            // ...content closes it first, and K3 opens its answer channel.
            (
                think.clone(),
                prefix("Hi", Some("r")),
                Some(("P|r</think>Hi", None, true)),
            ),
            (
                k3_think.clone(),
                prefix("Hi", None),
                Some((
                    "P|<|close|>think<|sep|><|open|>response<|sep|>Hi",
                    k3_response.as_deref(),
                    false,
                )),
            ),
        ];
        for (opener, prefix, expected) in cases {
            let got = continue_prompt("P|".into(), opener, &prefix).ok();
            let expected = expected.map(|(prompt, opener, answer_started)| Continued {
                prompt: prompt.into(),
                opener: opener.map(str::to_string),
                answer_started,
            });
            assert_eq!(got, expected, "{prefix:?}");
        }
    }
}
