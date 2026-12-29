// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 ATOM Project Contributors
//! What both chat renderers read a reply with: a piece of a literal answer
//! (`read_piece`), and whether a forced tool choice held it to a JSON schema
//! (`uses_json_schema`).

use crate::{
    protocols::common::{ToolChoice, ToolChoiceValue},
    reasoning_parser::{ParseError, ParserResult, ReasoningParser},
    routers::prepare::dialect::ForcedToolChoice,
};

/// `piece` read by `parser`. Out of the reasoning the prompt opened, a `literal` answer is
/// read as written: the parser reads the piece that closes it only up to its closer.
pub(super) fn read_piece(
    parser: &mut dyn ReasoningParser,
    piece: &str,
    literal: bool,
) -> Result<ParserResult, ParseError> {
    if !literal {
        return parser.parse_reasoning_streaming_incremental(piece);
    }
    if !parser.is_in_reasoning() {
        return Ok(ParserResult::normal(piece.to_string()));
    }
    let mut read = ParserResult::default();
    // A char at a time, so that nothing past the closer is parsed.
    for (at, c) in piece.char_indices() {
        let end = at + c.len_utf8();
        let step = parser.parse_reasoning_streaming_incremental(&piece[at..end])?;
        read.normal_text += &step.normal_text;
        read.reasoning_text += &step.reasoning_text;
        if !parser.is_in_reasoning() {
            read.normal_text += &piece[end..];
            break;
        }
    }
    Ok(read)
}

/// Whether the reply to `tool_choice` is the JSON the router held a forced choice to.
pub(super) fn uses_json_schema(tool_choice: &Option<ToolChoice>, forced: ForcedToolChoice) -> bool {
    let forces = match tool_choice {
        Some(ToolChoice::Function { .. }) => true,
        Some(ToolChoice::Value(ToolChoiceValue::Required)) => true,
        Some(ToolChoice::AllowedTools { mode, .. }) => mode == "required",
        _ => false,
    };
    forces && forced == ForcedToolChoice::RouterJsonSchema
}
