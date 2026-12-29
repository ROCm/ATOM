//! Resolve reasoning and tool parsers from their factories by model name or
//! by an explicit configured parser name (with fallback warnings).

use tracing::warn;

use crate::reasoning_parser::{
    ParserFactory as ReasoningParserFactory, PooledParser as ReasoningPooledParser, ReasoningParser,
};

pub(crate) fn check_reasoning_parser_availability(
    reasoning_parser_factory: &ReasoningParserFactory,
    configured_parser: Option<&str>,
    model: &str,
) -> bool {
    if let Some(parser_name) = configured_parser {
        reasoning_parser_factory.registry().has_parser(parser_name)
    } else {
        reasoning_parser_factory
            .registry()
            .has_parser_for_model(model)
    }
}

/// Pooled reasoning parser, suitable for non-streaming where state is not preserved across calls.
pub(crate) fn get_reasoning_parser(
    reasoning_parser_factory: &ReasoningParserFactory,
    configured_parser: Option<&str>,
    model: &str,
) -> ReasoningPooledParser {
    if let Some(parser_name) = configured_parser {
        reasoning_parser_factory
            .registry()
            .get_pooled_parser(parser_name)
            .unwrap_or_else(|| {
                warn!(
                    "Configured reasoning parser '{}' not found, falling back to model-based selection",
                    parser_name
                );
                reasoning_parser_factory.get_pooled(model)
            })
    } else {
        reasoning_parser_factory.get_pooled(model)
    }
}

/// Fresh reasoning parser instance; use for streaming where per-request state isolation matters.
pub(crate) fn create_reasoning_parser(
    reasoning_parser_factory: &ReasoningParserFactory,
    configured_parser: Option<&str>,
    model: &str,
) -> Option<Box<dyn ReasoningParser>> {
    if let Some(parser_name) = configured_parser {
        reasoning_parser_factory
            .registry()
            .create_parser(parser_name)
            .or_else(|| {
                warn!(
                    "Configured reasoning parser '{}' not found, falling back to model-based selection",
                    parser_name
                );
                reasoning_parser_factory.registry().create_for_model(model)
            })
    } else {
        reasoning_parser_factory.registry().create_for_model(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn an_atom_workers_marker_parser_is_found_by_its_name_not_the_model_name() {
        let factory = ReasoningParserFactory::new();
        let (name, model) = ("atom_markers:</mm:think>", "MiniMax-M3.1-Flash");
        // Registered with the model's profile (`ModelProfile`), not by a lookup.
        assert!(!check_reasoning_parser_availability(
            &factory,
            Some(name),
            model
        ));
        crate::reasoning::register_marker_parser(&factory, name);
        assert!(check_reasoning_parser_availability(
            &factory,
            Some(name),
            model
        ));
        let reply = "<mm:think>17*23=391.</mm:think>391";
        let pooled = get_reasoning_parser(&factory, Some(name), model);
        let r = pooled
            .lock()
            .await
            .detect_and_parse_reasoning(reply)
            .unwrap();
        assert_eq!(
            (r.reasoning_text.as_str(), r.normal_text.as_str()),
            ("17*23=391.", "391")
        );
        let fresh = create_reasoning_parser(&factory, Some(name), model).unwrap();
        assert_eq!(fresh.model_type(), name);
        // The model name alone picks MiniMax-M2's parser, which never leaves reasoning here.
        let by_model = factory.registry().create_for_model(model).unwrap();
        assert_eq!(by_model.model_type(), "minimax");
    }
}
