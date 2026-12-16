//! Transport-neutral response rendering: TokenHandle<TokenChunk> + ResponseContext → axum::Response.

pub(crate) mod answer_stops;
pub(crate) mod atom_usage;
pub mod chat_aggregator;
mod chat_reading;
pub mod chat_streaming;
pub mod generate_aggregator;
pub mod generate_streaming;
pub(crate) mod logprob_conversion;

#[cfg(test)]
mod tests;
