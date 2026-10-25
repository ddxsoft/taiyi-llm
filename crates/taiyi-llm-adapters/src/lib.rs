//! Provider adapters for the Taiyi shared LLM runtime.

pub mod anthropic;
pub mod error_classification;
pub mod openai_compatible;
mod sse;
mod transport;
pub use transport::HttpTransportPolicy;
pub mod static_driver;

pub use anthropic::{AnthropicDriver, AnthropicDriverConfig};
pub use openai_compatible::{OpenAiCompatibleDriver, OpenAiCompatibleDriverConfig};
pub use static_driver::{StaticDriver, StaticDriverFixture};
