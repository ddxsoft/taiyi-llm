//! Provider adapters for the Taiyi shared LLM runtime.

pub mod anthropic;
pub mod error_classification;
pub mod gemini;
mod http_common;
mod media;
pub mod openai_compatible;
pub mod openai_responses;
mod sse;
pub mod static_driver;
mod transport;

pub use anthropic::{AnthropicDriver, AnthropicDriverConfig};
pub use gemini::{GeminiDriver, GeminiDriverConfig};
pub use media::ImageInputPolicy;
pub use openai_compatible::{OpenAiCompatibleDriver, OpenAiCompatibleDriverConfig};
pub use openai_responses::{OpenAiResponsesDriver, OpenAiResponsesDriverConfig};
pub use static_driver::{StaticDriver, StaticDriverFixture};
pub use transport::{HttpClientConfig, HttpTransportPolicy, SharedHttpClient};
