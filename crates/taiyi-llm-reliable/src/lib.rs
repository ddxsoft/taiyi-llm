//! Reliable runtime for the Taiyi shared LLM provider layer.

mod admission;
mod cooldown;
mod deadline;
mod observe;

pub mod credential;
pub mod events;
pub mod policy;
pub mod reliable_driver;
pub mod route;
pub mod suppress;

pub use admission::MAX_CONCURRENT_REQUESTS;
pub use cooldown::CredentialCooldownPolicy;
pub use credential::{
    CredentialPool, CredentialRef, CredentialStore, EnvCredentialStore, ProviderCredential,
};
pub use events::{
    LlmFallbackEvent, LlmFallbackEventKind, LlmFallbackEventSink, RecordingFallbackEventSink,
};
pub use policy::{BackoffStrategy, FallbackRevertPolicy, LlmFallbackPolicy};
pub use reliable_driver::{ReliableLlmDriver, ReliableLlmDriverBuilder};
pub use route::{LlmDriverFactory, LlmRoute};
pub use suppress::ProfileSuppressRegistry;
