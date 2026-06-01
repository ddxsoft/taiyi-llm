use std::fmt;
use std::sync::Arc;

use taiyi_llm_core::{LlmDriver, LlmError};

use crate::CredentialPool;

#[derive(Clone)]
pub struct LlmRoute {
    pub route_id: String,
    pub provider_id: String,
    pub model: String,
    pub credential_pool: Option<CredentialPool>,
}

impl fmt::Debug for LlmRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlmRoute")
            .field("route_id", &self.route_id)
            .field("provider_id", &self.provider_id)
            .field("model", &self.model)
            .field("credential_pool", &self.credential_pool)
            .finish()
    }
}

impl LlmRoute {
    pub fn new(
        route_id: impl Into<String>,
        provider_id: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            route_id: route_id.into(),
            provider_id: provider_id.into(),
            model: model.into(),
            credential_pool: None,
        }
    }

    pub fn with_credential_pool(mut self, pool: CredentialPool) -> Self {
        self.credential_pool = Some(pool);
        self
    }
}

#[async_trait::async_trait]
pub trait LlmDriverFactory: Send + Sync {
    async fn build_driver(&self, route: &LlmRoute) -> Result<Arc<dyn LlmDriver>, LlmError>;
}
