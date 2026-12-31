use std::pin::Pin;

use futures_core::Stream;
use futures_util::StreamExt;
use taiyi_llm_core::{
    LlmDriver, LlmError, LlmRequest, LlmRequestMetadata, LlmResponse, LlmStreamEvent,
};

struct UnsupportedDriver;

#[async_trait::async_trait]
impl LlmDriver for UnsupportedDriver {
    async fn complete(&self, _req: LlmRequest) -> Result<LlmResponse, LlmError> {
        Err(LlmError::unsupported("complete not implemented"))
    }
}

#[tokio::test]
async fn default_stream_returns_unsupported_event_error() {
    let driver = UnsupportedDriver;
    let req = LlmRequest {
        messages: Vec::new(),
        system: None,
        tools: Vec::new(),
        response_format: None,
        temperature: None,
        max_tokens: None,
        metadata: LlmRequestMetadata::default(),
        ..Default::default()
    };

    let mut stream = driver.stream(req);
    let first = stream.next().await.expect("one item expected");
    assert!(matches!(first, Err(LlmError::Unsupported { .. })));
}

#[allow(dead_code)]
fn stream_signature_is_return_value(
    driver: &dyn LlmDriver,
    req: LlmRequest,
) -> Pin<Box<dyn Stream<Item = Result<LlmStreamEvent, LlmError>> + Send + 'static>> {
    driver.stream(req)
}
