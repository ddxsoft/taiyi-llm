use taiyi_llm_core::LlmFailureKind;
use taiyi_llm_reliable::{
    CredentialPool, CredentialRef, LlmFallbackEvent, LlmFallbackPolicy, LlmRoute,
    ProfileSuppressRegistry,
};

#[test]
fn reliable_public_api_is_importable() {
    let _pool = CredentialPool::new(vec![CredentialRef::None]);
    let _policy = LlmFallbackPolicy::default();
    let route = LlmRoute::new("primary", "openai", "gpt-test");
    let _suppress = ProfileSuppressRegistry::default();
    let mut event = LlmFallbackEvent::route_failed(
        "req-public",
        route,
        LlmFailureKind::Transient,
    );
    event.stream_phase = Some("before_first_visible_event".to_string());
    assert_eq!(
        event.stream_phase.as_deref(),
        Some("before_first_visible_event")
    );
}
