use taiyi_llm_reliable::{
    CredentialPool, CredentialRef, LlmFallbackPolicy, LlmRoute, ProfileSuppressRegistry,
};

#[test]
fn reliable_public_api_is_importable() {
    let _pool = CredentialPool::new(vec![CredentialRef::None]);
    let _policy = LlmFallbackPolicy::default();
    let _route = LlmRoute::new("primary", "openai", "gpt-test");
    let _suppress = ProfileSuppressRegistry::default();
}
