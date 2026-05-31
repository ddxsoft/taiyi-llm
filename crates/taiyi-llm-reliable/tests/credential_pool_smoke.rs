use std::collections::BTreeMap;

use taiyi_llm_reliable::{
    CredentialPool, CredentialRef, CredentialStore, EnvCredentialStore, ProviderCredential,
};

#[test]
fn env_store_resolves_bearer_token_without_exposing_secret_in_debug() {
    let store = EnvCredentialStore::from_map(BTreeMap::from([(
        "OPENAI_API_KEY".to_string(),
        "sk-test-secret".to_string(),
    )]));

    let credential = store
        .resolve(&CredentialRef::Env {
            name: "OPENAI_API_KEY".to_string(),
        })
        .unwrap();

    assert_eq!(
        credential,
        ProviderCredential::BearerToken {
            token: "sk-test-secret".to_string()
        }
    );
    assert!(!format!("{credential:?}").contains("sk-test-secret"));
}

#[test]
fn missing_env_ref_returns_auth_missing_error() {
    let store = EnvCredentialStore::from_map(BTreeMap::new());

    let error = store
        .resolve(&CredentialRef::Env {
            name: "MISSING_API_KEY".to_string(),
        })
        .unwrap_err();

    assert!(format!("{error}").contains("AuthMissing"));
    assert!(!format!("{error:?}").contains("MISSING_API_KEY="));
}

#[test]
fn none_credential_supports_unauthenticated_provider() {
    let store = EnvCredentialStore::from_map(BTreeMap::new());
    assert_eq!(
        store.resolve(&CredentialRef::None).unwrap(),
        ProviderCredential::None
    );
}

#[test]
fn credential_pool_reports_len_and_empty_state() {
    assert_eq!(CredentialPool::new(vec![CredentialRef::None]).len(), 1);
    assert!(CredentialPool::new(Vec::new()).is_empty());
}

#[test]
fn credential_pool_debug_redacts_inline_secret_values() {
    let pool = CredentialPool::new(vec![
        CredentialRef::InlineSecret {
            value: "sk-inline-secret".to_string(),
        },
        CredentialRef::Env {
            name: "OPENAI_API_KEY".to_string(),
        },
    ]);

    let debug = format!("{pool:?}");
    assert!(!debug.contains("sk-inline-secret"));
    assert!(debug.contains("InlineSecret([REDACTED])"));
}

#[test]
fn credential_pool_round_robins_refs() {
    let pool = CredentialPool::new(vec![
        CredentialRef::InlineSecret {
            value: "key-a".to_string(),
        },
        CredentialRef::InlineSecret {
            value: "key-b".to_string(),
        },
    ]);

    assert_eq!(
        pool.next_ref().unwrap(),
        CredentialRef::InlineSecret {
            value: "key-a".into()
        }
    );
    assert_eq!(
        pool.next_ref().unwrap(),
        CredentialRef::InlineSecret {
            value: "key-b".into()
        }
    );
    assert_eq!(
        pool.next_ref().unwrap(),
        CredentialRef::InlineSecret {
            value: "key-a".into()
        }
    );
}

#[test]
fn credential_pool_rotate_advances_to_next_ref() {
    let pool = CredentialPool::new(vec![
        CredentialRef::InlineSecret {
            value: "key-a".to_string(),
        },
        CredentialRef::InlineSecret {
            value: "key-b".to_string(),
        },
    ]);

    assert_eq!(
        pool.rotate_after_failure().unwrap(),
        CredentialRef::InlineSecret {
            value: "key-b".into()
        }
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_rotation_does_not_panic_or_leave_range() {
    let pool = std::sync::Arc::new(CredentialPool::new(vec![
        CredentialRef::InlineSecret { value: "a".into() },
        CredentialRef::InlineSecret { value: "b".into() },
        CredentialRef::InlineSecret { value: "c".into() },
    ]));

    let mut tasks = Vec::new();
    for _ in 0..32 {
        let pool = pool.clone();
        tasks.push(tokio::spawn(async move {
            for _ in 0..128 {
                let credential = pool.rotate_after_failure().unwrap();
                assert!(matches!(credential, CredentialRef::InlineSecret { .. }));
            }
        }));
    }

    for task in tasks {
        task.await.unwrap();
    }
}
