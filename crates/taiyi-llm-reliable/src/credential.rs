use std::{
    collections::BTreeMap,
    env, fmt,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use taiyi_llm_core::{LlmError, LlmFailureKind};

#[derive(Clone, PartialEq, Eq)]
pub enum CredentialRef {
    Env { name: String },
    InlineSecret { value: String },
    None,
}

impl fmt::Debug for CredentialRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Env { name } => f.debug_struct("Env").field("name", name).finish(),
            Self::InlineSecret { .. } => f.write_str("InlineSecret([REDACTED])"),
            Self::None => f.write_str("None"),
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub enum ProviderCredential {
    BearerToken { token: String },
    ApiKeyHeader { name: String, value: String },
    None,
}

impl fmt::Debug for ProviderCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BearerToken { .. } => f.write_str("BearerToken([REDACTED])"),
            Self::ApiKeyHeader { name, .. } => f
                .debug_struct("ApiKeyHeader")
                .field("name", name)
                .field("value", &"[REDACTED]")
                .finish(),
            Self::None => f.write_str("None"),
        }
    }
}

pub trait CredentialStore: Send + Sync {
    fn resolve(&self, credential_ref: &CredentialRef) -> Result<ProviderCredential, LlmError>;
}

#[derive(Clone, Default)]
pub struct EnvCredentialStore {
    overrides: BTreeMap<String, String>,
}

impl fmt::Debug for EnvCredentialStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnvCredentialStore")
            .field("override_names", &self.overrides.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl EnvCredentialStore {
    pub fn from_map(overrides: BTreeMap<String, String>) -> Self {
        Self { overrides }
    }

    pub fn from_process_env() -> Self {
        Self::default()
    }
}

impl CredentialStore for EnvCredentialStore {
    fn resolve(&self, credential_ref: &CredentialRef) -> Result<ProviderCredential, LlmError> {
        match credential_ref {
            CredentialRef::Env { name } => {
                let value = self
                    .overrides
                    .get(name)
                    .cloned()
                    .or_else(|| env::var(name).ok())
                    .ok_or_else(|| {
                        LlmError::provider(
                            LlmFailureKind::AuthMissing,
                            None,
                            None,
                            None,
                            Some(format!("missing credential env ref {name}")),
                            None,
                        )
                    })?;
                Ok(ProviderCredential::BearerToken { token: value })
            }
            CredentialRef::InlineSecret { value } => Ok(ProviderCredential::BearerToken {
                token: value.clone(),
            }),
            CredentialRef::None => Ok(ProviderCredential::None),
        }
    }
}

pub struct CredentialPool {
    refs: Vec<CredentialRef>,
    next: Arc<AtomicUsize>,
}

impl Clone for CredentialPool {
    fn clone(&self) -> Self {
        Self {
            refs: self.refs.clone(),
            next: self.next.clone(),
        }
    }
}

impl fmt::Debug for CredentialPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CredentialPool")
            .field("refs", &self.refs)
            .field("len", &self.refs.len())
            .finish_non_exhaustive()
    }
}

impl CredentialPool {
    pub fn new(refs: Vec<CredentialRef>) -> Self {
        Self {
            refs,
            next: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn len(&self) -> usize {
        self.refs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.refs.is_empty()
    }

    pub fn next_ref(&self) -> Option<CredentialRef> {
        if self.refs.is_empty() {
            return None;
        }

        let index = self.next.fetch_add(1, Ordering::Relaxed) % self.refs.len();
        self.refs.get(index).cloned()
    }

    /// Consumes the next reference after a failure. Before any issuance, assumes
    /// the first reference failed and selects the second. Clones share issuance.
    pub fn rotate_after_failure(&self) -> Option<CredentialRef> {
        if self.refs.is_empty() {
            return None;
        }

        let previous = self
            .next
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(if n == 0 { 2 } else { n.wrapping_add(1) })
            })
            .expect("update always succeeds");
        let index = if previous == 0 { 1 } else { previous } % self.refs.len();
        self.refs.get(index).cloned()
    }
    pub(crate) fn index_of(&self, reference: &CredentialRef) -> Option<usize> {
        self.refs
            .iter()
            .position(|candidate| candidate == reference)
    }
    pub(crate) fn select_ref(
        &self,
        mut eligible: impl FnMut(&CredentialRef) -> bool,
    ) -> Option<CredentialRef> {
        if self.refs.is_empty() {
            return None;
        }
        let start = self.next.fetch_add(1, Ordering::Relaxed) % self.refs.len();
        for offset in 0..self.refs.len() {
            let candidate = &self.refs[(start + offset) % self.refs.len()];
            if eligible(candidate) {
                return Some(candidate.clone());
            }
        }
        None
    }

    pub(crate) fn has_different(&self, current: &CredentialRef) -> bool {
        self.refs.iter().any(|candidate| candidate != current)
    }

    pub(crate) fn next_different(&self, current: &CredentialRef) -> Option<CredentialRef> {
        for _ in 0..self.refs.len() {
            let candidate = self.next_ref()?;
            if &candidate != current {
                return Some(candidate);
            }
        }
        None
    }
}
