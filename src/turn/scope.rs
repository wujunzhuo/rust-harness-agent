//! Per-turn shared scope for callbacks and storage adapters.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex};

tokio::task_local! {
    static CURRENT_SCOPE: Arc<TurnScope>;
}

/// Shared, request-scoped state for one turn.
///
/// Callbacks such as [`crate::agent::profile::AgentProfileResolver`], tool
/// metadata providers and storage adapters can place a value here once and
/// reuse it for the rest of the same turn without a process-global cache.
#[derive(Default)]
pub struct TurnScope {
    values: Mutex<HashMap<TypeId, Arc<dyn Any + Send + Sync>>>,
}

impl TurnScope {
    /// Create a new empty turn scope.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Retrieve a value previously inserted in this turn.
    pub fn get<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        let guard = self.values.lock().ok()?;
        guard.get(&TypeId::of::<T>())?.clone().downcast::<T>().ok()
    }

    /// Store a value for the rest of this turn.
    pub fn insert<T: Any + Send + Sync>(&self, value: Arc<T>) {
        if let Ok(mut guard) = self.values.lock() {
            guard.insert(TypeId::of::<T>(), value);
        }
    }

    /// Run a future with this scope active as the current turn scope.
    pub async fn enter<F: Future>(self: Arc<Self>, future: F) -> F::Output {
        CURRENT_SCOPE.scope(self, future).await
    }
}

/// Returns the active turn scope, if called inside a `/v1/turn` request.
pub fn current_scope() -> Option<Arc<TurnScope>> {
    CURRENT_SCOPE.try_with(Arc::clone).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn scope_is_only_visible_while_entered() {
        let scope = TurnScope::new();
        assert!(current_scope().is_none());
        scope
            .enter(async {
                let current = current_scope().unwrap();
                current.insert(Arc::new(42u32));
                assert_eq!(*current.get::<u32>().unwrap(), 42);
            })
            .await;
        assert!(current_scope().is_none());
    }
}
