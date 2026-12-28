use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

use ahash::RandomState;
use hashbrown::HashTable;

/// The name of a validator or serializer, which is only used in errors.
///
/// Many nodes have the same name, so they are shared. This takes a single word, to keep nodes small.
#[derive(Clone)]
pub struct Name(Arc<String>);

static NAMES: LazyLock<Mutex<Names>> = LazyLock::new(|| {
    Mutex::new(Names {
        table: HashTable::new(),
        hasher: RandomState::new(),
        purge_at: 1024,
    })
});

struct Names {
    table: HashTable<Arc<String>>,
    hasher: RandomState,
    /// The number of names from which unused ones are removed.
    purge_at: usize,
}

impl From<String> for Name {
    fn from(name: String) -> Self {
        let mut names = NAMES.lock().unwrap_or_else(PoisonError::into_inner);
        let Names {
            table,
            hasher,
            purge_at,
        } = &mut *names;
        let hash = hasher.hash_one(name.as_str());
        if let Some(existing) = table.find(hash, |existing| **existing == name) {
            return Self(existing.clone());
        }
        if table.len() >= *purge_at {
            table.retain(|name| Arc::strong_count(name) > 1);
            *purge_at = (table.len() * 2).max(1024);
        }
        let mut name = name;
        name.shrink_to_fit();
        let name = Arc::new(name);
        table.insert_unique(hash, name.clone(), |name| hasher.hash_one(name.as_str()));
        Self(name)
    }
}

impl From<&str> for Name {
    fn from(name: &str) -> Self {
        name.to_string().into()
    }
}

impl Deref for Name {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}
