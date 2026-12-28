use std::sync::LazyLock;

use ahash::RandomState;
use hashbrown::HashTable;

/// All the tables use the same hasher, so that they don't have to store it. This is fine as they only contain names
/// coming from schemas.
static HASHER: LazyLock<RandomState> = LazyLock::new(RandomState::new);

/// A hash table of items identified by a name, where the name isn't stored in the item: a function getting the name of
/// an item has to be provided to every method.
///
/// Used to find a field by name, by storing its index in a `Vec` of fields.
#[derive(Debug)]
pub(crate) struct NameIndex<T = u32>(HashTable<T>);

impl<T> Default for NameIndex<T> {
    fn default() -> Self {
        Self(HashTable::new())
    }
}

impl<T: Copy> NameIndex<T> {
    pub fn with_capacity(capacity: usize) -> Self {
        Self(HashTable::with_capacity(capacity))
    }

    /// Get the first item with the given name.
    pub fn get<'a>(&self, name: &str, get_name: impl Fn(T) -> &'a str) -> Option<T> {
        self.0
            .find(HASHER.hash_one(name), |item| get_name(*item) == name)
            .copied()
    }

    /// Get all the items with the given name, in arbitrary order.
    pub fn get_all<'a>(&self, name: &str, get_name: impl Fn(T) -> &'a str) -> impl Iterator<Item = T> {
        self.0
            .iter_hash(HASHER.hash_one(name))
            .copied()
            .filter(move |item| get_name(*item) == name)
    }

    /// Add an item, without checking if there is already one with this name.
    pub fn insert<'a>(&mut self, item: T, get_name: impl Fn(T) -> &'a str) {
        self.0.insert_unique(HASHER.hash_one(get_name(item)), item, |item| {
            HASHER.hash_one(get_name(*item))
        });
    }
}
