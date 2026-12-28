use std::fmt::Debug;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use ahash::AHashMap;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::definitions::DefinitionsBuilder;

/// The maximum number of different configs for which nodes are shared.
const MAX_CONFIGS: usize = 1024;

/// Shares identical validators (or serializers) between schemas.
///
/// Most fields of most models are one of a few types (e.g. an optional string), so that building one validator per field
/// is wasteful. Two nodes are identical if they are built from the same schema and config (see [`schema_key`]).
///
/// Only nodes that hold no reference to a Python object tracked by the garbage collector can be shared, as such an
/// object would be visited once per owner of the node.
pub(crate) struct Interner<T>(Mutex<Inner<T>>);

struct Inner<T> {
    nodes: AHashMap<Box<[u8]>, Weak<T>>,
    configs: AHashMap<Box<[u8]>, u32>,
    /// The number of nodes from which entries of dropped nodes are removed.
    purge_at: usize,
}

impl<T> Interner<T> {
    pub fn new() -> Self {
        Self(Mutex::new(Inner {
            nodes: AHashMap::new(),
            configs: AHashMap::new(),
            purge_at: 1024,
        }))
    }

    fn with<R>(&self, f: impl FnOnce(&mut Inner<T>) -> R) -> R {
        f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Get the node for a schema, building it if there is no identical one.
    pub fn get_or_build(
        &self,
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<T>>,
        for_validator: bool,
        build: impl FnOnce(&mut DefinitionsBuilder<Arc<T>>) -> PyResult<Arc<T>>,
    ) -> PyResult<Arc<T>>
    where
        T: Debug,
    {
        let config_id = match config {
            Some(config) => match definitions.config_id(config, |config| self.config_id(config)) {
                Some(id) => id,
                None => return build(definitions),
            },
            None => u32::MAX,
        };
        let Some(key) = schema_key(schema, config_id, for_validator) else {
            return build(definitions);
        };
        if let Some(node) = self.with(|inner| inner.nodes.get(key.as_slice()).and_then(Weak::upgrade)) {
            return Ok(node);
        }
        let node = build(definitions)?;
        self.insert(key, &node);
        Ok(node)
    }

    /// Get an identifier for the config, or `None` if nodes using this config can't be shared.
    fn config_id(&self, config: &Bound<'_, PyDict>) -> Option<u32> {
        let mut key = Vec::new();
        for (name, value) in config {
            let name = name.cast::<PyString>().ok()?.to_str().ok()?;
            // The title is only used by `SchemaValidator`
            if name != "title" {
                write_str(&mut key, name);
                write_primitive(&mut key, &value)?;
            }
        }
        self.with(|inner| match inner.configs.get(key.as_slice()) {
            Some(id) => Some(*id),
            None if inner.configs.len() < MAX_CONFIGS => {
                let id = u32::try_from(inner.configs.len()).ok()?;
                inner.configs.insert(key.into_boxed_slice(), id);
                Some(id)
            }
            None => None,
        })
    }

    fn insert(&self, key: Vec<u8>, node: &Arc<T>) {
        self.with(|inner| {
            if inner.nodes.len() >= inner.purge_at {
                inner.nodes.retain(|_, node| node.strong_count() > 0);
                inner.purge_at = (inner.nodes.len() * 2).max(1024);
            }
            inner.nodes.insert(key.into_boxed_slice(), Arc::downgrade(node));
        });
    }
}

/// Get a key identifying the node built from a schema and config, or `None` if this node can't be shared.
fn schema_key(schema: &Bound<'_, PyDict>, config_id: u32, for_validator: bool) -> Option<Vec<u8>> {
    let mut key = Vec::with_capacity(64);
    key.extend_from_slice(&config_id.to_le_bytes());
    write_schema(&mut key, schema, for_validator)?;
    Some(key)
}

/// Whether nodes for this schema type may be shared. This excludes types always using a class or function, definitions
/// (as references depend on the outer schema) and types where a dictionary doesn't always represent a schema.
fn is_shareable_type(type_: &str) -> bool {
    matches!(
        type_,
        "any"
            | "none"
            | "bool"
            | "int"
            | "float"
            | "decimal"
            | "str"
            | "bytes"
            | "date"
            | "time"
            | "datetime"
            | "timedelta"
            | "literal"
            | "missing-sentinel"
            | "list"
            | "tuple"
            | "set"
            | "frozenset"
            | "dict"
            | "nullable"
            | "default"
            | "union"
            | "chain"
            | "lax-or-strict"
            | "json-or-python"
            | "json"
            | "url"
            | "multi-host-url"
            | "uuid"
            | "complex"
            // serialization only:
            | "to-string"
            | "format"
            | "include-exclude-sequence"
            | "include-exclude-dict"
            | "base64"
    )
}

fn write_schema(key: &mut Vec<u8>, schema: &Bound<'_, PyDict>, for_validator: bool) -> Option<()> {
    let py = schema.py();
    let type_ = schema.get_item(intern!(py, "type")).ok()??;
    let type_ = type_.cast::<PyString>().ok()?.to_str().ok()?;
    if !for_validator {
        // These don't have a serializer of their own, see `CombinedSerializer::build`:
        if let Some(serialization) = schema.get_item(intern!(py, "serialization")).ok()? {
            let serialization = serialization.cast_into::<PyDict>().ok()?;
            let type_ = serialization.get_item(intern!(py, "type")).ok()??;
            let type_ = type_.cast::<PyString>().ok()?.to_str().ok()?;
            if matches!(type_, "function-plain" | "function-wrap") {
                return None;
            }
            if !matches!(type_, "include-exclude-sequence" | "include-exclude-dict" | "base64") {
                return write_schema(key, &serialization, for_validator);
            }
        } else if matches!(type_, "function-before" | "function-after" | "function-wrap") {
            let inner_schema = schema.get_item(intern!(py, "schema")).ok()??;
            return write_schema(key, inner_schema.cast().ok()?, for_validator);
        }
    }
    if !is_shareable_type(type_) {
        return None;
    }
    key.push(b'{');
    for (name, value) in schema {
        let name = name.cast::<PyString>().ok()?.to_str().ok()?;
        match name {
            // Not used to build validators and serializers (a `ref` is only used from a `definitions` schema):
            "metadata" | "ref" => continue,
            "serialization" if for_validator => continue,
            "custom_error_context" => return None,
            _ => (),
        }
        write_str(key, name);
        match (type_, name) {
            // A default may be a mutable object:
            ("default", "default") => write_primitive(key, &value)?,
            // Other values are stored in lists and dictionaries, which are tracked by the garbage collector:
            ("literal", "expected") => {
                key.push(b'[');
                for item in value.cast_exact::<PyList>().ok()? {
                    if !(item.is_exact_instance_of::<PyString>() || item.is_exact_instance_of::<PyInt>()) {
                        return None;
                    }
                    write_primitive(key, &item)?;
                }
                key.push(b']');
            }
            _ => write_value(key, &value, for_validator)?,
        }
    }
    key.push(b'}');
    Some(())
}

fn write_value(key: &mut Vec<u8>, value: &Bound<'_, PyAny>, for_validator: bool) -> Option<()> {
    if let Ok(schema) = value.cast_exact::<PyDict>() {
        write_schema(key, schema, for_validator)
    } else if let Ok(list) = value.cast_exact::<PyList>() {
        key.push(b'[');
        for item in list {
            write_value(key, &item, for_validator)?;
        }
        key.push(b']');
        Some(())
    } else if let Ok(tuple) = value.cast_exact::<PyTuple>() {
        key.push(b'(');
        for item in tuple {
            write_value(key, &item, for_validator)?;
        }
        key.push(b')');
        Some(())
    } else {
        write_primitive(key, value)
    }
}

/// Write an immutable value which isn't tracked by the garbage collector.
fn write_primitive(key: &mut Vec<u8>, value: &Bound<'_, PyAny>) -> Option<()> {
    if value.is_none() {
        key.push(b'n');
    } else if let Ok(value) = value.cast_exact::<PyString>() {
        write_str(key, value.to_str().ok()?);
    } else if let Ok(value) = value.cast_exact::<PyBool>() {
        key.push(if value.is_true() { b'T' } else { b'F' });
    } else if value.is_exact_instance_of::<PyInt>() {
        key.push(b'i');
        key.extend_from_slice(&value.extract::<i64>().ok()?.to_le_bytes());
    } else if let Ok(value) = value.cast_exact::<PyFloat>() {
        key.push(b'f');
        key.extend_from_slice(&value.value().to_bits().to_le_bytes());
    } else {
        return None;
    }
    Some(())
}

fn write_str(key: &mut Vec<u8>, value: &str) {
    key.push(b's');
    key.extend_from_slice(&value.len().to_le_bytes());
    key.extend_from_slice(value.as_bytes());
}
