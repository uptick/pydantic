use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};
use pyo3::{PyTraverseError, PyVisit};

use crate::py_gc::PyGcTraverse;

/// Where to find the Python schema and config a `SchemaValidator` or `SchemaSerializer` was built from. They are only
/// needed to pickle it (see [`SchemaSource::reduce`]).
#[derive(Debug)]
pub(crate) enum SchemaSource {
    Stored {
        schema: Py<PyAny>,
        config: Option<Py<PyDict>>,
    },
    /// The object the schema was generated for, which is able to generate it again.
    Owner(Py<PyAny>),
}

impl SchemaSource {
    pub fn new(schema: &Bound<'_, PyAny>, config: Option<&Bound<'_, PyDict>>, owner: Option<Bound<'_, PyAny>>) -> Self {
        match owner {
            Some(owner) => Self::Owner(owner.unbind()),
            None => Self::Stored {
                schema: schema.clone().unbind(),
                config: config.filter(|c| !c.is_empty()).map(|c| c.clone().unbind()),
            },
        }
    }

    /// Implements `__reduce__` for `cls`.
    pub fn reduce<'py>(&self, cls: Bound<'py, PyType>) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        let py = cls.py();
        // The last argument is `_use_prebuilt=False`, to avoid reusing prebuilt validators and serializers when unpickling
        let init_args = match self {
            Self::Stored { schema, config } => (schema, config, false).into_pyobject(py)?,
            Self::Owner(owner) => {
                let (schema, config): (Bound<'py, PyAny>, Bound<'py, PyAny>) = py
                    .import("pydantic._internal._lazy_core_schema")?
                    .call_method1("schema_and_config", (owner,))?
                    .extract()?;
                (schema, config, false).into_pyobject(py)?
            }
        };
        Ok((cls, init_args))
    }
}

impl PyGcTraverse for SchemaSource {
    fn py_gc_traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        match self {
            Self::Stored { schema, config } => {
                schema.py_gc_traverse(visit)?;
                config.py_gc_traverse(visit)
            }
            Self::Owner(owner) => owner.py_gc_traverse(visit),
        }
    }
}
