use std::cell::{OnceCell, RefCell};
use std::ptr::NonNull;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use smallvec::SmallVec;

type Values<'py> = SmallVec<[(Bound<'py, PyString>, Bound<'py, PyAny>); 8]>;

/// The values of the fields of a model, while they are being validated.
///
/// Creating a dictionary is only necessary if a validator function or a default factory makes use of the validated data.
#[derive(Default)]
pub struct ModelValues<'py> {
    values: RefCell<Values<'py>>,
    dict: OnceCell<Bound<'py, PyDict>>,
}

pub enum FinalModelValues<'py> {
    Values(Values<'py>),
    /// The dictionary was exposed to users. It has to become the `__dict__` of the model, as it may have been mutated.
    Dict(Bound<'py, PyDict>),
}

impl<'py> ModelValues<'py> {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            values: RefCell::new(SmallVec::with_capacity(capacity)),
            dict: OnceCell::new(),
        }
    }

    pub fn push(&self, name: Bound<'py, PyString>, value: Bound<'py, PyAny>) -> PyResult<()> {
        if let Some(dict) = self.dict.get() {
            dict.set_item(name, value)
        } else {
            self.values.borrow_mut().push((name, value));
            Ok(())
        }
    }

    fn dict(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if let Some(dict) = self.dict.get() {
            return Ok(dict.clone());
        }
        let dict = to_dict(py, self.values.take())?;
        Ok(self.dict.get_or_init(|| dict).clone())
    }

    pub fn into_final(self) -> FinalModelValues<'py> {
        match self.dict.into_inner() {
            Some(dict) => FinalModelValues::Dict(dict),
            None => FinalModelValues::Values(self.values.into_inner()),
        }
    }
}

impl<'py> FinalModelValues<'py> {
    pub fn into_dict(self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        match self {
            Self::Values(values) => to_dict(py, values),
            Self::Dict(dict) => Ok(dict),
        }
    }
}

fn to_dict<'py>(py: Python<'py>, values: Values<'py>) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, value) in values {
        dict.set_item(name, value)?;
    }
    Ok(dict)
}

/// The data provided to validator functions and default factories.
pub enum ValidatedData<'py> {
    Dict(Bound<'py, PyDict>),
    /// The pointed values must be valid for as long as this is set on the validation state.
    ModelValues(NonNull<ModelValues<'py>>),
}

impl<'py> ValidatedData<'py> {
    pub fn to_dict(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        match self {
            Self::Dict(dict) => Ok(dict.clone()),
            // Safety: see the documentation of the variant
            Self::ModelValues(values) => unsafe { values.as_ref() }.dict(py),
        }
    }
}
