//! A compact representation for the state of `BaseModel` instances.
//!
//! - `__pydantic_fields_set__`: most of the time, nothing looks at the set of a given instance. As a `set` takes from 200
//!   bytes to a few kilobytes, a [`CompactFieldsSet`] is stored instead (shared by the instances having the same fields
//!   set). It is replaced by an actual `set` the first time the attribute is accessed.
//! - `__dict__`: if the values are set as attributes, CPython stores them in the instance itself (and only creates a
//!   dictionary if `__dict__` is accessed), instead of requiring a dictionary for each instance.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use pyo3::exceptions::PyAttributeError;
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PySet, PyString, PyType};

use crate::tools::root_field_py_str;

/// The number of fields that can be represented.
pub const MAX_COMPACT_FIELDS: usize = u64::BITS as usize;

/// From this number of attributes, CPython creates a dictionary for each instance (see `SHARED_KEYS_MAX_SIZE`).
const MAX_INLINE_ATTRIBUTES: usize = 30;

#[pyclass(module = "pydantic_core._pydantic_core", frozen)]
pub struct CompactFieldsSet {
    names: Arc<Box<[Py<PyString>]>>,
    /// The nth bit is set if the nth field is set.
    mask: u64,
}

impl CompactFieldsSet {
    pub fn to_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        let set = PySet::empty(py)?;
        for (index, name) in self.names.iter().enumerate() {
            if self.mask & (1 << index) != 0 {
                set.add(name)?;
            }
        }
        Ok(set)
    }

    /// The fields set of a root model.
    pub fn root(py: Python<'_>, is_set: bool) -> PyResult<Py<Self>> {
        static ROOT: PyOnceLock<[Py<CompactFieldsSet>; 2]> = PyOnceLock::new();
        let compact = ROOT.get_or_try_init(py, || {
            let names: Arc<Box<[_]>> = Arc::new(Box::new([root_field_py_str(py).clone().unbind()]));
            let new = |mask| {
                Py::new(
                    py,
                    Self {
                        names: names.clone(),
                        mask,
                    },
                )
            };
            Ok::<_, PyErr>([new(0)?, new(1)?])
        })?;
        Ok(compact[usize::from(is_set)].clone_ref(py))
    }
}

/// Creates the [`CompactFieldsSet`] instances for a validator.
#[derive(Default)]
pub struct CompactFieldsSets(OnceLock<Box<CompactFieldsSetsInner>>);

struct CompactFieldsSetsInner {
    names: Arc<Box<[Py<PyString>]>>,
    /// Usually, the same fields are set on consecutive instances.
    last: Mutex<Option<Py<CompactFieldsSet>>>,
}

impl CompactFieldsSets {
    pub fn get<'a>(
        &self,
        py: Python<'_>,
        mask: u64,
        names: impl Iterator<Item = &'a Py<PyString>>,
    ) -> PyResult<Py<CompactFieldsSet>> {
        let inner = self.0.get_or_init(|| {
            Box::new(CompactFieldsSetsInner {
                names: Arc::new(names.map(|name| name.clone_ref(py)).collect()),
                last: Mutex::new(None),
            })
        });
        let mut last = inner.last.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(last) = &*last
            && last.get().mask == mask
        {
            return Ok(last.clone_ref(py));
        }
        let compact = Py::new(
            py,
            CompactFieldsSet {
                names: inner.names.clone(),
                mask,
            },
        )?;
        let previous = last.replace(compact.clone_ref(py));
        drop(last);
        drop(previous);
        Ok(compact)
    }
}

impl std::fmt::Debug for CompactFieldsSets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CompactFieldsSets")
    }
}

/// The fields set of an instance, to be read without creating an actual set if it is compact.
pub enum FieldsSet<'py> {
    Compact(Bound<'py, CompactFieldsSet>),
    Set(Bound<'py, PySet>),
}

impl<'py> FieldsSet<'py> {
    pub fn of_model(model: &Bound<'py, PyAny>) -> PyResult<Self> {
        let py = model.py();
        if let Some(slots) = ModelSlots::of_type(py, model.get_type_ptr()) {
            // Safety: the slots are the ones of the type of the instance
            let value = unsafe { Bound::from_borrowed_ptr_or_opt(py, *ModelSlots::slot(model, slots.fields_set)) };
            if let Some(value) = value
                && let Ok(compact) = value.cast_into_exact()
            {
                return Ok(Self::Compact(compact));
            }
        }
        let set = model.getattr(intern!(py, "__pydantic_fields_set__"))?;
        Ok(Self::Set(set.cast_into()?))
    }

    /// Whether a field is set. `position` is an hint of where the field is, as they are usually looked up in order.
    pub fn contains(&self, name: &Bound<'py, PyAny>, position: &mut usize) -> PyResult<bool> {
        let compact = match self {
            Self::Compact(compact) => compact.get(),
            Self::Set(set) => return set.contains(name),
        };
        let names = &compact.names;
        let same_object = (*position..names.len())
            .chain(0..*position)
            .find(|&index| names[index].is(name));
        let index = match same_object {
            Some(index) => index,
            None => {
                let mut index = 0;
                loop {
                    match names.get(index) {
                        Some(other) if name.eq(other)? => break index,
                        Some(_) => index += 1,
                        None => return Ok(false),
                    }
                }
            }
        };
        *position = index + 1;
        Ok(compact.mask & (1 << index) != 0)
    }
}

/// The offsets of the slots of `BaseModel` instances.
#[derive(Clone, Copy)]
pub struct ModelSlots {
    fields_set: ffi::Py_ssize_t,
    extra: ffi::Py_ssize_t,
    private: ffi::Py_ssize_t,
}

/// The descriptor for the `__pydantic_fields_set__` attribute of `BaseModel`, replacing the one created by `__slots__`.
///
/// Having this descriptor on a class also means that its instances can have a compact state.
#[pyclass(module = "pydantic_core._pydantic_core", frozen)]
#[cfg_attr(any(PyPy, GraalPy, Py_GIL_DISABLED), allow(dead_code))]
pub struct FieldsSetDescriptor {
    base_model: Py<PyType>,
    slots: ModelSlots,
    extra_descriptor: Py<PyAny>,
    private_descriptor: Py<PyAny>,
}

#[cfg(any(PyPy, GraalPy, Py_GIL_DISABLED))]
mod imp {
    use super::{Bound, ModelSlots, Py, PyAny, PyResult, PyString, PyType, Python, ffi};

    impl ModelSlots {
        pub fn of_type(_py: Python<'_>, _cls: *mut ffi::PyTypeObject) -> Option<Self> {
            None
        }
    }

    pub(super) fn slot(_cls: &Bound<'_, PyType>, _name: &Bound<'_, PyString>) -> PyResult<Option<(Py<PyAny>, isize)>> {
        Ok(None)
    }

    pub(super) fn attributes_allowed<'a>(
        _py: Python<'_>,
        _cls: *mut ffi::PyTypeObject,
        _names: impl Iterator<Item = &'a Py<PyString>>,
    ) -> bool {
        false
    }

    pub(super) fn version_tag(_cls: *mut ffi::PyTypeObject) -> u32 {
        0
    }
}

#[cfg(not(any(PyPy, GraalPy, Py_GIL_DISABLED)))]
mod imp {
    use super::{
        Bound, FieldsSetDescriptor, ModelSlots, Py, PyAny, PyAnyMethods, PyResult, PyString, PyType, PyTypeMethods,
        Python, ffi, intern,
    };

    unsafe extern "C" {
        /// Look up an attribute in the MRO of a type (using the method cache), returning a borrowed reference or null.
        /// No exception is set.
        fn _PyType_Lookup(cls: *mut ffi::PyTypeObject, name: *mut ffi::PyObject) -> *mut ffi::PyObject;
    }

    impl ModelSlots {
        /// Get the slots of the instances of a type, or `None` if it isn't a `BaseModel` subclass (or if it redefines
        /// one of the attributes, in which case the value isn't stored in the slot).
        pub fn of_type(py: Python<'_>, cls: *mut ffi::PyTypeObject) -> Option<Self> {
            // Safety: `cls` is a valid type, and the borrowed reference is only used in this function
            unsafe {
                let attr = _PyType_Lookup(cls, intern!(py, "__pydantic_fields_set__").as_ptr());
                let attr = Bound::from_borrowed_ptr_or_opt(py, attr)?;
                let descriptor = attr.cast_exact::<FieldsSetDescriptor>().ok()?.get();
                (_PyType_Lookup(cls, intern!(py, "__pydantic_extra__").as_ptr())
                    == descriptor.extra_descriptor.as_ptr()
                    && _PyType_Lookup(cls, intern!(py, "__pydantic_private__").as_ptr())
                        == descriptor.private_descriptor.as_ptr()
                    && ffi::PyType_IsSubtype(cls, descriptor.base_model.as_ptr().cast()) != 0)
                    .then_some(descriptor.slots)
            }
        }
    }

    /// Get the descriptor of a slot, and the offset of the slot.
    pub(super) fn slot(cls: &Bound<'_, PyType>, name: &Bound<'_, PyString>) -> PyResult<Option<(Py<PyAny>, isize)>> {
        let member = cls.getattr(intern!(cls.py(), "__dict__"))?.get_item(name)?;
        // Safety: the type of the descriptor is checked before accessing its content
        unsafe {
            if ffi::Py_TYPE(member.as_ptr()) != &raw mut ffi::PyMemberDescr_Type {
                return Ok(None);
            }
            let descriptor: *mut ffi::PyMemberDescrObject = member.as_ptr().cast();
            let definition = (*descriptor).d_member;
            if (*descriptor).d_common.d_type != cls.as_type_ptr() || (*definition).type_code != ffi::Py_T_OBJECT_EX {
                return Ok(None);
            }
            Ok(Some((member.unbind(), (*definition).offset)))
        }
    }

    pub(super) fn attributes_allowed<'a>(
        _py: Python<'_>,
        cls: *mut ffi::PyTypeObject,
        mut names: impl Iterator<Item = &'a Py<PyString>>,
    ) -> bool {
        names.all(|name| {
            // Safety: `cls` is a valid type, and the borrowed reference isn't used once the type is known
            unsafe {
                let attr = _PyType_Lookup(cls, name.as_ptr());
                attr.is_null() || (*ffi::Py_TYPE(attr)).tp_descr_set.is_none()
            }
        })
    }

    pub(super) fn version_tag(cls: *mut ffi::PyTypeObject) -> u32 {
        // Safety: `cls` is a valid type
        unsafe {
            #[cfg(not(Py_3_13))]
            if (*cls).tp_flags & ffi::Py_TPFLAGS_VALID_VERSION_TAG == 0 {
                return 0;
            }
            (*cls).tp_version_tag
        }
    }
}

impl ModelSlots {
    /// Set the content of the slots.
    ///
    /// # Safety
    ///
    /// The slots must be the ones of the type of `instance`.
    pub unsafe fn set(self, instance: &Bound<'_, PyAny>, fields_set: Py<PyAny>, extra: Option<Py<PyAny>>) {
        let py = instance.py();
        // Safety: guaranteed by the caller
        unsafe {
            Self::replace(instance, self.extra, extra.unwrap_or_else(|| py.None()));
            Self::replace(instance, self.private, py.None());
            Self::replace(instance, self.fields_set, fields_set);
        }
    }

    /// Whether the state of the instance was never set.
    ///
    /// # Safety
    ///
    /// Same as [`Self::set()`].
    pub unsafe fn is_unset(self, instance: &Bound<'_, PyAny>) -> bool {
        // Safety: guaranteed by the caller
        unsafe { (*Self::slot(instance, self.fields_set)).is_null() }
    }

    unsafe fn slot(instance: &Bound<'_, PyAny>, offset: ffi::Py_ssize_t) -> *mut *mut ffi::PyObject {
        // Safety: guaranteed by the caller
        unsafe { instance.as_ptr().byte_offset(offset).cast() }
    }

    unsafe fn replace(instance: &Bound<'_, PyAny>, offset: ffi::Py_ssize_t, value: Py<PyAny>) {
        // Safety: guaranteed by the caller. The previous value is only released once replaced, as this can run any code.
        unsafe {
            let previous = std::ptr::replace(Self::slot(instance, offset), value.into_ptr());
            ffi::Py_XDECREF(previous);
        }
    }
}

#[pymethods]
impl FieldsSetDescriptor {
    fn __get__<'py>(
        slf: &Bound<'py, Self>,
        instance: Option<&Bound<'py, PyAny>>,
        _owner: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(instance) = instance else {
            return Ok(slf.clone().into_any());
        };
        let py = slf.py();
        let offset = slf.get().offset(instance)?;
        // Safety: the type of the instance was checked
        unsafe {
            let slot = ModelSlots::slot(instance, offset);
            let Some(value) = Bound::from_borrowed_ptr_or_opt(py, *slot) else {
                return Err(PyAttributeError::new_err("__pydantic_fields_set__"));
            };
            let Ok(compact) = value.cast_exact::<CompactFieldsSet>() else {
                return Ok(value);
            };
            let set = compact.get().to_set(py)?.into_any();
            ModelSlots::replace(instance, offset, set.clone().unbind());
            Ok(set)
        }
    }

    fn __set__(&self, instance: &Bound<'_, PyAny>, value: Py<PyAny>) -> PyResult<()> {
        let offset = self.offset(instance)?;
        // Safety: the type of the instance was checked
        unsafe { ModelSlots::replace(instance, offset, value) };
        Ok(())
    }

    fn __delete__(&self, instance: &Bound<'_, PyAny>) -> PyResult<()> {
        let offset = self.offset(instance)?;
        // Safety: the type of the instance was checked
        unsafe {
            let previous = std::ptr::replace(ModelSlots::slot(instance, offset), std::ptr::null_mut());
            if previous.is_null() {
                return Err(PyAttributeError::new_err("__pydantic_fields_set__"));
            }
            ffi::Py_DECREF(previous);
        }
        Ok(())
    }
}

impl FieldsSetDescriptor {
    fn offset(&self, instance: &Bound<'_, PyAny>) -> PyResult<ffi::Py_ssize_t> {
        // Safety: both pointers are valid
        if unsafe { ffi::PyObject_TypeCheck(instance.as_ptr(), self.base_model.as_ptr().cast()) } == 0 {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "descriptor '__pydantic_fields_set__' for 'BaseModel' objects doesn't apply to a '{}' object",
                instance.get_type().name()?
            )));
        }
        Ok(self.slots.fields_set)
    }
}

/// Create the descriptor to set on `BaseModel`, or `None` if instances can't have a compact state (this relies on
/// details of CPython, and isn't thread-safe without the GIL).
#[pyfunction]
pub fn _fields_set_descriptor(base_model: Bound<'_, PyType>) -> PyResult<Option<FieldsSetDescriptor>> {
    let py = base_model.py();
    let slot = |name| imp::slot(&base_model, name);
    let (Some((_, fields_set)), Some((extra_descriptor, extra)), Some((private_descriptor, private))) = (
        slot(intern!(py, "__pydantic_fields_set__"))?,
        slot(intern!(py, "__pydantic_extra__"))?,
        slot(intern!(py, "__pydantic_private__"))?,
    ) else {
        return Ok(None);
    };
    Ok(Some(FieldsSetDescriptor {
        base_model: base_model.unbind(),
        slots: ModelSlots {
            fields_set,
            extra,
            private,
        },
        extra_descriptor,
        private_descriptor,
    }))
}

/// Remembers whether the fields can be set as attributes on the instances of a class.
#[derive(Debug, Default)]
pub struct AttributesAllowed(AtomicU64);

impl AttributesAllowed {
    /// This isn't the case if the class has data descriptors (e.g. properties) with the name of a field, or if there are
    /// too many fields for this to be useful.
    pub fn get<'a>(
        &self,
        py: Python<'_>,
        cls: *mut ffi::PyTypeObject,
        names: impl ExactSizeIterator<Item = &'a Py<PyString>>,
    ) -> bool {
        // The version of a type changes every time it is modified:
        let version = imp::version_tag(cls);
        let known = self.0.load(Ordering::Relaxed);
        if version != 0 && known >> 1 == u64::from(version) {
            return known & 1 == 1;
        }
        let allowed = names.len() < MAX_INLINE_ATTRIBUTES && imp::attributes_allowed(py, cls, names);
        // (looking up the attributes assigns a version to the type)
        self.0.store(
            u64::from(imp::version_tag(cls)) << 1 | u64::from(allowed),
            Ordering::Relaxed,
        );
        allowed
    }
}
