use std::sync::Arc;

use ahash::AHashSet;
use ahash::RandomState;
use indexmap::IndexMap;
use jiter::JsonObject;
use jiter::JsonValue;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyKeyError, PyTypeError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyDict, PySet, PyString, PyType};
use smallvec::SmallVec;

use crate::build_tools::py_schema_err;
use crate::build_tools::{ExtraBehavior, is_strict, schema_or_config_same};
use crate::common::model_state::{CompactFieldsSets, MAX_COMPACT_FIELDS};
use crate::common::name::Name;
use crate::errors::LocItem;
use crate::errors::{ErrorType, ErrorTypeDefaults, ValError, ValLineError, ValResult};
use crate::input::ConsumeIterator;
use crate::input::{BorrowInput, EitherString, Input, ValidatedDict};
use crate::lookup_key::LookupPath;
use crate::lookup_key::LookupPathCollection;
use crate::lookup_key::LookupType;
use crate::tools::SchemaDict;
use crate::validators::shared::lookup_tree::LookupFieldInfo;
use crate::validators::shared::lookup_tree::LookupTree;
use crate::validators::shared::lookup_tree::offer_field_input;
use crate::validators::shared::model_values::{FinalModelValues, ModelValues};

use super::{BuildValidator, CombinedValidator, DefinitionsBuilder, ValidationState, Validator, build_validator};

#[derive(Debug)]
struct Field {
    lookup_path_collection: LookupPathCollection,
    validator: Arc<CombinedValidator>,
    frozen: bool,
}

impl_py_gc_traverse!(Field { validator });

impl Field {
    fn name(&self) -> &PyBackedStr {
        self.lookup_path_collection.name()
    }
}

#[derive(Debug)]
pub struct ModelFieldsValidator {
    fields: Vec<Field>,
    model_name: Name,
    extra_behavior: ExtraBehavior,
    extras_validator: Option<Arc<CombinedValidator>>,
    extras_keys_validator: Option<Arc<CombinedValidator>>,
    strict: bool,
    from_attributes: bool,
    loc_by_alias: bool,
    /// The lookup tree, used when validating JSON input (see [`Self::validate_json_by_iteration`]).
    lookup: LookupTree,
    validate_by_alias: Option<bool>,
    validate_by_name: Option<bool>,
    compact_fields_sets: CompactFieldsSets,
}

impl BuildValidator for ModelFieldsValidator {
    const EXPECTED_TYPE: &'static str = "model-fields";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedValidator>>,
    ) -> PyResult<Arc<CombinedValidator>> {
        let py = schema.py();

        let strict = is_strict(schema, config)?;

        let from_attributes = schema_or_config_same(schema, config, intern!(py, "from_attributes"))?.unwrap_or(false);

        let extra_behavior = ExtraBehavior::from_schema_or_config(py, schema, config, ExtraBehavior::Ignore)?;

        let extras_validator = match (schema.get_item(intern!(py, "extras_schema"))?, &extra_behavior) {
            (Some(v), ExtraBehavior::Allow) => Some(build_validator(&v, config, definitions)?),
            (Some(_), _) => return py_schema_err!("extras_schema can only be used if extra_behavior=allow"),
            (_, _) => None,
        };
        let extras_keys_validator = match (schema.get_item(intern!(py, "extras_keys_schema"))?, &extra_behavior) {
            (Some(v), ExtraBehavior::Allow) => Some(build_validator(&v, config, definitions)?),
            (Some(_), _) => return py_schema_err!("extras_keys_schema can only be used if extra_behavior=allow"),
            (_, _) => None,
        };
        let model_name: String = schema
            .get_as(intern!(py, "model_name"))?
            .unwrap_or_else(|| "Model".to_string());

        let fields_dict: Bound<'_, PyDict> = schema.get_as_req(intern!(py, "fields"))?;
        let mut fields: Vec<Field> = Vec::with_capacity(fields_dict.len());

        for (key, value) in fields_dict {
            let field_info = value.cast::<PyDict>()?;
            let name: PyBackedStr = key.extract()?;

            let schema = field_info.get_as_req(intern!(py, "schema"))?;

            let validator = match build_validator(&schema, config, definitions) {
                Ok(v) => v,
                Err(err) => return py_schema_err!("Field \"{name}\":\n  {err}"),
            };

            let validation_alias = field_info.get_as(intern!(py, "validation_alias"))?;
            let lookup_path_collection = LookupPathCollection::new(validation_alias, name)?;

            fields.push(Field {
                lookup_path_collection,
                validator,
                frozen: field_info.get_as::<bool>(intern!(py, "frozen"))?.unwrap_or(false),
            });
        }

        let lookup = LookupTree::from_fields(&fields, |field| &field.lookup_path_collection);

        Ok(CombinedValidator::ModelFields(Box::new(Self {
            fields,
            model_name: model_name.into(),
            extra_behavior,
            extras_validator,
            extras_keys_validator,
            strict,
            from_attributes,
            loc_by_alias: config.get_as(intern!(py, "loc_by_alias"))?.unwrap_or(true),
            lookup,
            validate_by_alias: config.get_as(intern!(py, "validate_by_alias"))?,
            validate_by_name: config.get_as(intern!(py, "validate_by_name"))?,
            compact_fields_sets: CompactFieldsSets::default(),
        }))
        .into())
    }
}

impl_py_gc_traverse!(ModelFieldsValidator {
    fields,
    extras_validator
});

impl Validator for ModelFieldsValidator {
    fn validate<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        let ValidatedModelFields {
            values,
            extra,
            fields_set,
        } = self.validate_fields(py, input, state)?;
        Ok((values.into_dict(py)?, extra, self.fields_set(py, fields_set)?).into_py_any(py)?)
    }

    fn validate_assignment<'py>(
        &self,
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        field_name: &PyBackedStr,
        field_value: &Bound<'py, PyAny>,
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        let dict = obj.cast::<PyDict>()?;
        let extra_behavior = state.extra_behavior_or(self.extra_behavior);

        let get_updated_dict = |output: &Bound<'py, PyAny>| {
            dict.set_item(field_name, output)?;
            Ok(dict)
        };

        let prepare_result = |result: ValResult<Py<PyAny>>| match result {
            Ok(output) => get_updated_dict(&output.into_bound(py)),
            Err(ValError::LineErrors(line_errors)) => {
                let errors = line_errors
                    .into_iter()
                    .map(|e| e.with_outer_location(field_name.clone()))
                    .collect();
                Err(ValError::LineErrors(errors))
            }
            Err(err) => Err(err),
        };

        // by using dict but removing the field in question, we match V1 behaviour
        let data_dict = dict.copy()?;
        if let Err(err) = data_dict.del_item(field_name) {
            // KeyError is fine here as the field might not be in the dict
            if !err.get_type(py).is(PyType::new::<PyKeyError>(py)) {
                return Err(err.into());
            }
        }

        let new_data = {
            let state = &mut state.scoped_set_data(Some(data_dict));

            if let Some(field) = self.fields.iter().find(|f| &**f.name() == field_name) {
                if field.frozen {
                    return Err(ValError::new_with_loc(
                        ErrorTypeDefaults::FrozenField,
                        field_value,
                        &**field.name(),
                    ));
                }

                let state = &mut state.scoped_set_field_name(Some(field.name().as_py_str().bind(py).clone()));

                prepare_result(field.validator.validate(py, field_value, state))?
            } else {
                // Handle extra (unknown) field
                // We partially use the extra_behavior for initialization / validation
                // to determine how to handle assignment
                // For models / typed dicts we forbid assigning extra attributes
                // unless the user explicitly set extra_behavior to 'allow'
                match extra_behavior {
                    ExtraBehavior::Allow => match self.extras_validator {
                        Some(ref validator) => prepare_result(validator.validate(py, field_value, state))?,
                        None => get_updated_dict(field_value)?,
                    },
                    ExtraBehavior::Forbid | ExtraBehavior::Ignore => {
                        return Err(ValError::new_with_loc(
                            ErrorType::NoSuchAttribute {
                                attribute: field_name.to_string(),
                                context: None,
                            },
                            field_value,
                            field_name.to_string(),
                        ));
                    }
                }
            }
        };

        let new_extra = match &extra_behavior {
            ExtraBehavior::Allow => {
                let non_extra_data = PyDict::new(py);
                self.fields.iter().try_for_each(|f| -> PyResult<()> {
                    let Some(popped_value) = new_data.get_item(f.name())? else {
                        // field not present in __dict__ for some reason; let the rest of the
                        // validation pipeline handle it later
                        return Ok(());
                    };
                    new_data.del_item(f.name())?;
                    non_extra_data.set_item(f.name(), popped_value)?;
                    Ok(())
                })?;
                let new_extra = new_data.copy()?;
                new_data.clear();
                new_data.update(non_extra_data.as_mapping())?;
                new_extra.into()
            }
            _ => py.None(),
        };

        let fields_set = PySet::new(py, &[field_name.to_string()])?;
        Ok((new_data, new_extra, fields_set).into_py_any(py)?)
    }

    fn get_name(&self) -> &str {
        Self::EXPECTED_TYPE
    }
}

pub(super) struct ValidatedModelFields<'py> {
    pub values: FinalModelValues<'py>,
    pub extra: Option<Bound<'py, PyDict>>,
    pub fields_set: ValidatedFieldsSet<'py>,
}

pub(super) enum ValidatedFieldsSet<'py> {
    /// The nth bit is set if the nth field is set.
    Mask(u64),
    /// Used if there are too many fields, or extra keys.
    Set(Bound<'py, PySet>),
}

impl ModelFieldsValidator {
    pub(super) fn field_names(&self) -> impl ExactSizeIterator<Item = &Py<PyString>> {
        self.fields.iter().map(|field| field.name().as_py_str())
    }

    pub(super) fn fields_set<'py>(
        &self,
        py: Python<'py>,
        fields_set: ValidatedFieldsSet<'py>,
    ) -> PyResult<Bound<'py, PySet>> {
        match fields_set {
            ValidatedFieldsSet::Mask(mask) => mask_to_set(py, mask, &self.fields),
            ValidatedFieldsSet::Set(set) => Ok(set),
        }
    }

    pub(super) fn compact_fields_set<'py>(
        &self,
        py: Python<'py>,
        fields_set: ValidatedFieldsSet<'py>,
    ) -> PyResult<Py<PyAny>> {
        match fields_set {
            ValidatedFieldsSet::Mask(mask) => {
                Ok(self.compact_fields_sets.get(py, mask, self.field_names())?.into_any())
            }
            ValidatedFieldsSet::Set(set) => Ok(set.into_any().unbind()),
        }
    }

    /// Like `Validator::validate()`, but returns the components without packing them into a Python tuple.
    pub(super) fn validate_fields<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<ValidatedModelFields<'py>> {
        // this validator does not yet support partial validation, disable it to avoid incorrect results
        state.allow_partial = false.into();

        let strict = state.strict_or(self.strict);
        let from_attributes = state.extra().from_attributes.unwrap_or(self.from_attributes);

        let extra_behavior = state.extra_behavior_or(self.extra_behavior);
        let validate_by_alias = state.validate_by_alias_or(self.validate_by_alias);
        let validate_by_name = state.validate_by_name_or(self.validate_by_name);
        let lookup_type = LookupType::from_bools(validate_by_alias, validate_by_name)?;

        let values = ModelValues::with_capacity(self.fields.len());
        let extra_validator = match extra_behavior {
            ExtraBehavior::Forbid => ModelExtraValidator::Forbid,
            ExtraBehavior::Ignore => ModelExtraValidator::Ignore,
            ExtraBehavior::Allow => ModelExtraValidator::Allow {
                extra_dict: PyDict::new(py),
                keys_validator: self.extras_keys_validator.as_deref(),
                values_validator: self.extras_validator.as_deref(),
            },
        };

        // Safety: the values are only moved once the scope ended
        let mut state = unsafe { state.scoped_set_model_values(&values) };
        let mut state = state.scoped_clear_field_error();

        let mut state = ModelFieldsValidationState {
            lookup_type,
            values: &values,
            fields: &self.fields,
            extra_validator,
            fields_set: if self.fields.len() > MAX_COMPACT_FIELDS {
                ValidatedFieldsSet::Set(PySet::empty(py)?)
            } else {
                ValidatedFieldsSet::Mask(0)
            },
            fields_set_count: 0,
            state: &mut state,
            errors: Vec::new(),
            loc_by_alias: self.loc_by_alias,
        };

        if let Some(json_input) = input.as_json() {
            let JsonValue::Object(json_object) = json_input else {
                return Err(ValError::new(
                    ErrorType::ModelType {
                        context: None,
                        class_name: self.model_name.to_string(),
                    },
                    input,
                ));
            };
            self.validate_json_by_iteration(py, json_input, json_object, &mut state)?;
        } else {
            // we convert the DictType error to a ModelType error
            let dict = match input.validate_model_fields(strict, from_attributes) {
                Ok(d) => d,
                Err(ValError::LineErrors(errors)) => {
                    let errors: Vec<ValLineError> = errors
                        .into_iter()
                        .map(|e| match e.error_type {
                            ErrorType::DictType { .. } => {
                                let mut e = e;
                                e.error_type = ErrorType::ModelType {
                                    class_name: self.model_name.to_string(),
                                    context: None,
                                };
                                e
                            }
                            _ => e,
                        })
                        .collect();
                    return Err(ValError::LineErrors(errors));
                }
                Err(err) => return Err(err),
            };
            self.validate_by_get_item(py, input, dict, &mut state)?;
        }

        if !state.errors.is_empty() {
            return Err(ValError::LineErrors(state.errors));
        }

        state.state.add_fields_set(state.fields_set_count);
        let ModelFieldsValidationState {
            extra_validator,
            fields_set,
            ..
        } = state;
        let extra = match extra_validator {
            ModelExtraValidator::Allow { extra_dict, .. } => Some(extra_dict),
            _ => None,
        };

        Ok(ValidatedModelFields {
            values: values.into_final(),
            extra,
            fields_set,
        })
    }

    /// Validate a Python input field by field, looking up each field's paths in the input.
    ///
    /// For example, with `a: int = Field(alias='b')`, `validate_by_name=True` and `{'a': 1, 'b': 2}` as input:
    ///
    /// - Field `a`: is there a key `b` (its alias)? Yes, use `2`, and mark `b` as used.
    ///   (If not: is there a key `a` (its name)?)
    ///
    /// Then (unless extra is ignored or validating from attributes), the input is iterated a second time:
    ///
    /// - Key `a`: not used by any field, so it is an extra.
    /// - Key `b`: used by field `a`, skip it.
    ///
    /// Going field by field suits Python inputs: dict lookups are O(1), the input is not iterated at all
    /// when extra is ignored, and attributes (with `from_attributes`) can only be looked up, not iterated.
    fn validate_by_get_item<'a, 'py>(
        &'a self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        dict: impl ValidatedDict<'py>,
        state: &mut ModelFieldsValidationState<'a, '_, 'py>,
    ) -> ValResult<()> {
        // we only care about which keys have been used if we're iterating over the object for extra after
        // the first pass
        let mut used_keys: Option<AHashSet<&str>> =
            if matches!(&state.extra_validator, ModelExtraValidator::Ignore) || dict.is_py_get_attr() {
                None
            } else {
                Some(AHashSet::with_capacity(self.fields.len()))
            };

        for (index, field) in self.fields.iter().enumerate() {
            let field_input = match field
                .lookup_path_collection
                .lookup_paths(state.lookup_type)
                .find_map(|path| {
                    let value = dict.get_item(path).transpose()?;
                    if let Some(used_keys) = used_keys.as_mut() {
                        // key is "used" whether or not validation passes, since we want to skip this key in
                        // extra logic either way
                        used_keys.insert(path.first_key());
                    }
                    Some(value.map(|v| (path, v)))
                })
                .transpose()
            {
                Ok(field_input) => field_input,
                Err(ValError::LineErrors(line_errors)) => {
                    for err in line_errors {
                        state.errors.push(err.with_outer_location(field.name().clone()));
                    }
                    continue;
                }
                Err(e) => return Err(e),
            };

            state.validate_field(py, input, index, field, field_input)?;
        }

        if let Some(used_keys) = used_keys {
            struct ValidateToModelExtra<'m, 'a, 's, 'py> {
                state: &'m mut ModelFieldsValidationState<'a, 's, 'py>,
                py: Python<'py>,
                used_keys: AHashSet<&'a str>,
            }

            impl<'py, Key, Value> ConsumeIterator<ValResult<(Key, Value)>> for ValidateToModelExtra<'_, '_, '_, 'py>
            where
                Key: BorrowInput<'py> + Clone + Into<LocItem>,
                Value: BorrowInput<'py>,
            {
                type Output = ValResult<()>;
                fn consume_iterator(self, iterator: impl Iterator<Item = ValResult<(Key, Value)>>) -> ValResult<()> {
                    for item_result in iterator {
                        let (raw_key, value) = item_result?;
                        let either_str = match raw_key.borrow_input().validate_str(true, false) {
                            Ok(k) => k.into_inner(),
                            Err(ValError::LineErrors(line_errors)) => {
                                for err in line_errors {
                                    self.state.errors.push(
                                        err.with_outer_location(raw_key.clone())
                                            .with_type(ErrorTypeDefaults::InvalidKey),
                                    );
                                }
                                continue;
                            }
                            Err(err) => return Err(err),
                        };
                        let cow = either_str.as_cow()?;
                        if self.used_keys.contains(cow.as_ref()) {
                            continue;
                        }

                        // Unknown / extra field
                        self.state
                            .validate_extra_key_value(self.py, &either_str, raw_key.borrow_input(), value)?;
                    }
                    Ok(())
                }
            }

            dict.iterate(ValidateToModelExtra { state, py, used_keys })??;
        }

        Ok(())
    }

    /// Validate a JSON object key by key, in a single pass over the object (using `self.lookup`
    /// to know which fields want a key).
    ///
    /// For example, with `a: int = Field(alias='b')`, `validate_by_name=True` and `{"a": 1, "b": 2}` as input:
    ///
    /// - Key `a`: which fields want it? Field `a` (its name), so `1` is the input of `a` for now.
    /// - Key `b`: which fields want it? Field `a` (its alias), which takes priority over its name,
    ///   so `2` replaces `1` as the input of `a`.
    ///
    /// Then, fields are validated with their input, and keys not used as an input are extras:
    ///
    /// - Field `a`: validate `2`, and mark `b` as used.
    /// - Key `a`: not used by any field, so it is an extra.
    ///
    /// This gives the same result as [`Self::validate_by_get_item`].
    ///
    /// Going key by key suits JSON inputs: a parsed JSON object is represented by jiter as a list
    /// of key/value pairs without an index.
    fn validate_json_by_iteration<'py>(
        &self,
        py: Python<'py>,
        json_input: &JsonValue<'_>,
        json_object: &JsonObject<'_>,
        state: &mut ModelFieldsValidationState<'_, '_, 'py>,
    ) -> ValResult<()> {
        // expect json_input and json_object to be the same thing, just projected
        debug_assert!(matches!(&json_input, JsonValue::Object(j) if Arc::ptr_eq(j, json_object)));

        // Individual inputs for each field. There is some complicated decision making
        // around which field input to use if multiple lookup paths match:
        //
        // - aliases are preferred over field names (if validating by alias)
        // - later inputs for *the same path* are preferred over earlier inputs:
        //   - In `{"a": 1, "a": 2}`, `2` is used for field `a`.
        //   - In `{"a": {"b": 1}, "a": 2}`, no input is found for `AliasPath('a', 'b')`
        //     as the second `a` replaces the first one.
        //
        // Once the iteration is complete, the highest priority input for each field
        // is validated and the rest are propagated into extra (if necessary).
        // Keep scratch inputs inline for small models; wider models use the heap.
        let mut field_inputs: SmallVec<[Option<(LookupFieldInfo, &JsonValue)>; 16]> =
            SmallVec::with_capacity(self.fields.len());
        field_inputs.resize(self.fields.len(), None);

        // Buffer for possible extra data, `None` if ignoring extra. Extra data
        // is validated in order of appearance after all fields have been processed.
        let mut possible_extra = (!matches!(&state.extra_validator, ModelExtraValidator::Ignore))
            .then_some(IndexMap::with_hasher(RandomState::new()));

        match &self.lookup {
            LookupTree::NoAliases(lookup) => {
                // The keys are usually in the order of the fields, so check the next field before looking up the key:
                let mut next_index = 0;
                for (key, value) in &**json_object {
                    let index = match self.fields.get(next_index) {
                        Some(field) if &**field.name() == key.as_ref() => Some(next_index),
                        _ => lookup
                            .get(key.as_ref(), |index| self.fields[index as usize].name())
                            .map(|index| index as usize),
                    };
                    if let Some(index) = index {
                        next_index = index + 1;
                        field_inputs[index] = Some((LookupFieldInfo::by_name(index), value));
                    } else if let Some(extra) = &mut possible_extra {
                        extra.insert(key.as_ref(), (value, false));
                    }
                }
            }
            LookupTree::Flat(lookup) => {
                for (key, value) in &**json_object {
                    let mut might_be_extra = possible_extra.is_some();
                    let key = key.as_ref();
                    for field_info in lookup.get_all(key, |info| {
                        info.first_key(&self.fields, |field| &field.lookup_path_collection)
                    }) {
                        if offer_field_input(&mut field_inputs, &field_info, value, state.lookup_type)
                            && field_info
                                .lookup_priority
                                .is_maximum_priority_for_lookup_type(state.lookup_type)
                        {
                            might_be_extra = false;
                        }
                    }

                    if might_be_extra {
                        possible_extra
                            .as_mut()
                            .expect("must be Some if might_be_extra is true")
                            .insert(key, (value, false));
                    }
                }
            }
            LookupTree::Nested(lookup) => {
                lookup.collect_json(json_object, state.lookup_type, &mut field_inputs, |key, value| {
                    if let Some(possible_extra) = &mut possible_extra {
                        possible_extra.insert(key, (value, false));
                    }
                });
            }
        }

        // Iterate in place to avoid moving the inline buffer into an owning iterator.
        for (index, (field, field_input)) in std::iter::zip(&self.fields, field_inputs.iter().copied()).enumerate() {
            let field_input_with_lookup_path = field_input.map(|(field_info, value)| {
                let lookup_path = if let Some(alias_index) = field_info.alias_index() {
                    &field.lookup_path_collection.by_alias[alias_index]
                } else {
                    &field.lookup_path_collection.by_name
                };

                // mark consumed any existing possible extra for this lookup path's first key
                if let Some(possible_extra) = possible_extra.as_mut()
                    && let Some(extra) = possible_extra.get_mut(lookup_path.first_key())
                {
                    // marking true is cheaper than removing from the index map
                    extra.1 = true;
                }

                (lookup_path, value)
            });

            state.validate_field(py, json_input, index, field, field_input_with_lookup_path)?;
        }

        // handle extra fields if necessary
        for (key, (value, consumed)) in possible_extra.into_iter().flatten() {
            if consumed {
                // this key was consumed by a field input, so we don't want to treat it as extra
                continue;
            }
            state.validate_extra_key_value(py, &key.into(), key, value)?;
        }

        Ok(())
    }
}

fn mask_to_set<'py>(py: Python<'py>, mask: u64, fields: &[Field]) -> PyResult<Bound<'py, PySet>> {
    let set = PySet::empty(py)?;
    for (index, field) in fields.iter().enumerate() {
        if mask & (1 << index) != 0 {
            set.add(field.name())?;
        }
    }
    Ok(set)
}

/// Collection of all state needed during validation of model fields
struct ModelFieldsValidationState<'a, 's, 'py> {
    lookup_type: LookupType,
    values: &'a ModelValues<'py>,
    fields: &'a [Field],
    extra_validator: ModelExtraValidator<'a, 'py>,
    fields_set: ValidatedFieldsSet<'py>,
    fields_set_count: usize,
    state: &'a mut ValidationState<'s, 'py>,
    errors: Vec<ValLineError>,
    loc_by_alias: bool,
}

enum ModelExtraValidator<'a, 'py> {
    Forbid,
    Ignore,
    Allow {
        extra_dict: Bound<'py, PyDict>,
        keys_validator: Option<&'a CombinedValidator>,
        values_validator: Option<&'a CombinedValidator>,
    },
}

impl<'py> ModelFieldsValidationState<'_, '_, 'py> {
    /// Attempt to validate a single field.
    ///
    /// Error return is for unexpected errors to be propagated upward; validation
    /// errors are captured in `self.errors`.
    fn validate_field(
        &mut self,
        py: Python<'py>,
        full_input: &(impl Input<'py> + ?Sized),
        index: usize,
        field: &Field,
        field_input: Option<(&LookupPath, impl BorrowInput<'py>)>,
    ) -> ValResult<()> {
        let state = &mut self
            .state
            .scoped_set_field_name(Some(field.name().as_py_str().bind(py).clone()));

        if let Some((lookup_path, value)) = field_input {
            match field.validator.validate(py, value.borrow_input(), state) {
                Ok(value) => {
                    self.values
                        .push(field.name().as_py_str().bind(py).clone(), value.into_bound(py))?;
                    match &mut self.fields_set {
                        ValidatedFieldsSet::Mask(mask) => *mask |= 1 << index,
                        ValidatedFieldsSet::Set(set) => set.add(field.name())?,
                    }
                    self.fields_set_count += 1;
                    return Ok(());
                }
                // will fall through to default value logic below
                Err(ValError::UseDefault) => {}
                Err(ValError::Omit) => {
                    state.has_field_error = true;
                    return Ok(());
                }
                Err(err @ ValError::InternalErr(_)) => return Err(err),
                Err(ValError::LineErrors(line_errors)) => {
                    state.has_field_error = true;
                    for err in line_errors {
                        self.errors
                            .push(lookup_path.apply_error_loc(err, self.loc_by_alias, field.name()));
                    }
                    return Ok(());
                }
            }
        }

        // No value, or `UseDefault` raised, try default pathway
        match field.validator.default_value(py, Some(field.name().as_str()), state) {
            Ok(Some(value)) => {
                // Default value exists, and passed validation if required
                self.values
                    .push(field.name().as_py_str().bind(py).clone(), value.into_bound(py))?;
                Ok(())
            }
            Ok(None) => {
                // There was no default value available
                state.has_field_error = true;
                let error_type = ErrorTypeDefaults::Missing;
                let error_loc = field
                    .lookup_path_collection
                    .error_loc(self.lookup_type, self.loc_by_alias);
                self.errors
                    .push(ValLineError::new_with_full_loc(error_type, full_input, error_loc));
                Ok(())
            }
            Err(ValError::Omit) => Ok(()),
            Err(ValError::LineErrors(line_errors)) => {
                state.has_field_error = true;
                for err in line_errors {
                    // Note: this will always use the field name even if there is an alias
                    // However, we don't mind so much because this error can only happen if the
                    // default value fails validation, which is arguably a developer error.
                    // We could try to "fix" this in the future if desired.
                    self.errors.push(err);
                }
                Ok(())
            }
            // `UseDefault` here means it was raised when validating the default value itself,
            // which is a developer error (propagated as a `SchemaError`).
            Err(err @ (ValError::UseDefault | ValError::InternalErr(_))) => Err(err),
        }
    }

    /// Validate an extra key and its value.
    ///
    /// `key` is the string representation of the key (used for error locations, and as the key of
    /// the extra data if there is no keys validator, reusing the original Python string if any),
    /// while `key_input` is the original key input, provided to the keys validator.
    fn validate_extra_key_value<Value>(
        &mut self,
        py: Python<'py>,
        key: &EitherString<'_, 'py>,
        key_input: &(impl Input<'py> + ?Sized),
        value: Value,
    ) -> ValResult<()>
    where
        Value: BorrowInput<'py>,
    {
        let key_str = key.as_cow()?;
        let key_str = key_str.as_ref();
        let Self {
            extra_validator,
            state,
            errors,
            fields,
            fields_set,
            ..
        } = self;
        let state = &mut **state;
        match extra_validator {
            ModelExtraValidator::Forbid => {
                errors.push(ValLineError::new_with_loc(
                    ErrorTypeDefaults::ExtraForbidden,
                    value,
                    key_str,
                ));
                Ok(())
            }
            ModelExtraValidator::Ignore => Ok(()),
            ModelExtraValidator::Allow {
                extra_dict,
                keys_validator,
                values_validator,
            } => {
                // Buffer `validated_key` in an option to allow for validation of the value even if the
                // key is invalid.
                let validated_key = if let Some(validator) = keys_validator {
                    match validator.validate(py, key_input, state) {
                        // Extra keys are stored in the fields set and accessible as attributes, so they must be strings:
                        Ok(value) if !value.bind(py).is_instance_of::<PyString>() => {
                            return Err(PyTypeError::new_err(format!(
                                "Extra keys must be strings, got `{}`",
                                value.bind(py).get_type().qualname()?
                            ))
                            .into());
                        }
                        Ok(value) => Some(value),
                        Err(ValError::LineErrors(line_errors)) => {
                            for err in line_errors {
                                errors.push(err.with_outer_location(key_str));
                            }
                            None
                        }
                        Err(err) => return Err(err),
                    }
                } else {
                    Some(key.as_py_string(py, state.cache_str()).into_any().unbind())
                };
                let validated_value = if let Some(validator) = values_validator {
                    match validator.validate(py, value.borrow_input(), state) {
                        Ok(value) => value,
                        Err(ValError::LineErrors(line_errors)) => {
                            for err in line_errors {
                                errors.push(err.with_outer_location(key_str));
                            }
                            return Ok(());
                        }
                        Err(err) => return Err(err),
                    }
                } else {
                    value.borrow_input().to_object(py)?.unbind()
                };
                if let Some(validated_key) = validated_key {
                    extra_dict.set_item(&validated_key, validated_value)?;
                    if let ValidatedFieldsSet::Mask(mask) = fields_set {
                        *fields_set = ValidatedFieldsSet::Set(mask_to_set(py, *mask, fields)?);
                    }
                    if let ValidatedFieldsSet::Set(set) = fields_set {
                        set.add(validated_key)?;
                    }
                }
                Ok(())
            }
        }
    }
}
