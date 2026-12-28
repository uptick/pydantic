"""Identical validators and serializers are shared between schemas: check that only the identical ones are."""

import gc
import weakref

import pytest

from pydantic_core import SchemaSerializer, SchemaValidator, ValidationError, core_schema


def test_constraints_are_not_mixed_up():
    validators = [SchemaValidator(core_schema.list_schema(core_schema.int_schema(ge=n))) for n in range(5)]
    for n, validator in enumerate(validators):
        assert validator.validate_python([n]) == [n]
        with pytest.raises(ValidationError, match=f'greater than or equal to {n}'):
            validator.validate_python([n - 1])


def test_bool_and_int_constraints_are_not_mixed_up():
    literal_int = SchemaValidator(core_schema.nullable_schema(core_schema.literal_schema([1])))
    literal_bool = SchemaValidator(core_schema.nullable_schema(core_schema.literal_schema([True])))
    # `1 == True`, so both accept both values, but return their own:
    for value in (1, True):
        assert type(literal_int.validate_python(value)) is int
        assert type(literal_bool.validate_python(value)) is bool


def test_config_is_part_of_the_identity():
    schema = core_schema.nullable_schema(core_schema.str_schema())
    default = SchemaValidator(schema)
    upper = SchemaValidator(schema, config=core_schema.CoreConfig(str_to_upper=True))
    strict = SchemaValidator(schema, config=core_schema.CoreConfig(strict=True))
    assert default.validate_python(b'a') == 'a'
    assert upper.validate_python('a') == 'A'
    with pytest.raises(ValidationError):
        strict.validate_python(b'a')


def test_serialization_is_part_of_the_identity():
    schema = core_schema.list_schema(core_schema.float_schema())
    with_format = core_schema.list_schema(
        core_schema.float_schema(serialization=core_schema.format_ser_schema('0.1f', when_used='always'))
    )
    assert SchemaSerializer(schema).to_python([1.25]) == [1.25]
    assert SchemaSerializer(with_format).to_python([1.25]) == ['1.2']
    null = core_schema.CoreConfig(ser_json_inf_nan='null')
    constants = core_schema.CoreConfig(ser_json_inf_nan='constants')
    assert SchemaSerializer(schema, null).to_json([float('inf')]) == b'[null]'
    assert SchemaSerializer(schema, constants).to_json([float('inf')]) == b'[Infinity]'


@pytest.mark.parametrize('serialization_type', ['function-plain', 'function-wrap'])
def test_serialization_functions(serialization_type: str):
    def schema(suffix: str):
        serialization = (
            core_schema.plain_serializer_function_ser_schema(lambda v: v + suffix)
            if serialization_type == 'function-plain'
            else core_schema.wrap_serializer_function_ser_schema(lambda v, handler: handler(v) + suffix)
        )
        return core_schema.nullable_schema(core_schema.str_schema(serialization=serialization))

    a, b = SchemaSerializer(schema('a')), SchemaSerializer(schema('b'))
    assert a.to_python('x') == 'xa'
    assert b.to_python('x') == 'xb'


def test_custom_errors_are_not_mixed_up():
    validators = [
        SchemaValidator(
            core_schema.custom_error_schema(core_schema.int_schema(), f'error_{n}', custom_error_message=f'Message {n}')
        )
        for n in range(3)
    ]
    for n, validator in enumerate(validators):
        with pytest.raises(ValidationError) as exc_info:
            validator.validate_python('x')
        assert exc_info.value.errors(include_url=False) == [
            {'type': f'error_{n}', 'loc': (), 'msg': f'Message {n}', 'input': 'x'}
        ]


def test_mutable_default_is_not_shared():
    defaults = [1], [2]
    validators = [
        SchemaValidator(core_schema.with_default_schema(core_schema.list_schema(), default=default))
        for default in defaults
    ]
    for default, validator in zip(defaults, validators):
        result = validator.get_default_value()
        assert result is not None
        assert result.value == default


def test_functions_are_collected():
    def validate(value):
        return value

    ref = weakref.ref(validate)
    schema = core_schema.nullable_schema(
        core_schema.no_info_after_validator_function(validate, core_schema.int_schema())
    )
    validate.validator = SchemaValidator(schema)
    del validate, schema
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize('field_count', [1, 7, 8, 100])
def test_field_lookup(field_count: int):
    names = [f'field_{n}' for n in range(field_count)]
    validator = SchemaValidator(
        core_schema.model_fields_schema({name: core_schema.model_field(core_schema.int_schema()) for name in names})
    )
    expected = {name: n for n, name in enumerate(names)}
    in_order = ','.join(f'"{name}": {n}' for name, n in expected.items())
    reverse_order = ','.join(f'"{name}": {n}' for name, n in reversed(expected.items()))
    # an unknown key, and a key which is given twice
    more = f'"other": 1, "field_0": 5, {in_order}, "unknown": 2, "field_0": 0'
    for data in (in_order, reverse_order, more):
        fields, _, fields_set = validator.validate_json('{' + data + '}')
        assert fields == expected
        assert fields_set == set(names)


def test_field_lookup_aliases():
    validator = SchemaValidator(
        core_schema.model_fields_schema(
            {
                'a': core_schema.model_field(core_schema.int_schema(), validation_alias='x'),
                'b': core_schema.model_field(core_schema.int_schema(), validation_alias=[['y'], ['x']]),
                'c': core_schema.model_field(core_schema.int_schema()),
            }
        ),
        config=core_schema.CoreConfig(validate_by_name=True, validate_by_alias=True),
    )
    assert validator.validate_json('{"x": 1, "c": 3}')[0] == {'a': 1, 'b': 1, 'c': 3}
    assert validator.validate_json('{"x": 1, "y": 2, "c": 3}')[0] == {'a': 1, 'b': 2, 'c': 3}
    assert validator.validate_json('{"a": 1, "b": 2, "c": 3}')[0] == {'a': 1, 'b': 2, 'c': 3}
    assert validator.validate_json('{"a": 1, "x": 2, "c": 3}')[0] == {'a': 2, 'b': 2, 'c': 3}
