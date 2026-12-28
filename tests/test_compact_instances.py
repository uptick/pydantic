"""Tests for the compact state of `BaseModel` instances (see `pydantic-core/src/common/model_state.rs`)."""

import copy
import pickle
import platform
import sys
import sysconfig
from typing import Any

import pytest

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    RootModel,
    ValidationInfo,
    create_model,
    field_validator,
    model_validator,
)

supports_compact_state = platform.python_implementation() == 'CPython' and not sysconfig.get_config_var(
    'Py_GIL_DISABLED'
)


class Model(BaseModel):
    a: int
    b: int = 2
    c: list[int] = Field(default_factory=list)


@pytest.mark.skipif(not supports_compact_state, reason='Requires CPython with the GIL')
def test_fields_set_is_not_created_by_validation():
    descriptor = BaseModel.__dict__['__pydantic_fields_set__']
    assert type(descriptor).__name__ == 'FieldsSetDescriptor'

    # The set is created on first access, and kept afterwards:
    m = Model(a=1)
    fields_set = m.__pydantic_fields_set__
    assert type(fields_set) is set
    assert m.__pydantic_fields_set__ is fields_set
    assert m.model_fields_set is fields_set


def test_fields_set_is_not_shared_between_instances():
    m1, m2, m3 = Model(a=1), Model(a=2), Model(a=3, b=3)
    m1.model_fields_set.add('b')
    assert m1.model_fields_set == {'a', 'b'}
    assert m2.model_fields_set == {'a'}
    assert m3.model_fields_set == {'a', 'b'}
    m2.c = [1]
    assert m2.model_fields_set == {'a', 'c'}
    assert Model(a=1).model_fields_set == {'a'}


def test_fields_set_descriptor():
    m = Model(a=1)
    m.__pydantic_fields_set__ = {'b'}
    assert m.model_fields_set == {'b'}
    assert m.model_dump(exclude_unset=True) == {'b': 2}
    del m.__pydantic_fields_set__
    with pytest.raises(AttributeError):
        m.__pydantic_fields_set__
    with pytest.raises(AttributeError):
        del m.__pydantic_fields_set__
    with pytest.raises(AttributeError):
        Model.__new__(Model).__pydantic_fields_set__
    with pytest.raises(TypeError):
        BaseModel.__dict__['__pydantic_fields_set__'].__get__(1, int)


@pytest.mark.parametrize('access_first', [False, True])
def test_exclude_unset(access_first: bool):
    m = Model.model_validate({'c': [1], 'a': 1})
    if access_first:
        assert m.model_fields_set == {'a', 'c'}
    assert m.model_dump(exclude_unset=True) == {'a': 1, 'c': [1]}
    assert m.model_dump_json(exclude_unset=True) == '{"a":1,"c":[1]}'


@pytest.mark.parametrize('count', [1, 29, 30, 31, 64, 65, 100])
def test_number_of_fields(count: int):
    M = create_model('M', **{f'f{i}': (int, -1) for i in range(count)})
    data = {f'f{i}': i for i in range(0, count, 2)}
    for m in (M(**data), M.model_validate(data), M.model_validate_json(repr(data).replace("'", '"'))):
        assert m.model_dump(exclude_unset=True) == data
        assert m.model_fields_set == set(data)
        expected = {f'f{i}': data.get(f'f{i}', -1) for i in range(count)}
        assert list(m.__dict__.items()) == list(expected.items())
        assert m == M(**data)


def test_extra():
    class Extra(BaseModel):
        model_config = ConfigDict(extra='allow')
        a: int
        b: int = 2

    m = Extra(a=1, z=3)
    assert m.model_extra == {'z': 3}
    assert m.model_fields_set == {'a', 'z'}
    assert m.__dict__ == {'a': 1, 'b': 2}
    m = Extra(a=1)
    assert m.model_extra == {}
    assert m.model_fields_set == {'a'}


def test_field_with_data_descriptor():
    """The value has to be stored in the instance dictionary, without calling the setter."""

    class Parent(BaseModel):
        a: int
        b: int = 2

    class Child(Parent):
        pass

    def fail(self: Any, value: Any) -> None:
        raise AssertionError('should not be called')

    assert Child(a=1).a == 1
    # Set after a first instance was created:
    type.__setattr__(Child, 'a', property(lambda self: 'property', fail))
    for m in (Child(a=1), Child.model_validate({'a': 1})):
        assert m.a == 'property'
        assert m.__dict__ == {'a': 1, 'b': 2}
    assert Parent(a=1).a == 1


def test_custom_new():
    """`__new__()` can return an instance that already has attributes."""

    class Singleton(BaseModel):
        a: int
        b: int = 2

        def __new__(cls, *args: Any, **kwargs: Any) -> 'Singleton':
            if '_instance' not in cls.__dict__:
                type.__setattr__(cls, '_instance', super().__new__(cls))
            return cls.__dict__['_instance']

    m = Singleton(a=1, b=5)
    m.__dict__['other'] = 1
    assert Singleton(a=2) is m
    assert m.__dict__ == {'a': 2, 'b': 2}
    assert m.model_fields_set == {'a'}


def test_init_called_again():
    m = Model(a=1, b=3)
    m.__dict__['other'] = 1
    m.__init__(a=2)
    assert m.__dict__ == {'a': 2, 'b': 2, 'c': []}
    assert m.model_fields_set == {'a'}


def test_validated_data():
    seen = []

    class WithInfo(BaseModel):
        a: int
        b: int = Field(default_factory=lambda data: data['a'] + 1)
        c: int
        d: int = 0

        @field_validator('c')
        @classmethod
        def check(cls, value: int, info: ValidationInfo) -> int:
            seen.append(info.data)
            return value

    m = WithInfo(a=1, c=3, d=4)
    assert m.model_dump() == {'a': 1, 'b': 2, 'c': 3, 'd': 4}
    # The data is the dictionary of the instance, as it isn't copied:
    assert seen[0] == m.__dict__
    assert m.model_fields_set == {'a', 'c', 'd'}


def test_nested_validated_data():
    class Inner(BaseModel):
        x: int
        y: int = Field(default_factory=lambda data: data['x'] * 10)

    class Outer(BaseModel):
        a: int
        inner: Inner
        b: int = Field(default_factory=lambda data: data['a'] + data['inner'].y)

    assert Outer(a=1, inner={'x': 2}).b == 21


def test_model_validators():
    class M(Model):
        _private: int = PrivateAttr(default=7)

        @model_validator(mode='wrap')
        @classmethod
        def wrap(cls, value: Any, handler: Any) -> Any:
            return handler(value)

        @model_validator(mode='after')
        def after(self) -> 'M':
            self.__dict__['c'] = [self._private]
            return self

    m = M.model_validate({'a': 1})
    assert m.c == [7]
    assert m.model_fields_set == {'a'}


@pytest.mark.parametrize(
    'copy_model',
    [copy.copy, copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m)), lambda m: m.model_copy()],
    ids=['copy', 'deepcopy', 'pickle', 'model_copy'],
)
def test_copies(copy_model: Any):
    m = Model(a=1, c=[1])
    m2 = copy_model(m)
    assert m2 == m
    assert type(m2.__pydantic_fields_set__) is set
    m2.a = 5
    m2.b = 6
    assert m.a == 1
    assert m.model_fields_set == {'a', 'c'}
    assert m2.model_fields_set == {'a', 'b', 'c'}


def test_root_model():
    M = RootModel[int]
    assert M(1).model_fields_set == {'root'}
    assert M.model_validate(1).model_fields_set == {'root'}

    class WithDefault(RootModel[int]):
        root: int = 3

    assert WithDefault().model_fields_set == set()
    m1, m2 = WithDefault(1), WithDefault(1)
    m1.model_fields_set.clear()
    assert m2.model_fields_set == {'root'}


def test_revalidation_keeps_fields_set():
    class Always(BaseModel):
        model_config = ConfigDict(revalidate_instances='always')
        a: int
        b: int = 2

    m = Always(a=1)
    m2 = Always.model_validate(m)
    assert m2 is not m
    assert m2.model_fields_set == {'a'}
    assert m2.__dict__ == {'a': 1, 'b': 2}


@pytest.mark.skipif(
    not supports_compact_state or sys.version_info < (3, 13), reason='Depends on the layout of instances'
)
def test_no_instance_dictionary():
    import gc

    m = Model(a=1)
    assert not any(type(o) in (dict, set) for o in gc.get_referents(m))
