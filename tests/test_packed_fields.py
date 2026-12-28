"""Tests for the compact form in which the fields of complete models are kept."""

import copy
import pickle
from typing import Annotated, Any, Generic, Optional, TypeVar

import pytest
from annotated_types import Gt

from pydantic import BaseModel, Field, computed_field, create_model
from pydantic._internal._packed_fields import _COLLECTIONS, _DEFAULTS, PackedFields, field_names, peek_fields
from pydantic.fields import FieldInfo


def is_packed(model: type[BaseModel]) -> bool:
    return isinstance(model.__dict__['__pydantic_fields__'], PackedFields)


class Model(BaseModel):
    plain: int
    with_default: str = 'a'
    constrained: Annotated[int, Gt(1), Field(description='desc')] = 3
    aliased: int | None = Field(default=None, alias='Aliased', examples=[1], json_schema_extra={'x': 1})
    factory: list[int] = Field(default_factory=list, exclude=True, repr=False, frozen=True)


def test_all_attributes_are_handled():
    assert {*_DEFAULTS, *_COLLECTIONS} == set(FieldInfo.__slots__)

    default = FieldInfo()
    for name, value in _DEFAULTS.items():
        if name != '_final':
            assert getattr(default, name) is value, name


def test_unpacked_on_access():
    class Sub(Model):
        extra: int = 1

    assert is_packed(Sub)
    assert tuple(field_names(Sub)) == ('plain', 'with_default', 'constrained', 'aliased', 'factory', 'extra')
    peeked = peek_fields(Sub)
    assert is_packed(Sub)

    fields = Sub.model_fields
    assert not is_packed(Sub)
    assert Sub.model_fields is fields
    assert Sub.__pydantic_fields__ is fields
    for name, field_info in fields.items():
        for attribute in FieldInfo.__slots__:
            assert getattr(field_info, attribute) == getattr(peeked[name], attribute)


def test_same_content():
    fields = Model.model_fields
    assert fields['plain'].annotation is int
    assert fields['plain'].is_required()
    assert fields['constrained'].metadata == [Gt(1)]
    assert fields['constrained'].description == 'desc'
    assert fields['constrained'].default == 3
    assert fields['aliased'].alias == fields['aliased'].validation_alias == 'Aliased'
    assert fields['aliased'].examples == [1]
    assert fields['factory'].default_factory is list
    assert fields['factory'].exclude is True
    assert repr(fields['with_default']) == "FieldInfo(annotation=str, required=False, default='a')"


def test_mutation_is_kept():
    class M(BaseModel):
        a: int = 1

    M.model_fields['a'].default = 2
    M.model_fields['a'].metadata.append(Gt(5))
    M.model_rebuild(force=True)

    assert M.model_fields['a'].default == 2
    assert M().a == 2
    with pytest.raises(ValueError):
        M(a=3)


def test_unpacked_from_subclass():
    class Base(BaseModel):
        a: int = 1

    class Sub(Base):
        pass

    del Sub.__pydantic_fields__
    assert is_packed(Base)
    assert Sub.__pydantic_fields__ is Base.__pydantic_fields__
    assert not is_packed(Base)


def test_inherited_and_overridden():
    class Sub(Model):
        plain: str = 'x'  # pyright: ignore

    assert Sub.model_fields['plain'].annotation is str
    assert Sub.model_fields['constrained'].metadata == [Gt(1)]
    assert Sub.model_fields['constrained'] is not Model.model_fields['constrained']
    assert Sub(Aliased=1).aliased == 1


def test_incomplete_model():
    class Incomplete(BaseModel):
        a: 'Later'  # noqa: F821
        b: int = 1

    assert not is_packed(Incomplete)
    assert not Incomplete.__pydantic_fields_complete__

    Incomplete.model_rebuild(_types_namespace={'Later': int})
    assert is_packed(Incomplete)
    assert Incomplete.__pydantic_fields_complete__
    assert Incomplete.model_fields['a'].annotation is int


def test_generic():
    T = TypeVar('T')

    class Base(BaseModel):
        plain: list[int] = []

    class Gen(Base, Generic[T]):
        item: T
        items: Annotated[list[T], Field(min_length=1)]

    model = Gen[int]
    assert model.model_fields['item'].annotation is int
    assert model.model_fields['items'].annotation == list[int]
    assert model.model_fields['plain'].annotation == list[int]
    assert model(item='1', items=['2']).model_dump() == {'plain': [], 'item': 1, 'items': [2]}
    with pytest.raises(ValueError):
        model(item=1, items=[])


def test_generic_with_forward_reference():
    T = TypeVar('T')

    class Gen(BaseModel, Generic[T]):
        item: T
        later: Optional['LaterDefined'] = None

    model = Gen[int]

    class LaterDefined(BaseModel):
        a: int

    model.model_rebuild()
    assert model(item=1, later={'a': '2'}).model_dump() == {'item': 1, 'later': {'a': 2}}


def test_fields_in_use_stay_the_same():
    seen: list[Any] = []

    class M(BaseModel):
        a: int = 1

        @classmethod
        def __get_pydantic_core_schema__(cls, source, handler):
            seen.append(cls.__pydantic_fields__)
            return handler(source)

    assert M.model_fields is seen[0]


def test_signature():
    class M(BaseModel):
        a: int
        b: str = Field('x', alias='bee')

    class Sub(M):
        c: float = 1.0

    assert str(M.__signature__) == "(*, a: int, bee: str = 'x') -> None"
    assert M.__signature__ is M.__signature__
    assert str(Sub.__signature__) == "(*, a: int, bee: str = 'x', c: float = 1.0) -> None"
    with pytest.raises(AttributeError, match='class-only'):
        M(a=1).__signature__


def test_shared_empty_containers():
    class A(BaseModel):
        x: int = 1

    class B(BaseModel):
        x: int = 1

    assert A.__pydantic_computed_fields__ is B.__pydantic_computed_fields__
    with pytest.raises(TypeError, match='shared between Pydantic models'):
        A.__pydantic_computed_fields__['a'] = 1

    a = A()
    a.x = 2
    assert (a.x, B().x) == (2, 1)
    assert list(A.__pydantic_setattr_handlers__) == ['x']
    assert not B.__pydantic_setattr_handlers__

    class C(A):
        _private: int = 3

        @computed_field
        def y(self) -> int:
            return self.x + self._private

    assert C().model_dump() == {'x': 1, 'y': 4}
    assert not A.__private_attributes__


def test_copy_and_pickle():
    packed = Model.__dict__['__pydantic_fields__']
    if not isinstance(packed, PackedFields):
        packed = PackedFields(packed, False)
    for copied in (copy.deepcopy(packed), pickle.loads(pickle.dumps(PackedFields({'a': FieldInfo()}, False)))):
        assert isinstance(copied, dict)

    assert copy.deepcopy(create_model('M', a=(int, 1)).__pydantic_computed_fields__) == {}
