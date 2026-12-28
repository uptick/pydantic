import gc
import pickle
import weakref
from typing import Annotated, Literal, Optional, Union

import pytest

from pydantic import BaseModel, Field, TypeAdapter
from pydantic._internal._lazy_core_schema import LazyCoreSchema, recent_schemas

SomeLiteral = Literal['a', 'b']


class A(BaseModel):
    kind: SomeLiteral
    b: 'Optional[B]' = None


class B(BaseModel):
    kind: Literal['c']
    a: Optional[A] = None


class Union_(BaseModel):
    x: Annotated[Union[A, B], Field(discriminator='kind')]


adapter = TypeAdapter(list[A])


@pytest.fixture(autouse=True)
def drop_schemas():
    A.model_rebuild()
    recent_schemas.clear()


@pytest.mark.parametrize('cls', [A, B, Union_])
def test_generated_again(cls: type[BaseModel]):
    lazy_schema = cls.__dict__['__pydantic_core_schema__']
    assert isinstance(lazy_schema, LazyCoreSchema)
    assert lazy_schema._schema is None

    schema = cls.__pydantic_core_schema__
    assert isinstance(schema, dict)
    assert cls.__pydantic_core_schema__ is schema

    json_schema = cls.model_json_schema()
    recent_schemas.clear()
    assert cls.model_json_schema() == json_schema


def test_nested_in_new_model():
    class Model(BaseModel):
        a: list[A]
        u: Union_

    m = Model(a=[{'kind': 'a', 'b': {'kind': 'c'}}], u={'x': {'kind': 'c'}})
    assert m.a[0].b == B(kind='c')
    assert m.u.x == B(kind='c')


def test_type_adapter():
    assert isinstance(adapter.core_schema, dict)
    recent_schemas.clear()
    assert adapter.json_schema()['type'] == 'array'
    assert pickle.loads(pickle.dumps(adapter.validator)).validate_python([{'kind': 'a'}]) == [A(kind='a')]


@pytest.mark.parametrize('attr', ['__pydantic_validator__', '__pydantic_serializer__'])
def test_pickle(attr: str):
    obj = pickle.loads(pickle.dumps(getattr(A, attr)))
    assert type(obj) is type(getattr(A, attr))


def test_local_names_keep_schema():
    Local = int

    class NotUsed(BaseModel):
        x: int

    class Used(BaseModel):
        x: 'Local'

    assert isinstance(NotUsed.__dict__['__pydantic_core_schema__'], LazyCoreSchema)
    assert isinstance(Used.__dict__['__pydantic_core_schema__'], dict)
    assert isinstance(TypeAdapter(list['Local'])._core_schema, dict)
    assert Local is int


def test_class_not_kept_alive():
    class Model(BaseModel):
        x: int

    ref = weakref.ref(Model)
    del Model
    gc.collect()
    gc.collect()
    assert ref() is None
