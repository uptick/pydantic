import json
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Generic, Literal, Optional, TypeVar

import pytest

from pydantic import (
    BaseModel,
    Field,
    PydanticUserError,
    RootModel,
    TypeAdapter,
    ValidationError,
    computed_field,
    create_model,
    field_serializer,
)
from pydantic._internal import _deferred_build
from pydantic._internal._deferred_build import build_all, is_deferred
from pydantic.errors import PydanticSchemaGenerationError


@pytest.fixture(autouse=True)
def enable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_deferred_build, 'enabled', True)


def test_disabled_by_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.undo()

    class M(BaseModel):
        a: int

    assert not is_deferred(M)
    assert M.__pydantic_complete__


@pytest.mark.parametrize(
    'use',
    [
        lambda M: M(a=1),
        lambda M: M.model_validate({'a': 1}),
        lambda M: M.model_validate_json('{"a": 1}'),
        lambda M: M.model_construct(a=1).model_dump(),
        lambda M: M.model_construct(a=1).model_dump_json(),
        lambda M: M.model_json_schema(),
        lambda M: M.__pydantic_core_schema__['type'],
        lambda M: TypeAdapter(M),
        lambda M: TypeAdapter(list[M]).validate_python([{'a': 1}]),
        lambda M: TypeAdapter(Any).dump_python(M.model_construct(a=1)),
        lambda M: M.model_rebuild(),
        lambda M: build_all(),
    ],
    ids=[
        'init',
        'validate',
        'validate_json',
        'dump',
        'dump_json',
        'json_schema',
        'core_schema',
        'adapter',
        'list_adapter',
        'any_dump',
        'rebuild',
        'build_all',
    ],
)
def test_built_on_first_use(use: Any):
    class M(BaseModel):
        a: int

    assert is_deferred(M)
    assert not M.__pydantic_complete__
    assert list(M.model_fields) == ['a']
    assert str(M.__signature__) == '(*, a: int) -> None'
    assert is_deferred(M)

    use(M)
    assert not is_deferred(M)
    assert M.__pydantic_complete__
    assert M(a='1').model_dump() == {'a': 1}


def test_referenced_models_are_built_first():
    class Cat(BaseModel):
        kind: Literal['cat']

    class Dog(BaseModel):
        kind: Literal['dog'] = 'dog'

    class Owner(BaseModel):
        pet: Annotated[Cat | Dog, Field(discriminator='kind')]

    assert is_deferred(Cat) and is_deferred(Dog) and is_deferred(Owner)
    assert type(Owner(pet={'kind': 'dog'}).pet) is Dog
    assert Cat.__pydantic_complete__ and Dog.__pydantic_complete__
    with pytest.raises(ValidationError):
        Owner(pet={'kind': 'fish'})


class Node(BaseModel):
    value: int
    children: list['Node'] = []
    other: Optional['Other'] = None


class Other(BaseModel):
    node: Node | None = None


def test_recursive_models():
    class Tree(BaseModel):
        name: str
        children: 'list[Tree]' = []

    tree = Tree(name='a', children=[{'name': 'b', 'children': [{'name': 'c'}]}])
    assert tree.children[0].children[0].name == 'c'
    data = {'value': 1, 'children': [{'value': 2, 'children': [], 'other': None}], 'other': {'node': None}}
    assert Node.model_validate(data).model_dump() == data


def test_subclasses():
    class Parent(BaseModel):
        a: int

    class Child(Parent):
        b: int

    assert Child(a=1, b=2).model_dump() == {'a': 1, 'b': 2}
    assert is_deferred(Parent)
    assert Parent(a=1).model_dump() == {'a': 1}


def test_generics():
    T = TypeVar('T')

    class Page(BaseModel, Generic[T]):
        items: list[T]

    class Item(BaseModel):
        x: int

    assert Page[Item](items=[{'x': '1'}]).model_dump() == {'items': [{'x': 1}]}
    assert Page(items=[1, 'a']).items == [1, 'a']


def test_root_model_and_create_model():
    M = create_model('M', a=(int, 1))
    R = RootModel[list[M]]
    assert R([{'a': 2}]).model_dump() == [{'a': 2}]


def test_local_forward_references():
    class M(BaseModel):
        a: int

        @field_serializer('a')
        def ser(self, value: int) -> 'Later':
            return Later(x=value)

    class Later(BaseModel):
        x: int

    M.model_rebuild()
    assert M(a=1).model_dump() == {'a': {'x': 1}}


def test_computed_fields_are_not_deferred():
    class M(BaseModel):
        @computed_field
        def a(self) -> int:
            return 1

    assert not is_deferred(M)
    assert M.model_computed_fields['a'].return_type is int


def test_complete_hook_is_not_deferred():
    called = []

    class M(BaseModel):
        @classmethod
        def __pydantic_on_complete__(cls) -> None:
            called.append(cls)

    assert called == [M]


def test_errors_are_raised_on_use():
    class Unknown:
        pass

    class M(BaseModel):
        a: Unknown

    for _ in range(2):
        with pytest.raises(PydanticSchemaGenerationError, match='Unable to generate pydantic-core schema'):
            M(a=1)

    class N(BaseModel):
        a: Unknown

    with pytest.raises(PydanticSchemaGenerationError):
        build_all()


def test_undefined_name():
    class M(BaseModel):
        a: 'Undefined'  # noqa: F821

    assert not is_deferred(M)
    with pytest.raises(PydanticUserError, match='`M` is not fully defined; you should define `Undefined`'):
        M(a=1)


def test_threads():
    for _ in range(20):
        Inner = create_model('Inner', x=(int, ...))
        M = create_model('M', **{f'f{i}': (list[Inner], ...) for i in range(20)})
        data = {f'f{i}': [{'x': i}] for i in range(20)}
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(lambda _: M(**data).model_dump(), range(16)))
        assert results == [data] * 16


def test_pickle():
    assert pickle.loads(pickle.dumps(Other.model_construct(node=None))) == Other(node=None)
    cloudpickle = pytest.importorskip('cloudpickle')

    class M(BaseModel):
        a: int

    M2 = cloudpickle.loads(cloudpickle.dumps(M))
    assert is_deferred(M)
    assert M2(a='1').a == 1


def test_environment_variable():
    code = (
        'import json\n'
        'from pydantic import BaseModel\n'
        'class M(BaseModel):\n'
        '    a: int\n'
        'before = M.__pydantic_complete__\n'
        "print(json.dumps([before, M(a='1').a, M.__pydantic_complete__]))\n"
    )
    for value, complete in ('1', False), ('0', True):
        output = subprocess.run(
            [sys.executable, '-c', code],
            env={'PYDANTIC_DEFER_BUILD': value, 'PYTHONPATH': ':'.join(sys.path)},
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
        assert json.loads(output) == [complete, 1, True]
