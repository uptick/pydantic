import functools
import inspect
from collections import OrderedDict, defaultdict, deque
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest

from pydantic import BaseModel, RootModel
from pydantic._internal._decorators import count_positional_required_params, inspect_validator
from pydantic._internal._fields import _signature_takes_argument, takes_validated_data_argument
from pydantic._internal._utils import can_be_positional, get_positional_parameters
from pydantic.errors import PydanticUserError


class Methods:
    def __call__(self, a): ...

    def one(self, a): ...

    def two(self, a, b=1): ...

    def default(self, a=1, *, c): ...

    def only_self(self): ...

    def variadic(*args): ...

    def self_default(self=None): ...

    @classmethod
    def cls_method(cls, a, b): ...

    @staticmethod
    def static(a, **kwargs): ...


class VariadicCall:
    def __call__(*args, **kwargs): ...


class CustomSignature:
    __signature__ = inspect.Signature([inspect.Parameter('x', inspect.Parameter.POSITIONAL_ONLY)])

    def __call__(self, a, b, c): ...


def decorated(a, b): ...


@functools.wraps(decorated)
def wrapper(*args, **kwargs): ...


def with_attribute(a): ...


with_attribute.x = 1

m = Methods()
functions = {
    'none': lambda: None,
    'one': lambda a: None,
    'one_default': lambda a=1: None,
    'one_and_default': lambda a, b=1: None,
    'two': lambda a, b: None,
    'three': lambda a, b, c: None,
    'all_defaults': lambda a=1, b=2: None,
    'args': lambda *args: None,
    'one_args': lambda a, *args: None,
    'kwargs': lambda **kwargs: None,
    'one_kwargs': lambda a, **kwargs: None,
    'keyword': lambda *, a: None,
    'one_keyword': lambda a, *, b=1: None,
    'positional_only': lambda a, /, b: None,
    'method_one': m.one,
    'method_two': m.two,
    'method_default': m.default,
    'method_only_self': m.only_self,
    'method_variadic': m.variadic,
    'method_self_default': m.self_default,
    'class_method': m.cls_method,
    'static_method': m.static,
    'unbound': Methods.two,
    'instance': m,
    'variadic_instance': VariadicCall(),
    'custom_signature': CustomSignature(),
    'wrapper': wrapper,
    'with_attribute': with_attribute,
    'partial': functools.partial(decorated, 1),
    'builtin': len,
    'builtin_method': [].append,
}


@pytest.mark.parametrize('name', functions)
def test_same_as_signature(name: str):
    function = functions[name]
    signature = inspect.signature(function)
    parameters = get_positional_parameters(function)
    if parameters is not None:
        positional = [p for p in signature.parameters.values() if can_be_positional(p)]
        assert parameters.count == len(positional)
        assert parameters.required == sum(p.default is inspect.Parameter.empty for p in positional)
        assert parameters.has_others == (len(positional) != len(signature.parameters))

    assert takes_validated_data_argument(function) == _signature_takes_argument(function)

    for mode, expected in ('after', {1: False, 2: True}), ('wrap', {2: False, 3: True}):
        count = count_positional_required_params(signature)
        if count in expected:
            assert inspect_validator(function, mode=mode, type='field') is expected[count]
        else:
            with pytest.raises(PydanticUserError, match='Unrecognized field validator function signature'):
                inspect_validator(function, mode=mode, type='field')


def test_functions_use_fast_path():
    slow = {name for name, function in functions.items() if get_positional_parameters(function) is None}
    assert slow == {
        'method_variadic',
        'variadic_instance',
        'custom_signature',
        'wrapper',
        'with_attribute',
        'partial',
        'builtin',
        'builtin_method',
    }


class M(BaseModel):
    a: int = 1


class CustomInit(BaseModel):
    def __init__(self, data):
        super().__init__()


class TakesArgument:
    def __init__(self, data): ...


types: list[Any] = [
    list, dict, set, frozenset, tuple, str, int, float, bool, bytes, object, OrderedDict, defaultdict, deque, Decimal,
    UUID, M, RootModel[int], CustomInit, TakesArgument, Methods,
]  # fmt: skip


@pytest.mark.parametrize('tp', types, ids=lambda tp: tp.__name__)
def test_default_factory_types(tp: Any):
    for _ in range(2):
        assert takes_validated_data_argument(tp) == _signature_takes_argument(tp)


def test_does_not_copy_modules(monkeypatch: pytest.MonkeyPatch):
    """`inspect.signature()` is slow, and creates reference cycles, for types defined in C."""
    takes_validated_data_argument(list)
    monkeypatch.setattr(inspect, 'signature', None)
    assert not takes_validated_data_argument(list)
