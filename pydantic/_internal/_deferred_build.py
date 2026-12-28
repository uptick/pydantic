"""Build the validator and serializer of models the first time they are needed.

This is similar to the `defer_build` configuration value, but applies to all the models (including the ones from
libraries), and gives the same validators and serializers as if they were built when the class is defined, as models are
built after the ones they reference. Errors in the definition of a model are only raised once it is used.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from ._mock_val_ser import set_model_mocks

if TYPE_CHECKING:
    from ..main import BaseModel

enabled = os.getenv('PYDANTIC_DEFER_BUILD', '').lower() in ('1', 'true')
"""Whether to defer the build of models."""


class _DeferredAttribute:
    """A descriptor building the model on first access. The same instances are set on all the models."""

    __slots__ = ('_name',)

    def __init__(self, name: str) -> None:
        self._name = name

    def __get__(self, instance: Any, owner: type[BaseModel]) -> Any:
        # `owner` can be a subclass that is being created:
        cls = next(base for base in owner.__mro__ if base.__dict__.get(self._name) is self)
        build(cls)
        return getattr(cls, self._name)

    def __reduce__(self) -> str:
        # When classes are pickled by value, the same instances have to be used:
        return next(name for name, value in globals().items() if value is self)


_CORE_SCHEMA = _DeferredAttribute('__pydantic_core_schema__')
_VALIDATOR = _DeferredAttribute('__pydantic_validator__')
_SERIALIZER = _DeferredAttribute('__pydantic_serializer__')


def can_defer(cls: type[BaseModel]) -> bool:
    """Whether building the model later gives the same result."""
    from ..main import BaseModel

    return (
        cls.__pydantic_fields_complete__
        # The return types are only known once the model is built:
        and not cls.__pydantic_decorators__.computed_fields
        # The method is expected to be called when the class is defined:
        and cls.__pydantic_on_complete__.__func__ is BaseModel.__pydantic_on_complete__.__func__  # pyright: ignore[reportFunctionMemberAccess]
    )


def defer(cls: type[BaseModel]) -> None:
    cls.__pydantic_core_schema__ = _CORE_SCHEMA  # pyright: ignore[reportAttributeAccessIssue]
    cls.__pydantic_validator__ = _VALIDATOR  # pyright: ignore[reportAttributeAccessIssue]
    cls.__pydantic_serializer__ = _SERIALIZER  # pyright: ignore[reportAttributeAccessIssue]


def is_deferred(cls: type[Any]) -> bool:
    return isinstance(cls, type) and cls.__dict__.get('__pydantic_validator__') is _VALIDATOR


def build(cls: type[Any]) -> None:
    """Build the model if it is deferred. As when defining a class, it can be left incomplete."""
    from ..main import _rebuild_lock

    with _rebuild_lock:
        if is_deferred(cls):
            # Used by other threads while building, by recursive models, and if building fails:
            set_model_mocks(cls)
            cls.model_rebuild(raise_errors=False, _types_namespace={})


def build_all() -> int:
    """Build all the deferred models, raising the errors in their definition. Returns the number of models."""
    from ..main import BaseModel

    count = 0
    seen: set[type[Any]] = set()
    remaining: list[type[Any]] = [BaseModel]
    while remaining:
        for cls in type.__subclasses__(remaining.pop()):
            if cls not in seen:
                seen.add(cls)
                remaining.append(cls)
                if is_deferred(cls):
                    build(cls)
                    count += 1
    return count
