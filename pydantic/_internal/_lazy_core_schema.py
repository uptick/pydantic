"""Drop the core schema of complete classes, and generate it again when it is needed.

Once the validator and serializer of a class are built, its core schema is only needed to build another
class that references it, or to generate a JSON Schema. Core schemas are large (tens of dictionaries per
class), so only the most recently used ones are kept.
"""

from __future__ import annotations

from threading import Lock, local
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast
from weakref import ref

if TYPE_CHECKING:
    from pydantic_core import CoreConfig, CoreSchema

    from ..main import BaseModel
    from ..type_adapter import TypeAdapter
    from ._namespace_utils import NsResolver

MAX_RECENT = 64
"""The number of core schemas to keep."""

T = TypeVar('T')


class _RecentSchemas:
    """Tracks the objects for which the core schema is currently available, in the order they were used.

    Only weak references are kept, so that classes can still be garbage collected.
    """

    __slots__ = ('_lock', '_refs')

    def __init__(self) -> None:
        self._lock = Lock()
        self._refs: dict[int, ref[LazyCoreSchema[Any]]] = {}

    def add(self, lazy_schema: LazyCoreSchema[Any]) -> None:
        key = id(lazy_schema)
        with self._lock:
            self._refs.pop(key, None)
            self._refs[key] = ref(lazy_schema)
            while len(self._refs) > MAX_RECENT:
                self._drop(next(iter(self._refs)))

    def clear(self) -> None:
        with self._lock:
            for key in list(self._refs):
                self._drop(key)

    def _drop(self, key: int) -> None:
        lazy_schema = self._refs.pop(key)()
        if lazy_schema is not None:
            lazy_schema._schema = None


recent_schemas = _RecentSchemas()


class _Generating(local):
    """The objects whose dropped core schema is being generated in the current thread."""

    def __init__(self) -> None:
        self.owners: set[Any] = set()


_generating = _Generating()


class LazyCoreSchema(Generic[T]):
    """A descriptor set as `__pydantic_core_schema__` on a class, resolving to its core schema."""

    __slots__ = ('_owner', '_schema', '__weakref__')

    def __init__(self, owner: T, schema: CoreSchema) -> None:
        self._owner = owner
        self._schema: CoreSchema | None = schema
        recent_schemas.add(self)

    def __get__(self, instance: Any, owner: Any = None) -> CoreSchema:
        return self.resolve()

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return LazyCoreSchema, (self._owner, self.resolve())

    def resolve(self) -> CoreSchema:
        schema = self._schema
        if schema is None:
            schema = self._schema = self._generate()
        recent_schemas.add(self)
        return schema

    def resolve_nested(self) -> CoreSchema | None:
        """Get the schema to use it in another one.

        Returns `None` if this schema is already being generated, as happens with recursive models. In this case,
        the caller has to generate the schema in place.
        """
        return None if self._owner in _generating.owners else self.resolve()

    def _generate(self) -> CoreSchema:
        _generating.owners.add(self._owner)
        try:
            return generate_model_schema(cast('type[BaseModel]', self._owner))
        finally:
            _generating.owners.discard(self._owner)


class LazyAdapterCoreSchema(LazyCoreSchema['TypeAdapter[Any]']):
    """The core schema of a type adapter."""

    __slots__ = ()

    def _generate(self) -> CoreSchema:
        return generate_adapter_schema(self._owner)


def generate_adapter_schema(adapter: TypeAdapter[Any]) -> CoreSchema:
    from ._config import ConfigWrapper
    from ._generate_schema import GenerateSchema
    from ._namespace_utils import NamespacesTuple, NsResolver

    ns_resolver = NsResolver(
        namespaces_tuple=NamespacesTuple(locals={}, globals=adapter._globalns), parent_namespace={}
    )
    generate_schema = GenerateSchema(ConfigWrapper(adapter._config), ns_resolver)
    return generate_schema.clean_schema(generate_schema.generate_schema(adapter._type))


def schema_and_config(owner: type[BaseModel] | TypeAdapter[Any]) -> tuple[CoreSchema, CoreConfig]:
    """Get the arguments `SchemaValidator` and `SchemaSerializer` were created with (called from Rust, when pickling)."""
    from ._config import ConfigWrapper

    if isinstance(owner, type):
        config_wrapper = ConfigWrapper(owner.model_config, check=False)
        return owner.__pydantic_core_schema__, config_wrapper.core_config(title=owner.__name__)
    return owner.core_schema, ConfigWrapper(owner._config).core_config(None)


def generate_model_schema(cls: type[BaseModel]) -> CoreSchema:
    from ._config import ConfigWrapper
    from ._generate_schema import GenerateSchema
    from ._generics import get_model_typevars_map
    from ._namespace_utils import NsResolver

    generate_schema = GenerateSchema(
        ConfigWrapper(cls.model_config, check=False), NsResolver(), get_model_typevars_map(cls)
    )
    return generate_schema.clean_schema(generate_schema.generate_schema(cls))


def existing_core_schema(cls: type[Any]) -> CoreSchema | None:
    """Get the core schema set on `cls` itself, or `None` if it isn't available and has to be generated in place."""
    from ._deferred_build import build, is_deferred
    from ._mock_val_ser import MockCoreSchema

    if is_deferred(cls):
        build(cls)
    schema = cls.__dict__.get('__pydantic_core_schema__')
    if isinstance(schema, LazyCoreSchema):
        return schema.resolve_nested()
    if schema is None or isinstance(schema, MockCoreSchema):
        return None
    return schema


def can_generate_again(cls: type[BaseModel], ns_resolver: NsResolver) -> bool:
    """Whether the core schema can be generated later, giving the same result.

    Classes using names from the namespace they were defined in can't be supported, as this namespace may no
    longer exist.
    """
    return not ns_resolver.parent_namespace_used and cls.__pydantic_generic_metadata__['origin'] is None
