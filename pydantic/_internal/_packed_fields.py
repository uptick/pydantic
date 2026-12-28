"""Keep the fields of a complete model in a compact form, until something accesses `model_fields`.

A `FieldInfo` instance has close to thirty attributes and holds a few collections, while most fields only have an
annotation and a default value. Once the validator and serializer of a model are built, the `FieldInfo` instances are
rarely needed, so only the attributes that differ from their default value are kept.
"""

from __future__ import annotations

import sys
from collections import deque
from collections.abc import Collection, Iterator
from itertools import compress, repeat
from operator import attrgetter, is_not
from threading import RLock
from typing import TYPE_CHECKING, Any, NamedTuple

from pydantic_core import PydanticUndefined

from ._import_utils import import_cached_field_info

if TYPE_CHECKING:
    from ..fields import FieldInfo
    from ..main import BaseModel

# The attributes of `FieldInfo` with an immutable default value. This has to include all the attributes, except the
# ones in `_COLLECTIONS`. The annotation comes first, see `PackedFields.annotations()`.
_DEFAULTS: dict[str, Any] = {
    'annotation': None,
    'default': PydanticUndefined,
    'default_factory': None,
    'alias': None,
    'alias_priority': None,
    'validation_alias': None,
    'serialization_alias': None,
    'title': None,
    'field_title_generator': None,
    'description': None,
    'examples': None,
    'exclude': None,
    'exclude_if': None,
    'discriminator': None,
    'deprecated': None,
    'json_schema_extra': None,
    'frozen': None,
    'validate_default': None,
    'repr': True,
    'init': None,
    'init_var': None,
    'kw_only': None,
    '_complete': True,
    '_original_assignment': PydanticUndefined,
    '_original_annotation': PydanticUndefined,
    '_final': True,
}
_COLLECTIONS = ('metadata', '_qualifiers', '_attributes_set')

_NAMES = tuple(_DEFAULTS)
_DEFAULT_VALUES = tuple(_DEFAULTS.values())
_get_values = attrgetter(*_NAMES)
_INDEXES = range(len(_NAMES))
_ORIGINAL_ASSIGNMENT = _NAMES.index('_original_assignment')
_ORIGINAL_ANNOTATION = _NAMES.index('_original_annotation')
_MISSING = object()


class _Layout(NamedTuple):
    """Describes the values kept for a field. There are few different ones, so they are shared between fields."""

    indexes: tuple[int, ...]
    """The indexes in `_NAMES` of the attributes that are kept."""
    has_metadata: bool
    has_qualifiers: bool
    attributes_set: tuple[str, ...] | None
    """The keys of `_attributes_set`, or `None` if its values are not the ones of the attributes and have to be kept."""


_layouts: dict[_Layout, _Layout] = {}

_lock = RLock()


class PackedFields:
    """A descriptor set as `__pydantic_fields__` on a class, replacing itself with the actual fields on first access."""

    __slots__ = ('_layouts', '_values', 'names')

    def __init__(self, fields: dict[str, FieldInfo], keep_original: bool) -> None:
        values: list[Any] = []
        self.names = tuple(fields)
        self._layouts = tuple([_pack_field(field_info, values, keep_original) for field_info in fields.values()])
        self._values = tuple(values)

    def __get__(self, instance: Any, owner: type[Any]) -> dict[str, FieldInfo]:
        with _lock:
            for cls in owner.__mro__:
                fields = cls.__dict__.get('__pydantic_fields__')
                if fields is self:
                    fields = self.unpack()
                    type.__setattr__(cls, '__pydantic_fields__', fields)
                    return fields
                elif fields is not None:
                    # Another thread was faster:
                    return fields
        return self.unpack()

    def __reduce__(self) -> tuple[Any, ...]:
        return dict, (self.unpack(),)

    def unpack(self) -> dict[str, FieldInfo]:
        """Create the `FieldInfo` instances."""
        values = iter(self._values)
        return {name: _unpack_field(layout, values) for name, layout in zip(self.names, self._layouts, strict=True)}

    def annotations(self) -> dict[str, Any]:
        """Get the `annotation` attribute of the fields."""
        annotations: dict[str, Any] = {}
        position = 0
        for name, layout in zip(self.names, self._layouts, strict=True):
            annotations[name] = self._values[position] if layout.indexes and layout.indexes[0] == 0 else None
            position += (
                len(layout.indexes)
                + layout.has_metadata
                + layout.has_qualifiers
                + (1 if layout.attributes_set is None else 0)
            )
        return annotations


def _pack_field(field_info: FieldInfo, values: list[Any], keep_original: bool) -> _Layout:
    field_values = _get_values(field_info)
    is_kept = list(map(is_not, field_values, _DEFAULT_VALUES))
    if not keep_original and is_kept[_ORIGINAL_ANNOTATION] and _has_no_parameters(field_info._original_annotation):
        is_kept[_ORIGINAL_ASSIGNMENT] = is_kept[_ORIGINAL_ANNOTATION] = False
    values.extend(compress(field_values, is_kept))

    if metadata := field_info.metadata:
        values.append(tuple(metadata))
    if qualifiers := field_info._qualifiers:
        values.append(frozenset(qualifiers))

    attributes_set = field_info._attributes_set
    attributes_set_names = tuple(attributes_set)
    if any(map(is_not, attributes_set.values(), map(getattr, repeat(field_info), attributes_set, repeat(_MISSING)))):
        attributes_set_names = None
        values.append(attributes_set)

    layout = _Layout(tuple(compress(_INDEXES, is_kept)), bool(metadata), bool(qualifiers), attributes_set_names)
    return _layouts.setdefault(layout, layout)


def _unpack_field(layout: _Layout, values: Iterator[Any]) -> FieldInfo:
    FieldInfo_ = import_cached_field_info()
    field_info = FieldInfo_.__new__(FieldInfo_)
    field_values = list(_DEFAULT_VALUES)
    for index in layout.indexes:
        field_values[index] = next(values)
    deque(map(setattr, repeat(field_info), _NAMES, field_values), maxlen=0)

    field_info.metadata = list(next(values)) if layout.has_metadata else []
    field_info._qualifiers = next(values) if layout.has_qualifiers else frozenset()
    if layout.attributes_set is None:
        # (copied, as this instance can be mutated)
        field_info._attributes_set = dict(next(values))
    else:
        field_info._attributes_set = {name: getattr(field_info, name) for name in layout.attributes_set}
    return field_info


def _has_no_parameters(annotation: Any) -> bool:
    """Whether the annotation is known to not reference type parameters, which would have to be substituted."""
    if isinstance(annotation, type):
        generic_metadata = getattr(annotation, '__pydantic_generic_metadata__', None)
        parameters = generic_metadata['parameters'] if generic_metadata else getattr(annotation, '__parameters__', ())
    else:
        parameters = getattr(annotation, '__parameters__', None)
    return parameters == ()


def _reference_counts(objects: Collection[Any]) -> int:
    return max(map(sys.getrefcount, objects), default=0)


# The reference count of an object that is only referenced by a collection:
_UNREFERENCED = _reference_counts({'': object()}.values()) if hasattr(sys, 'getrefcount') else -1


def pack_fields(cls: type[BaseModel]) -> None:
    """Pack the fields of a complete model.

    This does nothing if the fields are referenced by something else than the model, as in this case the instances could
    be mutated.
    """
    fields = cls.__dict__.get('__pydantic_fields__')
    if type(fields) is not dict or not fields:
        return
    FieldInfo_ = import_cached_field_info()
    if any(type(field_info) is not FieldInfo_ or not field_info._complete for field_info in fields.values()):
        return

    # Only leave the reference from the list, in addition to the one from the class:
    fields = [fields]
    if _reference_counts(fields[0].values()) > _UNREFERENCED or _reference_counts(fields) > _UNREFERENCED + 1:
        return

    keep_original = bool(cls.__pydantic_generic_metadata__['parameters'])
    cls.__pydantic_fields__ = PackedFields(fields[0], keep_original)  # pyright: ignore[reportAttributeAccessIssue]


def _find_fields(cls: type[Any]) -> dict[str, FieldInfo] | PackedFields | None:
    for base in cls.__mro__:
        fields = base.__dict__.get('__pydantic_fields__')
        if fields is not None:
            return fields
    return None


def peek_fields(cls: type[Any]) -> dict[str, FieldInfo]:
    """Get the fields of a class to only read them.

    Unlike with `cls.__pydantic_fields__`, the fields stay packed.
    """
    fields = _find_fields(cls)
    if fields is None:
        return {}
    return fields.unpack() if isinstance(fields, PackedFields) else fields


def field_names(cls: type[Any]) -> Collection[str]:
    """Get the names of the fields of a class."""
    fields = _find_fields(cls)
    if fields is None:
        return ()
    return fields.names if isinstance(fields, PackedFields) else fields.keys()


def own_field_annotations(cls: type[Any]) -> dict[str, Any] | None:
    """Get the annotations of the fields set on the class itself (i.e. not on a parent)."""
    fields = cls.__dict__.get('__pydantic_fields__')
    if fields is None:
        return None
    if isinstance(fields, PackedFields):
        return fields.annotations()
    return {name: field_info.annotation for name, field_info in fields.items()}
