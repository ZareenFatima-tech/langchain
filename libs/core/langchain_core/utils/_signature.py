"""Signature inspection that does not evaluate annotations."""

import functools
import inspect
import sys
from collections.abc import Callable, Mapping
from typing import Any

if sys.version_info >= (3, 14):
    from annotationlib import Format


def _uncached_signature_parameters(
    obj: Callable[..., Any],
) -> Mapping[str, inspect.Parameter]:
    if sys.version_info >= (3, 14):
        signature = inspect.signature(obj, annotation_format=Format.FORWARDREF)
    else:
        signature = inspect.signature(obj)
    return signature.parameters


@functools.lru_cache(maxsize=1024)
def _cached_signature_parameters(
    obj: Callable[..., Any],
) -> Mapping[str, inspect.Parameter]:
    return _uncached_signature_parameters(obj)


def _signature_parameters(obj: Callable[..., Any]) -> Mapping[str, inspect.Parameter]:
    """Get the parameters of a callable without evaluating its annotations.

    On Python 3.14+, annotations are evaluated lazily, so `inspect.signature` raises
    `NameError` for annotations that reference names imported only under
    `TYPE_CHECKING`. Use this when only parameter names or kinds are needed.

    Results are cached (bounded, `maxsize=1024`) because this is called on every
    `Runnable` / `BaseTool` / `BaseRetriever` invocation for the same callables,
    and `inspect.signature` re-parses the callable each time. The returned
    mapping is the immutable `mappingproxy` produced by `inspect`, so sharing
    it between callers is safe.

    Two kinds of callables bypass the cache and are inspected on every call:

    - Unhashable callables (e.g. instances of a class defining `__eq__`
      without `__hash__`), which cannot be `lru_cache` keys.
    - Callables carrying an explicit `__signature__`, which may be reassigned
      at runtime; caching would serve the stale parameters.

    Args:
        obj: The callable to inspect.

    Returns:
        The callable's parameters, keyed by name.
    """
    try:
        hash(obj)
    except TypeError:
        return _uncached_signature_parameters(obj)
    if getattr(obj, "__signature__", None) is not None:
        return _uncached_signature_parameters(obj)
    return _cached_signature_parameters(obj)
