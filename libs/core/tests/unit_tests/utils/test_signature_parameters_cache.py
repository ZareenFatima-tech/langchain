"""`_signature_parameters` caches `inspect.signature` per callable (#42416)."""

import functools
import inspect
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.utils import (
    accepts_config,
    accepts_context,
    accepts_run_manager,
)
from langchain_core.utils._signature import _signature_parameters


@pytest.fixture
def signature_calls(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Count `inspect.signature` calls made while the test runs."""
    calls: list[Any] = []
    original = inspect.signature

    def counting(obj: Any, *args: Any, **kwargs: Any) -> inspect.Signature:
        calls.append(obj)
        return original(obj, *args, **kwargs)

    monkeypatch.setattr(inspect, "signature", counting)
    return calls


def test_repeated_calls_inspect_once(signature_calls: list[Any]) -> None:
    def func(x: int, config: Any = None) -> int:  # noqa: ARG001
        return x

    for _ in range(10):
        assert list(_signature_parameters(func)) == ["x", "config"]
    assert signature_calls == [func]


def test_distinct_callables_cached_separately(signature_calls: list[Any]) -> None:
    def func_a(x: int) -> int:
        return x

    def func_b(y: int, run_manager: Any = None) -> int:  # noqa: ARG001
        return y

    assert list(_signature_parameters(func_a)) == ["x"]
    assert list(_signature_parameters(func_b)) == ["y", "run_manager"]
    assert list(_signature_parameters(func_a)) == ["x"]
    assert list(_signature_parameters(func_b)) == ["y", "run_manager"]
    assert signature_calls == [func_a, func_b]


def test_unhashable_callable_falls_back_uncached(
    signature_calls: list[Any],
) -> None:
    class Unhashable:
        __hash__ = None  # type: ignore[assignment]

        def __call__(self, x: int, config: Any = None) -> int:  # noqa: ARG002
            return x

    obj = Unhashable()
    for _ in range(3):
        assert list(_signature_parameters(obj)) == ["x", "config"]
    assert len(signature_calls) == 3
    assert accepts_config(obj)  # type: ignore[arg-type]


def test_explicit_signature_mutation_is_reflected() -> None:
    def func(x: int) -> int:
        return x

    assert list(_signature_parameters(func)) == ["x"]
    func.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter("only", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    )
    assert list(_signature_parameters(func)) == ["only"]
    func.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter("other", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    )
    assert list(_signature_parameters(func)) == ["other"]


def test_bound_method_cached_across_attribute_access(
    signature_calls: list[Any],
) -> None:
    class Service:
        def run(self, x: int, run_manager: Any = None) -> int:  # noqa: ARG002
            return x

    service = Service()
    assert list(_signature_parameters(service.run)) == ["x", "run_manager"]
    # A fresh bound-method object each access, but equal and equally hashed.
    assert list(_signature_parameters(service.run)) == ["x", "run_manager"]
    assert len(signature_calls) == 1


def test_partial_and_class_cached(signature_calls: list[Any]) -> None:
    def func(x: int, config: Any = None) -> int:  # noqa: ARG001
        return x

    partial = functools.partial(func, config={})
    assert list(_signature_parameters(partial)) == ["x", "config"]
    assert list(_signature_parameters(partial)) == ["x", "config"]

    class Widget:
        def __init__(self, name: str, context: Any = None) -> None:  # noqa: ARG002
            self.name = name

    assert list(_signature_parameters(Widget)) == ["name", "context"]
    assert list(_signature_parameters(Widget)) == ["name", "context"]
    assert signature_calls == [partial, Widget]


def test_signature_errors_are_not_cached(signature_calls: list[Any]) -> None:
    def func(x: int) -> int:
        return x

    bad_partial = functools.partial(func, unknown=1)  # type: ignore[call-arg]
    for _ in range(2):
        with pytest.raises(ValueError, match="incorrect arguments"):
            _signature_parameters(bad_partial)
    assert len(signature_calls) == 2


def test_accepts_helpers_unchanged() -> None:
    def with_config(x: int, config: Any = None) -> int:  # noqa: ARG001
        return x

    def with_run_manager(x: int, run_manager: Any = None) -> int:  # noqa: ARG001
        return x

    def with_context(x: int, context: Any = None) -> int:  # noqa: ARG001
        return x

    def plain(x: int) -> int:
        return x

    checks: list[tuple[Callable[..., Any], tuple[bool, bool, bool]]] = [
        (with_config, (True, False, False)),
        (with_run_manager, (False, True, False)),
        (with_context, (False, False, True)),
        (plain, (False, False, False)),
    ]
    for func, expected in checks:
        # Twice, so the second round exercises the cached path.
        for _ in range(2):
            assert (
                accepts_config(func),
                accepts_run_manager(func),
                accepts_context(func),
            ) == expected


def test_runnable_chain_does_not_reinspect_per_invoke(
    signature_calls: list[Any],
) -> None:
    chain = (
        RunnableLambda(lambda x: x + 1)
        | RunnableLambda(lambda x: x + 1)
        | RunnableLambda(lambda x: x + 1)
    )
    assert chain.invoke(1) == 4  # warm up / populate cache
    signature_calls.clear()
    for _ in range(20):
        assert chain.invoke(1) == 4
    assert signature_calls == []
