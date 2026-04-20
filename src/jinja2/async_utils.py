import inspect
import operator
import typing as t
from functools import WRAPPER_ASSIGNMENTS
from functools import wraps

from .utils import _PassArg
from .utils import pass_eval_context

if t.TYPE_CHECKING:
    import typing_extensions as te

V = t.TypeVar("V")


def async_variant(normal_func):  # type: ignore
    def decorator(async_func):  # type: ignore
        pass_arg = _PassArg.from_obj(normal_func)

        # Only inject an eval context when the wrapped function doesn't
        # already receive one of Jinja's special first arguments. Filters
        # that already expect an eval context must keep it in place when
        # dispatched to the sync or async implementation.
        need_eval_context = pass_arg is None

        if pass_arg is _PassArg.environment:

            def is_async(args: t.Any) -> bool:
                return t.cast(bool, args[0].is_async)

        elif pass_arg is _PassArg.context:

            def is_async(args: t.Any) -> bool:
                return t.cast(bool, args[0].environment.is_async)

        else:
            # eval_context or no pass_arg – eval_context will be first arg
            def is_async(args: t.Any) -> bool:
                return t.cast(bool, args[0].environment.is_async)

        # Take the doc and annotations from the sync function, but the
        # name from the async function. Pallets-Sphinx-Themes
        # build_function_directive expects __wrapped__ to point to the
        # sync function.  Use ``updated=()`` to avoid leaking the sync
        # function's ``__dict__`` entries into the wrapper; required
        # attributes are set explicitly below.
        async_func_attrs = ("__module__", "__name__", "__qualname__")
        normal_func_attrs = tuple(set(WRAPPER_ASSIGNMENTS).difference(async_func_attrs))

        @wraps(normal_func, assigned=normal_func_attrs, updated=())
        @wraps(async_func, assigned=async_func_attrs, updated=())
        def wrapper(*args, **kwargs):  # type: ignore
            b = is_async(args)

            if need_eval_context:
                args = args[1:]

            if b:
                return async_func(*args, **kwargs)

            return normal_func(*args, **kwargs)

        if need_eval_context:
            wrapper = pass_eval_context(wrapper)

        # Explicitly propagate the pass_arg attribute.  This was
        # previously handled by ``@wraps`` updating ``__dict__`` from
        # the sync function, but we now use ``updated=()`` to keep the
        # wrapper's dict clean.  For the ``need_eval_context`` path,
        # ``pass_eval_context`` already sets the attribute.
        if pass_arg is not None and not need_eval_context:
            wrapper.jinja_pass_arg = pass_arg  # type: ignore[attr-defined]

        wrapper.jinja_async_variant = True  # type: ignore[attr-defined]

        # Store references to the original functions so that tooling
        # (e.g. constant folding in nodes.py) can access them.
        wrapper._sync_func = normal_func  # type: ignore[attr-defined]
        wrapper._async_func = async_func  # type: ignore[attr-defined]
        return wrapper

    return decorator


_common_primitives = (
    int, float, bool, str, list, dict, tuple, type(None),
    set, frozenset, bytes, bytearray,
)
"""Primitive types that are never awaitable. Used as a fast path in
:func:`auto_await` to skip the expensive :func:`inspect.isawaitable`
check.  Uses a tuple so that :func:`isinstance` can match subclasses
(e.g. :class:`~markupsafe.Markup` which is a ``str`` subclass)."""

_sync_iterable_types = {list, tuple, dict, set, frozenset, str, bytes, range}
"""Common built-in iterable types that never implement ``__aiter__``.
Used as a fast path in :func:`auto_aiter` to avoid a ``hasattr`` call."""


async def auto_await(value: t.Union[t.Awaitable["V"], "V"]) -> "V":
    # Avoid a costly call to isawaitable – isinstance with a tuple
    # also matches subclasses such as Markup (a str subclass).
    if isinstance(value, _common_primitives):
        return t.cast("V", value)

    if inspect.isawaitable(value):
        return await t.cast("t.Awaitable[V]", value)

    return value


class _IteratorToAsyncIterator(t.Generic[V]):
    def __init__(self, iterator: "t.Iterator[V]"):
        self._iterator = iterator

    def __aiter__(self) -> "te.Self":
        return self

    def __length_hint__(self) -> int:
        """Return an estimated length using the underlying iterator's
        ``__length_hint__`` or ``__len__``.

        This allows :class:`AsyncLoopContext` to cheaply estimate the
        remaining iteration count without eagerly consuming the
        iterator.  Returns :data:`NotImplemented` when the underlying
        iterator does not support length estimation.
        """
        it = self._iterator
        if hasattr(it, "__length_hint__"):
            return it.__length_hint__()
        if hasattr(it, "__len__"):
            return len(it)  # type: ignore[arg-type]
        return NotImplemented  # type: ignore[return-value]

    async def __anext__(self) -> V:
        try:
            return next(self._iterator)
        except StopIteration as e:
            raise StopAsyncIteration(e.value) from e


def auto_aiter(
    iterable: "t.AsyncIterable[V] | t.Iterable[V]",
) -> "t.AsyncIterator[V]":
    # Fast path: common built-in types never have __aiter__.
    if type(iterable) in _sync_iterable_types:
        return _IteratorToAsyncIterator(iter(iterable))

    if hasattr(iterable, "__aiter__"):
        return iterable.__aiter__()

    return _IteratorToAsyncIterator(iter(iterable))


async def auto_to_list(
    value: "t.AsyncIterable[V] | t.Iterable[V]",
) -> list["V"]:
    return [x async for x in auto_aiter(value)]
