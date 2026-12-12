"""Array API standard implementation for PyOpenCL."""

from __future__ import annotations


__copyright__ = "Copyright (C) 2026 University of Illinois Board of Trustees"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import builtins
import contextvars
import math
import sys
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    NamedTuple,
    Protocol,
    TypeAlias,
    TypeVar,
)

import numpy as np
from typing_extensions import Buffer as SupportsBufferProtocol, Self

import pyopencl as cl
import pyopencl.array as cla
from pyopencl.array import _BOOL_DTYPE
from pyopencl.tools import VectorArg, context_dependent_memoize


if TYPE_CHECKING:
    import types
    from collections.abc import Sequence

    from numpy.typing import DTypeLike

    from pyopencl.elementwise import ElementwiseKernel


# {{{ types

Device: TypeAlias = cl.Device | cl.CommandQueue | str | None

_T_co = TypeVar("_T_co", covariant=True)


class NestedSequence(Protocol[_T_co]):
    def __getitem__(self, key: int, /) -> _T_co | NestedSequence[_T_co]:
        ...

    def __len__(self, /) -> int:
        ...


@dataclass(frozen=True)
class finfo_object:  # ruff: ignore[non-camel-case-class-name]
    """Information about floating-point data types."""

    bits: int
    eps: float
    max: float
    min: float
    smallest_normal: float
    dtype: np.dtype[Any]


@dataclass(frozen=True)
class iinfo_object:  # ruff: ignore[non-camel-case-class-name]
    """Information about integer data types."""

    bits: int
    max: int
    min: int
    dtype: np.dtype[Any]


Capabilities: TypeAlias = dict[str, Any]
DefaultDataTypes: TypeAlias = dict[str, np.dtype[Any]]
DataTypes: TypeAlias = dict[str, np.dtype[Any]]


class Info(Protocol):
    """Namespace returned by :func:`__array_namespace_info__`."""

    def capabilities(self) -> Capabilities:
        ...

    def default_device(self) -> Device:
        ...

    def default_dtypes(self, *, device: Device | None = None) -> DefaultDataTypes:
        ...

    def devices(self) -> list[Device]:
        ...

    def dtypes(
        self,
        *,
        device: Device | None = None,
        kind: str | tuple[str, ...] | None = None,
    ) -> DataTypes:
        ...


class UniqueAllResult(NamedTuple):
    values: Array
    indices: Array
    inverse_indices: Array
    counts: Array


class UniqueCountsResult(NamedTuple):
    values: Array
    counts: Array


class UniqueInverseResult(NamedTuple):
    values: Array
    inverse_indices: Array


class EighResult(NamedTuple):
    eigenvalues: Array
    eigenvectors: Array


class EigResult(NamedTuple):
    eigenvalues: Array
    eigenvectors: Array


class QRResult(NamedTuple):
    Q: Array
    R: Array


class SlogdetResult(NamedTuple):
    sign: Array
    logabsdet: Array


class SVDResult(NamedTuple):
    U: Array
    S: Array
    Vh: Array

# }}}


# {{{ helpers

_ARRAY_API_DEVICE_QUEUES: dict[cl.Device, cl.CommandQueue] = {}
_ARRAY_API_DEFAULT_QUEUE: cl.CommandQueue | None = None


def _get_default_queue() -> cl.CommandQueue:
    global _ARRAY_API_DEFAULT_QUEUE

    if _ARRAY_API_DEFAULT_QUEUE is None:
        ctx = cl.create_some_context(interactive=False)
        _ARRAY_API_DEFAULT_QUEUE = cl.CommandQueue(ctx)
        _ARRAY_API_DEVICE_QUEUES[_ARRAY_API_DEFAULT_QUEUE.device] = \
            _ARRAY_API_DEFAULT_QUEUE

    return _ARRAY_API_DEFAULT_QUEUE


def _get_queue_for_device(dev: cl.Device) -> cl.CommandQueue:
    if dev not in _ARRAY_API_DEVICE_QUEUES:
        ctx = cl.Context([dev])
        _ARRAY_API_DEVICE_QUEUES[dev] = cl.CommandQueue(ctx)

    return _ARRAY_API_DEVICE_QUEUES[dev]


def set_device_queue(dev: cl.Device, queue: cl.CommandQueue) -> None:
    _ARRAY_API_DEVICE_QUEUES[dev] = queue


def _get_device_from_str(identifier: str) -> cl.Device:
    from pyopencl.tools import _find_cl_obj

    if ":" in identifier:
        platname, devname = identifier.split(":", 1)
        platform = _find_cl_obj(cl.get_platforms(), platname)
        return _find_cl_obj(platform.get_devices(), devname)
    else:
        return _find_cl_obj([
            d for platform in cl.get_platforms() for d in platform.get_devices()
        ], identifier)


def _get_queue(obj: Any, device: Device | None = None) -> cl.CommandQueue:
    if device is None:
        if isinstance(obj, Array):
            queue = obj.queue
        else:
            queue = _get_default_queue()
    elif isinstance(device, cl.CommandQueue):
        queue = device
    elif isinstance(device, cl.Device):
        queue = _get_queue_for_device(device)
    elif isinstance(device, str):
        queue = _get_queue_for_device(_get_device_from_str(device))
    else:
        raise TypeError(f"unrecognized device type: {device!r}")

    return queue


def _has_same_context(*args: Any) -> bool:
    ctx = None
    for obj in args:
        if isinstance(obj, Array):
            if ctx is None:
                ctx = obj.context

            if obj.context is not None and ctx is not obj.context:
                return False

    return True


def _device_supports_fp64(dev: cl.Device) -> bool:
    return ("cl_khr_fp64" in dev.extensions) or (dev.double_fp_config > 0)


def _infer_dtype_from(obj: Any, device: cl.Device) -> np.dtype[Any]:
    if isinstance(obj, Array):
        return obj.dtype

    if hasattr(obj, "dtype"):
        return obj.dtype

    # get dtype from numpy
    arr = np.asarray(obj)
    kind = arr.dtype.kind

    # Map to standard default dtypes for the device
    has_fp64 = _device_supports_fp64(device)

    if kind == "b":
        return np.dtype(np.bool_)
    elif kind in ("i", "u"):
        return np.dtype(np.int64)
    elif kind == "c":
        return np.dtype(np.complex128 if has_fp64 else np.complex64)
    elif kind == "f":
        return np.dtype(np.float64 if has_fp64 else np.float32)
    else:
        return arr.dtype


_CURRENT_ALLOCATOR = contextvars.ContextVar("array_api_allocator", default=None)


class use_allocator:  # ruff: ignore[non-camel-case-class-name]
    """Context manager to set the active allocator for Array API allocations."""

    def __init__(self, allocator: cl.Allocator) -> None:
        self.allocator: cl.Allocator = allocator
        self.token: contextvars.Token | None = None

    def __enter__(self) -> cl.Allocator:
        self.token = _CURRENT_ALLOCATOR.set(self.allocator)
        return self.allocator

    def __exit__(self,
                 exc_type: type[BaseException] | None,
                 exc_val: BaseException | None,
                 exc_tb: types.TracebackType | None) -> None:
        _CURRENT_ALLOCATOR.reset(self.token)


def _to_clbool_if_bool(obj: Any) -> Any:
    if isinstance(obj, cla.Array) and obj.dtype == np.bool_:
        return obj.view(_BOOL_DTYPE)
    if isinstance(obj, (builtins.bool, np.bool_)):
        return int(obj)
    return obj

# }}}


# {{{ kernels


@context_dependent_memoize
def _get_isnan_kernel(
    context: cl.Context,
    in_dtype: np.dtype[Any],
) -> ElementwiseKernel:
    from pyopencl.elementwise import ElementwiseKernel

    if in_dtype.kind == "c":
        expr = "z[i] = isnan(y[i].real) || isnan(y[i].imag)"
    else:
        expr = "z[i] = isnan(y[i])"

    return ElementwiseKernel(
        context,
        [
            VectorArg(np.int8, "z"),
            VectorArg(in_dtype, "y"),
        ],
        expr,
        name="isnan_kernel",
    )

# }}}


# {{{ Array


class Array(cla.Array):
    def __array_namespace__(self, /, *, api_version: str | None = None):
        if api_version is not None and api_version != __array_api_version__:
            raise ValueError(
                f"unsupported array API version: {api_version!r} "
                f"(this module supports {__array_api_version__!r})"
            )

        return sys.modules[__name__]

    # {{{ kernels

    @staticmethod
    def _scalar_comparison(out: Array,
                           a: Array,
                           b: cla.ScalarLike,
                           op: str,
                           queue: cl.CommandQueue | None = None) -> cl.Event:
        return cla.Array._scalar_comparison(
            out, a, _to_clbool_if_bool(b), op=op, queue=queue
        )

    # }}}

    # {{{ indexing

    def __setitem__(self, subscript, value):
        if self.dtype == np.bool_:
            self.view(_BOOL_DTYPE)[subscript] = _to_clbool_if_bool(value)
            return

        super().__setitem__(subscript, value)

    # }}}

    # {{{ comparisons

    def __eq__(self, other: object) -> Self:  # pyright: ignore[reportIncompatibleMethodOverride]
        res = super().__eq__(other)
        return res if res is NotImplemented else res.view(np.bool_)

    def __ne__(self, other: object) -> Self:  # pyright: ignore[reportIncompatibleMethodOverride]
        res = super().__ne__(other)
        return res if res is NotImplemented else res.view(np.bool_)

    def __lt__(self, other: object) -> Self:
        res = super().__lt__(other)
        return res if res is NotImplemented else res.view(np.bool_)

    def __le__(self, other: object) -> Self:
        res = super().__le__(other)
        return res if res is NotImplemented else res.view(np.bool_)

    def __gt__(self, other: object) -> Self:
        res = super().__gt__(other)
        return res if res is NotImplemented else res.view(np.bool_)

    def __ge__(self, other: object) -> Self:
        res = super().__ge__(other)
        return res if res is NotImplemented else res.view(np.bool_)

    # }}}

    # {{{ bitwise

    def __and__(self, other: object) -> Self:
        if self.dtype == np.bool_:
            res = self.view(_BOOL_DTYPE) & _to_clbool_if_bool(other)
            return res if res is NotImplemented else res.view(np.bool_)

        return super().__and__(_to_clbool_if_bool(other))

    def __rand__(self, other: object) -> Self:
        return self.__and__(other)

    def __or__(self, other: object) -> Self:
        if self.dtype == np.bool_:
            res = self.view(_BOOL_DTYPE) | _to_clbool_if_bool(other)
            return res if res is NotImplemented else res.view(np.bool_)

        return super().__or__(_to_clbool_if_bool(other))

    def __ror__(self, other: object) -> Self:
        return self.__or__(other)

    def __xor__(self, other: object) -> Self:
        if self.dtype == np.bool_:
            res = self.view(_BOOL_DTYPE) ^ _to_clbool_if_bool(other)
            return res if res is NotImplemented else res.view(np.bool_)

        return super().__xor__(_to_clbool_if_bool(other))

    def __rxor__(self, other: object) -> Self:
        return self.__xor__(other)

    def __invert__(self) -> Self:
        if self.dtype == np.bool_:
            return (1 - self.view(_BOOL_DTYPE)).view(np.bool_)

        return super().__invert__()

    # }}}

    # {{{ any / all

    def any(
        self,
        queue: cl.CommandQueue | None = None,
        wait_for: cl.WaitList = None,
    ) -> bool:
        if self.dtype == np.bool_:
            return bool(self.view(_BOOL_DTYPE).any(queue=queue, wait_for=wait_for))

        return bool(super().any(queue=queue, wait_for=wait_for))

    def all(
        self,
        queue: cl.CommandQueue | None = None,
        wait_for: cl.WaitList = None,
    ) -> bool:
        if self.dtype == np.bool_:
            return bool(self.view(_BOOL_DTYPE).all(queue=queue, wait_for=wait_for))

        return bool(super().all(queue=queue, wait_for=wait_for))

    # }}}

    # {{{ scalar conversions

    def __bool__(self) -> bool:
        if self.shape != ():
            raise ValueError(
                "The truth value of an array with more than one element is ambiguous. "
                "Use a.any() or a.all()"
            )

        return builtins.bool(self.get())

    def __int__(self) -> int:
        if self.shape != ():
            raise TypeError(
                "only 0-dimensional arrays can be converted to Python scalars"
            )
        return int(self.get())

    def __index__(self) -> int:
        if self.shape != () or self.dtype.kind not in "iu":
            raise TypeError(
                "only integer scalar arrays can be converted to a scalar index"
            )
        return int(self.get())

    def __float__(self) -> float:
        if self.shape != ():
            raise TypeError(
                "only 0-dimensional arrays can be converted to Python scalars"
            )
        return float(self.get())

    def __complex__(self) -> complex:
        if self.shape != ():
            raise TypeError(
                "only 0-dimensional arrays can be converted to Python scalars"
            )
        return complex(self.get())

    # }}}

# }}}


# {{{ version

__array_api_version__: Final = "2025.12"

# }}}


# {{{ constants

e: Final = math.e
inf: Final = math.inf
nan: Final = math.nan
newaxis: Final = None
pi: Final = math.pi

# }}}


# {{{ data types

bool: Final = np.bool_
int8: Final = np.int8
int16: Final = np.int16
int32: Final = np.int32
int64: Final = np.int64
uint8: Final = np.uint8
uint16: Final = np.uint16
uint32: Final = np.uint32
uint64: Final = np.uint64
float32: Final = np.float32
float64: Final = np.float64
complex64: Final = np.complex64
complex128: Final = np.complex128

# }}}


# {{{ data type functions

def astype(
    x: Array,
    dtype: DTypeLike,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Array:
    """Copies an array to a specified data type irrespective of type promotion rules."""
    raise NotImplementedError


def can_cast(from_: DTypeLike | Array, to: DTypeLike, /) -> bool:
    """Determines if one data type can be cast to another data type according to
    type promotion rules.
    """
    raise NotImplementedError


def finfo(type: DTypeLike | Array, /) -> finfo_object:
    """Machine limits for floating-point data types."""
    if isinstance(type, Array):
        dtype = np.dtype(type.dtype)
    else:
        dtype = np.dtype(type)

    if dtype.kind not in ("f", "c"):
        raise ValueError(f"data type {dtype!r} not compatible with finfo")

    result = np.finfo(dtype)
    return finfo_object(
        bits=result.bits,
        eps=float(result.eps),
        max=float(result.max),
        min=float(result.min),
        smallest_normal=float(result.smallest_normal),
        dtype=dtype
    )


def iinfo(type: DTypeLike | Array, /) -> iinfo_object:
    """Machine limits for integer data types."""
    if isinstance(type, Array):
        dtype = np.dtype(type.dtype)
    else:
        dtype = np.dtype(type)

    if dtype.kind not in ("i", "u"):
        raise ValueError(f"data type {dtype!r} not compatible with iinfo")

    result = np.iinfo(dtype)
    return iinfo_object(
        bits=result.bits,
        max=int(result.max),
        min=int(result.min),
        dtype=dtype
    )


def isdtype(
    dtype: DTypeLike,
    kind: DTypeLike | str | tuple[DTypeLike | str, ...],
) -> bool:
    """Returns a boolean indicating whether a provided dtype is of a specified
    data type kind.
    """
    raise NotImplementedError


def result_type(
    *arrays_and_dtypes: Array | complex | bool | DTypeLike,
) -> np.dtype[Any]:
    """Returns the dtype that results from applying type promotion rules to the
    arguments.
    """
    raise NotImplementedError

# }}}


# {{{ creation functions

def arange(
    start: float,
    /,
    stop: float | None = None,
    step: float = 1,
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
) -> Array:
    """Returns evenly spaced values within the half-open interval [start, stop)
    as a one-dimensional array.
    """
    raise NotImplementedError


def asarray(
    obj: Array | bool | complex | NestedSequence[Any] | SupportsBufferProtocol,
    /,
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
    copy: bool | None = None,
) -> Array:
    """Converts the input to a :class:`~pyopencl.array.Array`."""
    queue = _get_queue(obj, device)
    if dtype is None:
        dtype = _infer_dtype_from(obj, queue.device)
    else:
        dtype = np.dtype(dtype)

    if isinstance(obj, Array):
        is_same_dtype = dtype == obj.dtype
        is_same_device = obj.queue is not None and queue.device == obj.queue.device

        if copy is False:
            if not is_same_device:
                raise ValueError(
                    "moving arrays across devices requires copy=True"
                )

            if not is_same_dtype:
                raise ValueError(
                    f"casting from {obj.dtype} to {dtype} requires copy=True"
                )

            result = obj
        elif is_same_dtype and is_same_device:
            result = obj.copy() if copy is True else obj
        elif not is_same_device:
            ary = obj.get()
            result = cla.to_device(queue, ary.astype(dtype))
        else:
            result = obj.astype(dtype)
    else:
        if copy is False:
            raise ValueError("moving host data to device requires copy=True")

        ary = np.asarray(obj, dtype=dtype, copy=copy)
        result = cla.to_device(queue, ary)

    result.__class__ = Array
    return result


def empty(
    shape: int | tuple[int, ...],
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
) -> Array:
    """Returns an uninitialized array having a specified shape."""
    queue = _get_queue(None, device)
    result = cla.empty(queue, shape, dtype=dtype)
    result.__class__ = Array

    return result


def empty_like(
    x: Array,
    /,
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
) -> Array:
    """Returns an uninitialized array with the same shape as an input array x."""
    queue = _get_queue(x, device)
    result = cla.empty_like(x, queue, allocator=x.allocator or _CURRENT_ALLOCATOR.get())
    result.__class__ = Array

    return result


def eye(
    n_rows: int,
    n_cols: int | None = None,
    /,
    *,
    k: int = 0,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
) -> Array:
    """Returns a two-dimensional array with ones on the kth diagonal and zeros
    elsewhere.
    """
    raise NotImplementedError


def from_dlpack(
    x: object,
    /,
    *,
    device: Device | None = None,
    copy: bool | None = None,
) -> Array:
    """Returns a new array from an object implementing the __dlpack__ protocol."""
    raise NotImplementedError


def full(
    shape: int | tuple[int, ...],
    fill_value: bool | complex,
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
) -> Array:
    """Returns a new array having a specified shape and filled with fill_value."""
    raise NotImplementedError


def full_like(
    x: Array,
    /,
    fill_value: bool | complex,
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
) -> Array:
    """Returns a new array filled with fill_value and having the same shape as
    an input array x.
    """
    raise NotImplementedError


def linspace(
    start: complex,
    stop: complex,
    /,
    num: int,
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
    endpoint: bool = True,
) -> Array:
    """Returns evenly spaced numbers over a specified interval."""
    raise NotImplementedError


def meshgrid(
    *arrays: Array,
    indexing: Literal["xy", "ij"] = "xy",
) -> list[Array]:
    """Generates coordinate matrices from coordinate vectors."""
    raise NotImplementedError


def ones(
    shape: int | tuple[int, ...],
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
) -> Array:
    """Returns a new array having a specified shape and filled with ones."""
    raise NotImplementedError


def ones_like(
    x: Array,
    /,
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
) -> Array:
    """Returns a new array filled with ones and having the same shape as an
    input array x.
    """
    raise NotImplementedError


def tril(x: Array, /, *, k: int = 0) -> Array:
    """Returns the lower triangular part of a matrix (or a stack of matrices)."""
    raise NotImplementedError


def triu(x: Array, /, *, k: int = 0) -> Array:
    """Returns the upper triangular part of a matrix (or a stack of matrices)."""
    raise NotImplementedError


def zeros(
    shape: int | tuple[int, ...],
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
) -> Array:
    """Returns a new array having a specified shape and filled with zeros."""
    queue = _get_queue(None, device)
    result = cla.zeros(queue, shape, dtype, order="C",
                       allocator=_CURRENT_ALLOCATOR.get())
    result.__class__ = Array

    return result


def zeros_like(
    x: Array,
    /,
    *,
    dtype: DTypeLike | None = None,
    device: Device | None = None,
) -> Array:
    """Returns a new array filled with zeros and having the same shape as an
    input array x.
    """

    # FIXME: teach cla.zeros_like to take dtype and queue
    queue = _get_queue(x, device)
    result = x._new_like_me(dtype=dtype, queue=queue)
    result.__class__ = Array
    result._zero_fill(queue=queue)

    return result

    return result

# }}}


# {{{ element-wise functions

def abs(x: Array, /) -> Array:
    """Calculates the absolute value for each element of the input array."""
    raise NotImplementedError


def acos(x: Array, /) -> Array:
    """Calculates the inverse cosine for each element of the input array."""
    raise NotImplementedError


def acosh(x: Array, /) -> Array:
    """Calculates the inverse hyperbolic cosine for each element of the input array."""
    raise NotImplementedError


def add(
    x1: Array | complex,
    x2: Array | complex,
    /,
) -> Array:
    """Calculates the sum for each element of an array with the respective
    element of another array.
    """
    raise NotImplementedError


def asin(x: Array, /) -> Array:
    """Calculates the inverse sine for each element of the input array."""
    raise NotImplementedError


def asinh(x: Array, /) -> Array:
    """Calculates the inverse hyperbolic sine for each element of the input array."""
    raise NotImplementedError


def atan(x: Array, /) -> Array:
    """Calculates the inverse tangent for each element of the input array."""
    raise NotImplementedError


def atan2(x1: Array, x2: Array, /) -> Array:
    """Calculates the inverse tangent of the quotient x1/x2 for each element."""
    raise NotImplementedError


def atanh(x: Array, /) -> Array:
    """Calculates the inverse hyperbolic tangent for each element of the input array."""
    raise NotImplementedError


def bitwise_and(x1: Array | int | bool, x2: Array | int | bool, /) -> Array:
    """Computes the bitwise AND of the underlying bit representation of each element."""
    raise NotImplementedError


def bitwise_invert(x: Array, /) -> Array:
    """Inverts the bits of each element of the input array."""
    raise NotImplementedError


def bitwise_left_shift(x1: Array, x2: Array, /) -> Array:
    """Shifts the bits of each element of x1 to the left by x2 bits."""
    raise NotImplementedError


def bitwise_or(x1: Array | int | bool, x2: Array | int | bool, /) -> Array:
    """Computes the bitwise OR of the underlying bit representation of each element."""
    raise NotImplementedError


def bitwise_right_shift(x1: Array, x2: Array, /) -> Array:
    """Shifts the bits of each element of x1 to the right by x2 bits."""
    raise NotImplementedError


def bitwise_xor(x1: Array | int | bool, x2: Array | int | bool, /) -> Array:
    """Computes the bitwise XOR of the underlying bit representation of each element."""
    raise NotImplementedError


def ceil(x: Array, /) -> Array:
    """Rounds each element of the input array to the smallest integer not less
    than the element.
    """
    raise NotImplementedError


def clip(
    x: Array,
    /,
    min: Array | float | None = None,
    max: Array | float | None = None,
) -> Array:
    """Clips the values of an array between a minimum and a maximum value."""
    raise NotImplementedError


def conj(x: Array, /) -> Array:
    """Computes the conjugate of each element of the input array."""
    raise NotImplementedError


def copysign(x1: Array, x2: Array, /) -> Array:
    """Composes a floating-point value with the magnitude of x1 and the sign of x2."""
    raise NotImplementedError


def cos(x: Array, /) -> Array:
    """Calculates the cosine for each element of the input array."""
    raise NotImplementedError


def cosh(x: Array, /) -> Array:
    """Calculates the hyperbolic cosine for each element of the input array."""
    raise NotImplementedError


def divide(
    x1: Array | complex,
    x2: Array | complex,
    /,
) -> Array:
    """Calculates the division of each element of an array with the respective
    element of another array.
    """
    raise NotImplementedError


def equal(
    x1: Array | complex | bool,
    x2: Array | complex | bool,
    /,
) -> Array:
    """Computes the truth value of x1 == x2 for each element."""
    raise NotImplementedError


def exp(x: Array, /) -> Array:
    """Calculates the exponential for each element of the input array."""
    raise NotImplementedError


def expm1(x: Array, /) -> Array:
    """Calculates exp(x) - 1 for each element of the input array."""
    raise NotImplementedError


def floor(x: Array, /) -> Array:
    """Rounds each element of the input array to the largest integer not greater
    than the element.
    """
    raise NotImplementedError


def floor_divide(x1: Array | float, x2: Array | float, /) -> Array:
    """Calculates the floor division of each element of x1 with the respective
    element of x2.
    """
    raise NotImplementedError


def greater(x1: Array | float, x2: Array | float, /) -> Array:
    """Computes the truth value of x1 > x2 for each element."""
    raise NotImplementedError


def greater_equal(x1: Array | float, x2: Array | float, /) -> Array:
    """Computes the truth value of x1 >= x2 for each element."""
    raise NotImplementedError


def hypot(x1: Array, x2: Array, /) -> Array:
    """Computes the square root of the sum of squares of x1 and x2."""
    raise NotImplementedError


def imag(x: Array, /) -> Array:
    """Returns the imaginary component of each element of the input array."""
    raise NotImplementedError


def isfinite(x: Array, /) -> Array:
    """Tests each element of the input array for finiteness."""
    raise NotImplementedError


def isinf(x: Array, /) -> Array:
    """Tests each element of the input array for positive or negative infinity."""
    raise NotImplementedError


def isnan(x: Array, /) -> Array:
    """Tests each element of the input array for NaN."""
    if x.dtype.kind in {"i", "u"}:
        result = x._new_like_me(dtype=_BOOL_DTYPE)
        result._zero_fill()
    elif x.dtype.kind in {"f", "c"}:
        result = x._new_like_me(dtype=_BOOL_DTYPE)
        result._zero_fill()

        knl = _get_isnan_kernel(x.context, x.dtype)
        knl(result, x, queue=x.queue)
    else:
        raise ValueError(f"'isnan' requires a numeric array: {x.dtype}")

    return result.view(np.bool_)


def less(x1: Array | float, x2: Array | float, /) -> Array:
    """Computes the truth value of x1 < x2 for each element."""
    raise NotImplementedError


def less_equal(x1: Array | float, x2: Array | float, /) -> Array:
    """Computes the truth value of x1 <= x2 for each element."""
    raise NotImplementedError


def log(x: Array, /) -> Array:
    """Calculates the natural logarithm for each element of the input array."""
    raise NotImplementedError


def log1p(x: Array, /) -> Array:
    """Calculates log(1 + x) for each element of the input array."""
    raise NotImplementedError


def log2(x: Array, /) -> Array:
    """Calculates the base-2 logarithm for each element of the input array."""
    raise NotImplementedError


def log10(x: Array, /) -> Array:
    """Calculates the base-10 logarithm for each element of the input array."""
    raise NotImplementedError


def logaddexp(x1: Array, x2: Array, /) -> Array:
    """Calculates log(exp(x1) + exp(x2)) for each element."""
    raise NotImplementedError


def logical_and(x1: Array, x2: Array, /) -> Array:
    """Computes the logical AND of each element of x1 with the respective
    element of x2.
    """
    raise NotImplementedError


def logical_not(x: Array, /) -> Array:
    """Computes the logical NOT of each element of the input array."""
    raise NotImplementedError


def logical_or(x1: Array, x2: Array, /) -> Array:
    """Computes the logical OR of each element of x1 with the respective element
    of x2.
    """
    raise NotImplementedError


def logical_xor(x1: Array, x2: Array, /) -> Array:
    """Computes the logical XOR of each element of x1 with the respective element
    of x2.
    """
    raise NotImplementedError


def maximum(x1: Array, x2: Array, /) -> Array:
    """Computes the maximum of each element of x1 with the respective element of x2."""
    raise NotImplementedError


def minimum(x1: Array, x2: Array, /) -> Array:
    """Computes the minimum of each element of x1 with the respective element of x2."""
    raise NotImplementedError


def multiply(
    x1: Array | complex,
    x2: Array | complex,
    /,
) -> Array:
    """Calculates the product of each element of an array with the respective
    element of another array.
    """
    raise NotImplementedError


def negative(x: Array, /) -> Array:
    """Computes the numerical negative of each element of the input array."""
    raise NotImplementedError


def nextafter(x1: Array | float, x2: Array | float, /) -> Array:
    """Returns the next representable floating-point value for each element x1
    in the direction of x2.
    """
    raise NotImplementedError


def not_equal(
    x1: Array | complex | bool,
    x2: Array | complex | bool,
    /,
) -> Array:
    """Computes the truth value of x1 != x2 for each element."""
    raise NotImplementedError


def positive(x: Array, /) -> Array:
    """Computes the numerical positive of each element of the input array."""
    raise NotImplementedError


def pow(
    x1: Array | complex,
    x2: Array | complex,
    /,
) -> Array:
    """Calculates x1 raised to the power of x2 for each element."""
    raise NotImplementedError


def real(x: Array, /) -> Array:
    """Returns the real component of each element of the input array."""
    return x.real


def reciprocal(x: Array, /) -> Array:
    """Returns the reciprocal 1/x for each element of the input array."""
    raise NotImplementedError


def remainder(x1: Array | float, x2: Array | float, /) -> Array:
    """Returns the remainder of division of each element of x1 by the respective
    element of x2.
    """
    raise NotImplementedError


def round(x: Array, /) -> Array:
    """Rounds each element of the input array to the nearest integer-valued number."""
    raise NotImplementedError


def sign(x: Array, /) -> Array:
    """Returns an indication of the sign of each element of the input array."""
    raise NotImplementedError


def signbit(x: Array, /) -> Array:
    """Determines whether the sign bit of each element is set (i.e. negative)."""
    raise NotImplementedError


def sin(x: Array, /) -> Array:
    """Calculates the sine for each element of the input array."""
    raise NotImplementedError


def sinh(x: Array, /) -> Array:
    """Calculates the hyperbolic sine for each element of the input array."""
    raise NotImplementedError


def square(x: Array, /) -> Array:
    """Squares each element of the input array."""
    raise NotImplementedError


def sqrt(x: Array, /) -> Array:
    """Calculates the square root for each element of the input array."""
    raise NotImplementedError


def subtract(
    x1: Array | complex,
    x2: Array | complex,
    /,
) -> Array:
    """Calculates the difference between each element of an array and the
    respective element of another array.
    """
    raise NotImplementedError


def tan(x: Array, /) -> Array:
    """Calculates the tangent for each element of the input array."""
    raise NotImplementedError


def tanh(x: Array, /) -> Array:
    """Calculates the hyperbolic tangent for each element of the input array."""
    raise NotImplementedError


def trunc(x: Array, /) -> Array:
    """Rounds each element of the input array to the nearest integer towards zero."""
    raise NotImplementedError

# }}}


# {{{ indexing functions

def take(x: Array, indices: Array, /, *, axis: int | None = None) -> Array:
    """Returns elements of an array along an axis."""
    raise NotImplementedError


def take_along_axis(x: Array, indices: Array, /, *, axis: int = -1) -> Array:
    """Returns elements from an array at the one-dimensional indices specified
    by indices along axis.
    """
    raise NotImplementedError

# }}}


# {{{ linear algebra functions (top-level)

def matmul(x1: Array, x2: Array, /) -> Array:
    """Computes the matrix product."""
    raise NotImplementedError


def matrix_transpose(x: Array, /) -> Array:
    """Transposes a matrix (or a stack of matrices) x."""
    raise NotImplementedError


def tensordot(
    x1: Array,
    x2: Array,
    /,
    *,
    axes: int | tuple[Sequence[int], Sequence[int]] = 2,
) -> Array:
    """Computes the tensor dot product of two arrays."""
    raise NotImplementedError


def vecdot(x1: Array, x2: Array, /, *, axis: int = -1) -> Array:
    """Computes the vector dot product of two arrays along a specified axis."""
    raise NotImplementedError

# }}}


# {{{ manipulation functions

def broadcast_arrays(*arrays: Array) -> tuple[Array, ...]:
    """Broadcasts one or more arrays against one another."""
    raise NotImplementedError


def broadcast_shapes(*shapes: tuple[int | None, ...]) -> tuple[int | None, ...]:
    """Broadcasts one or more shapes against one another."""
    raise NotImplementedError


def broadcast_to(x: Array, /, shape: tuple[int, ...]) -> Array:
    """Broadcasts an array to a specified shape."""
    raise NotImplementedError


def concat(
    arrays: Sequence[Array] | tuple[Array, ...],
    /,
    *,
    axis: int | None = 0,
) -> Array:
    """Joins a sequence of arrays along an existing axis."""
    raise NotImplementedError


def expand_dims(x: Array, /, *, axis: int) -> Array:
    """Expands the shape of an array by inserting a new axis of size one."""
    raise NotImplementedError


def flip(x: Array, /, *, axis: int | tuple[int, ...] | None = None) -> Array:
    """Reverses the order of elements in an array along the given axis."""
    raise NotImplementedError


def moveaxis(
    x: Array,
    source: int | tuple[int, ...],
    destination: int | tuple[int, ...],
    /,
) -> Array:
    """Moves array axes to new positions, while leaving other axes in their
    original positions.
    """
    raise NotImplementedError


def permute_dims(x: Array, /, axes: tuple[int, ...]) -> Array:
    """Permutes the dimensions of an array."""
    raise NotImplementedError


def repeat(
    x: Array,
    repeats: int | Array,
    /,
    *,
    axis: int | None = None,
) -> Array:
    """Repeats each element of an array a specified number of times on a
    per-element basis.
    """
    raise NotImplementedError


def reshape(
    x: Array,
    /,
    shape: tuple[int, ...],
    *,
    copy: bool | None = None,
) -> Array:
    """Gives a new shape to an array without changing its data."""
    result = x.reshape(shape)

    if copy is True:
        result = result.copy()

    return result


def roll(
    x: Array,
    /,
    shift: int | tuple[int, ...],
    *,
    axis: int | tuple[int, ...] | None = None,
) -> Array:
    """Rolls array elements along a specified axis."""
    raise NotImplementedError


def squeeze(x: Array, /, axis: int | tuple[int, ...]) -> Array:
    """Removes singleton dimensions from an array."""
    raise NotImplementedError


def stack(
    arrays: Sequence[Array] | tuple[Array, ...],
    /,
    *,
    axis: int = 0,
) -> Array:
    """Joins a sequence of arrays along a new axis."""
    raise NotImplementedError


def tile(x: Array, repetitions: tuple[int, ...], /) -> Array:
    """Constructs an array by tiling an input array."""
    raise NotImplementedError


def unstack(x: Array, /, *, axis: int = 0) -> tuple[Array, ...]:
    """Splits an array into a sequence of arrays along the given axis."""
    raise NotImplementedError

# }}}


# {{{ searching functions

def argmax(
    x: Array,
    /,
    *,
    axis: int | None = None,
    keepdims: bool = False,
) -> Array:
    """Returns the indices of the maximum values along a specified axis."""
    raise NotImplementedError


def argmin(
    x: Array,
    /,
    *,
    axis: int | None = None,
    keepdims: bool = False,
) -> Array:
    """Returns the indices of the minimum values along a specified axis."""
    raise NotImplementedError


def count_nonzero(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Array:
    """Counts the number of array elements which are non-zero."""
    raise NotImplementedError


def nonzero(x: Array, /) -> tuple[Array, ...]:
    """Returns the indices of the array elements which are non-zero."""
    raise NotImplementedError


def searchsorted(
    x1: Array,
    x2: Array | float,
    /,
    *,
    side: Literal["left", "right"] = "left",
    sorter: Array | None = None,
) -> Array:
    """Finds indices into x1 such that order of x1 would be preserved if inserted."""
    raise NotImplementedError


def where(condition: Array, x1: Array, x2: Array, /) -> Array:
    """Returns elements chosen from x1 or x2 depending on condition."""
    queue = _get_queue(condition)
    if not _has_same_context(condition, x1, x2):
        raise ValueError("'where' operands must have the same OpenCL context")

    dtype = np.result_type(
        x1.dtype if isinstance(x1, Array) else x1,
        x2.dtype if isinstance(x2, Array) else x2,
    )

    result_is_bool = dtype == np.bool_
    work_dtype = _BOOL_DTYPE if result_is_bool else dtype

    cond = asarray(condition, dtype=bool, device=queue)
    then_ = asarray(x1, dtype=work_dtype, device=queue)
    else_ = asarray(x2, dtype=work_dtype, device=queue)

    shapes = {ary.shape for ary in (cond, then_, else_) if ary.shape != ()}
    if len(shapes) > 1:
        raise NotImplementedError(
            "broadcasting is not supported in 'where': got shapes "
            f"{cond.shape}, {then_.shape}, {else_.shape}"
        )

    shape = shapes.pop() if shapes else ()
    if cond.shape != shape:
        raise NotImplementedError(
            "broadcasting is not supported in 'where': "
            f"from shape {cond.shape} to {shape}"
        )

    result = cla.if_positive(_to_clbool_if_bool(cond), then_, else_)
    return result.view(np.bool_) if result_is_bool else result

# }}}


# {{{ set functions

def isin(
    x1: Array | int,
    x2: Array | int,
    /,
    *,
    invert: bool = False,
) -> Array:
    """Tests for each element in x1 whether the element is in x2."""
    raise NotImplementedError


def unique_all(x: Array, /) -> UniqueAllResult:
    """Returns the unique elements, indices, inverse indices, and counts of x."""
    raise NotImplementedError


def unique_counts(x: Array, /) -> UniqueCountsResult:
    """Returns the unique elements and counts of x."""
    raise NotImplementedError


def unique_inverse(x: Array, /) -> UniqueInverseResult:
    """Returns the unique elements and inverse indices of x."""
    raise NotImplementedError


def unique_values(x: Array, /) -> Array:
    """Returns the unique elements of an input array x."""
    raise NotImplementedError

# }}}


# {{{ sorting functions

def argsort(
    x: Array,
    /,
    *,
    axis: int = -1,
    descending: bool = False,
    stable: bool = True,
) -> Array:
    """Returns the indices that sort an array x along a specified axis."""
    raise NotImplementedError


def sort(
    x: Array,
    /,
    *,
    axis: int = -1,
    descending: bool = False,
    stable: bool = True,
) -> Array:
    """Returns a sorted copy of an input array x."""
    raise NotImplementedError

# }}}


# {{{ statistical functions

def cumulative_prod(
    x: Array,
    /,
    *,
    axis: int | None = None,
    dtype: DTypeLike | None = None,
    include_initial: bool = False,
) -> Array:
    """Calculates the cumulative product of elements in the input array x."""
    raise NotImplementedError


def cumulative_sum(
    x: Array,
    /,
    *,
    axis: int | None = None,
    dtype: DTypeLike | None = None,
    include_initial: bool = False,
) -> Array:
    """Calculates the cumulative sum of elements in the input array x."""
    raise NotImplementedError


def max(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Array:
    """Calculates the maximum value along a specified axis."""
    raise NotImplementedError


def mean(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Array:
    """Calculates the arithmetic mean along a specified axis."""
    raise NotImplementedError


def min(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Array:
    """Calculates the minimum value along a specified axis."""
    raise NotImplementedError


def prod(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    dtype: DTypeLike | None = None,
    keepdims: bool = False,
) -> Array:
    """Calculates the product of array elements over a given axis."""
    raise NotImplementedError


def std(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    correction: float = 0.0,
    keepdims: bool = False,
) -> Array:
    """Calculates the standard deviation along a specified axis."""
    raise NotImplementedError


def sum(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    dtype: DTypeLike | None = None,
    keepdims: bool = False,
) -> Array:
    """Calculates the sum of array elements over a given axis."""
    raise NotImplementedError


def var(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    correction: float = 0.0,
    keepdims: bool = False,
) -> Array:
    """Calculates the variance along a specified axis."""
    raise NotImplementedError

# }}}


# {{{ utility functions

def all(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Array:
    """Tests whether all input array elements evaluate to True along a specified
    axis.
    """
    queue = _get_queue(x, None)
    return x.all(queue=queue)


def any(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Array:
    """Tests whether any input array element evaluates to True along a specified
    axis.
    """
    raise NotImplementedError


def diff(
    x: Array,
    /,
    *,
    axis: int = -1,
    n: int = 1,
    prepend: Array | None = None,
    append: Array | None = None,
) -> Array:
    """Calculates the n-th discrete forward difference along a specified axis."""
    raise NotImplementedError

# }}}


# {{{ inspection functions

class _ArrayNamespaceInfo:
    """Array API namespace inspection utilities."""

    def capabilities(self) -> Capabilities:
        return {
            "boolean indexing": False,
            "data-dependent shapes": False,
            "max dimensions": None,
        }

    def default_device(self) -> Device:
        return _get_default_queue().device

    def default_dtypes(
        self,
        *,
        device: Device | None = None,
    ) -> DefaultDataTypes:
        queue = _get_queue(None, device)
        has_fp64 = _device_supports_fp64(queue.device)

        return {
            "real floating": np.dtype(np.float64 if has_fp64 else np.float32),
            "complex floating": np.dtype(np.complex128 if has_fp64 else np.complex64),
            "integral": np.dtype(np.int64),
            "indexing": np.dtype(np.int64),
        }

    def devices(self) -> tuple[cl.Device, ...]:
        return tuple(d for p in cl.get_platforms() for d in p.get_devices())

    def dtypes(
        self,
        *,
        device: Device | None = None,
        kind: str | tuple[str, ...] | None = None,
    ) -> DataTypes:
        queue = _get_queue(None, device)
        has_fp64 = _device_supports_fp64(queue.device)

        all_categories = {
            "bool": {
                "bool": np.dtype(np.bool_),
            },
            "signed integer": {
                "int8": np.dtype(np.int8),
                "int16": np.dtype(np.int16),
                "int32": np.dtype(np.int32),
                "int64": np.dtype(np.int64),
            },
            "unsigned integer": {
                "uint8": np.dtype(np.uint8),
                "uint16": np.dtype(np.uint16),
                "uint32": np.dtype(np.uint32),
                "uint64": np.dtype(np.uint64),
            },
            "real floating": {
                "float32": np.dtype(np.float32),
                **({"float64": np.dtype(np.float64)} if has_fp64 else {}),
            },
            "complex floating": {
                "complex64": np.dtype(np.complex64),
                **({"complex128": np.dtype(np.complex128)} if has_fp64 else {}),
            },
        }

        all_categories["integral"] = {
            **all_categories["signed integer"],
            **all_categories["unsigned integer"],
        }
        all_categories["numeric"] = {
            **all_categories["integral"],
            **all_categories["real floating"],
            **all_categories["complex floating"],
        }

        if kind is None:
            return {**all_categories["bool"], **all_categories["numeric"]}

        if isinstance(kind, str):
            kinds = (kind,)
        elif isinstance(kind, tuple):
            kinds = kind
        else:
            raise ValueError(f"invalid kind: {kind!r} (expected a string tuple)")

        result = {}
        for k in kinds:
            if k not in all_categories:
                raise ValueError(f"unsupported dtype kind: {k!r}")

            result.update(all_categories[k])

        return result


def __array_namespace_info__() -> Info:  # ruff: ignore[dunder-function-name]
    """Returns a namespace with Array API namespace inspection utilities."""
    return _ArrayNamespaceInfo()


def capabilities() -> Capabilities:
    """Returns a dictionary of array library capabilities."""
    return __array_namespace_info__().capabilities()


def default_device() -> Device:
    """Returns the default device."""
    return __array_namespace_info__().default_device()


def default_dtypes(*, device: Device | None = None) -> DefaultDataTypes:
    """Returns the default data types for the given device."""
    return __array_namespace_info__().default_dtypes(device=device)


def devices() -> list[Device]:
    """Returns a list of supported devices."""
    return __array_namespace_info__().devices()


def dtypes(
    *,
    device: Device | None = None,
    kind: str | tuple[str, ...] | None = None,
) -> DataTypes:
    """Returns the supported data types."""
    return __array_namespace_info__().dtypes(device=device, kind=kind)

# }}}


# {{{ linalg extension

class linalg:  # ruff: ignore[non-camel-case-class-name]
    """Linear algebra extension for the Array API standard."""

    @staticmethod
    def cholesky(x: Array, /, *, upper: bool = False) -> Array:
        """Returns the lower (upper) Cholesky decomposition of a matrix x."""
        raise NotImplementedError

    @staticmethod
    def cross(x1: Array, x2: Array, /, *, axis: int = -1) -> Array:
        """Computes the cross product of 3-element vectors."""
        raise NotImplementedError

    @staticmethod
    def det(x: Array, /) -> Array:
        """Returns the determinant of a square matrix (or stack of square
        matrices) x.
        """
        raise NotImplementedError

    @staticmethod
    def diagonal(x: Array, /, *, offset: int = 0) -> Array:
        """Returns the specified diagonals of a matrix (or a stack of matrices) x."""
        raise NotImplementedError

    @staticmethod
    def eig(x: Array, /) -> EigResult:
        """Returns eigenvalues and eigenvectors of a matrix x."""
        raise NotImplementedError

    @staticmethod
    def eigh(x: Array, /) -> EighResult:
        """Returns eigenvalues and eigenvectors of a complex Hermitian or real
        symmetric matrix x.
        """
        raise NotImplementedError

    @staticmethod
    def eigvals(x: Array, /) -> Array:
        """Returns eigenvalues of a matrix x."""
        raise NotImplementedError

    @staticmethod
    def eigvalsh(x: Array, /) -> Array:
        """Returns eigenvalues of a complex Hermitian or real symmetric matrix x."""
        raise NotImplementedError

    @staticmethod
    def inv(x: Array, /) -> Array:
        """Returns the multiplicative inverse of a square matrix x."""
        raise NotImplementedError

    @staticmethod
    def matmul(x1: Array, x2: Array, /) -> Array:
        """Computes the matrix product."""
        raise NotImplementedError

    @staticmethod
    def matrix_norm(
        x: Array,
        /,
        *,
        keepdims: bool = False,
        ord: float | Literal["fro", "nuc"] | None = "fro",
    ) -> Array:
        """Computes the matrix norm of a matrix (or a stack of matrices) x."""
        raise NotImplementedError

    @staticmethod
    def matrix_power(x: Array, n: int, /) -> Array:
        """Raises a square matrix (or a stack of square matrices) to the integer
        power n.
        """
        raise NotImplementedError

    @staticmethod
    def matrix_rank(
        x: Array,
        /,
        *,
        atol: float | Array | None = None,
        rtol: float | Array | None = None,
    ) -> Array:
        """Returns the matrix rank of a matrix (or a stack of matrices) x."""
        raise NotImplementedError

    @staticmethod
    def matrix_transpose(x: Array, /) -> Array:
        """Transposes a matrix (or a stack of matrices) x."""
        raise NotImplementedError

    @staticmethod
    def outer(x1: Array, x2: Array, /) -> Array:
        """Returns the outer product of two vectors x1 and x2."""
        raise NotImplementedError

    @staticmethod
    def pinv(
        x: Array,
        /,
        *,
        atol: float | Array | None = None,
        rtol: float | Array | None = None,
    ) -> Array:
        """Returns the Moore-Penrose pseudo-inverse of a matrix x."""
        raise NotImplementedError

    @staticmethod
    def qr(
        x: Array,
        /,
        *,
        mode: Literal["reduced", "complete"] = "reduced",
    ) -> QRResult:
        """Computes the QR decomposition of a matrix (or a stack of matrices) x."""
        raise NotImplementedError

    @staticmethod
    def slogdet(x: Array, /) -> SlogdetResult:
        """Computes the sign and natural logarithm of the determinant of a square
        matrix x.
        """
        raise NotImplementedError

    @staticmethod
    def solve(x1: Array, x2: Array, /) -> Array:
        """Solves a system of linear scalar equations."""
        raise NotImplementedError

    @staticmethod
    def svd(
        x: Array,
        /,
        *,
        full_matrices: bool = True,
    ) -> SVDResult:
        """Computes the singular value decomposition (SVD) of a matrix
        (or a stack of matrices) x.
        """
        raise NotImplementedError

    @staticmethod
    def svdvals(x: Array, /) -> Array:
        """Returns the singular values of a matrix (or a stack of matrices) x."""
        raise NotImplementedError

    @staticmethod
    def tensordot(
        x1: Array,
        x2: Array,
        /,
        *,
        axes: int | tuple[Sequence[int], Sequence[int]] = 2,
    ) -> Array:
        """Computes the tensor dot product of two arrays."""
        raise NotImplementedError

    @staticmethod
    def trace(
        x: Array,
        /,
        *,
        offset: int = 0,
        dtype: DTypeLike | None = None,
    ) -> Array:
        """Returns the sum along the specified diagonals of a matrix
        (or a stack of matrices) x.
        """
        raise NotImplementedError

    @staticmethod
    def vecdot(x1: Array, x2: Array, /, *, axis: int = -1) -> Array:
        """Computes the vector dot product of two arrays along a specified axis."""
        raise NotImplementedError

    @staticmethod
    def vector_norm(
        x: Array,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
        ord: float = 2,
    ) -> Array:
        """Computes the vector norm of a vector (or a stack of vectors) x."""
        raise NotImplementedError


sys.modules[__name__ + ".linalg"] = linalg  # type: ignore[assignment]

# }}}


# {{{ fft extension

class fft:  # ruff: ignore[non-camel-case-class-name]
    """Fourier transform extension for the Array API standard."""

    @staticmethod
    def fft(
        x: Array,
        /,
        *,
        n: int | None = None,
        axis: int = -1,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """Computes the one-dimensional discrete Fourier transform."""
        raise NotImplementedError

    @staticmethod
    def ifft(
        x: Array,
        /,
        *,
        n: int | None = None,
        axis: int = -1,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """Computes the one-dimensional inverse discrete Fourier transform."""
        raise NotImplementedError

    @staticmethod
    def fftn(
        x: Array,
        /,
        *,
        s: Sequence[int] | None = None,
        axes: Sequence[int] | None = None,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """Computes the n-dimensional discrete Fourier transform."""
        raise NotImplementedError

    @staticmethod
    def ifftn(
        x: Array,
        /,
        *,
        s: Sequence[int] | None = None,
        axes: Sequence[int] | None = None,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """Computes the n-dimensional inverse discrete Fourier transform."""
        raise NotImplementedError

    @staticmethod
    def rfft(
        x: Array,
        /,
        *,
        n: int | None = None,
        axis: int = -1,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """Computes the one-dimensional discrete Fourier transform for real input."""
        raise NotImplementedError

    @staticmethod
    def irfft(
        x: Array,
        /,
        *,
        n: int | None = None,
        axis: int = -1,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """Computes the one-dimensional inverse discrete Fourier transform for
        real input.
        """
        raise NotImplementedError

    @staticmethod
    def rfftn(
        x: Array,
        /,
        *,
        s: Sequence[int] | None = None,
        axes: Sequence[int] | None = None,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """Computes the n-dimensional discrete Fourier transform for real input."""
        raise NotImplementedError

    @staticmethod
    def irfftn(
        x: Array,
        /,
        *,
        s: Sequence[int] | None = None,
        axes: Sequence[int] | None = None,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """Computes the n-dimensional inverse discrete Fourier transform for real
        input.
        """
        raise NotImplementedError

    @staticmethod
    def hfft(
        x: Array,
        /,
        *,
        n: int | None = None,
        axis: int = -1,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """Computes the one-dimensional FFT of a signal with Hermitian symmetry."""
        raise NotImplementedError

    @staticmethod
    def ihfft(
        x: Array,
        /,
        *,
        n: int | None = None,
        axis: int = -1,
        norm: Literal["backward", "ortho", "forward"] = "backward",
    ) -> Array:
        """Computes the one-dimensional inverse FFT of a signal with Hermitian
        symmetry.
        """
        raise NotImplementedError

    @staticmethod
    def fftfreq(
        n: int,
        /,
        *,
        d: float = 1.0,
        dtype: DTypeLike | None = None,
        device: Device | None = None,
    ) -> Array:
        """Returns the discrete Fourier transform sample frequencies."""
        raise NotImplementedError

    @staticmethod
    def rfftfreq(
        n: int,
        /,
        *,
        d: float = 1.0,
        dtype: DTypeLike | None = None,
        device: Device | None = None,
    ) -> Array:
        """Returns the discrete Fourier transform sample frequencies for real input."""
        raise NotImplementedError

    @staticmethod
    def fftshift(
        x: Array,
        /,
        *,
        axes: int | Sequence[int] | None = None,
    ) -> Array:
        """Shifts zero-frequency component to center of spectrum."""
        raise NotImplementedError

    @staticmethod
    def ifftshift(
        x: Array,
        /,
        *,
        axes: int | Sequence[int] | None = None,
    ) -> Array:
        """Inverse of fftshift."""
        raise NotImplementedError


sys.modules[__name__ + ".fft"] = fft  # type: ignore[assignment]

# }}}


__all__ = [  # ruff: ignore[unsorted-dunder-all]
    # constants
    "e",
    "inf",
    "nan",
    "newaxis",
    "pi",
    # data types
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float32",
    "float64",
    "complex64",
    "complex128",
    # data type functions
    "astype",
    "can_cast",
    "finfo",
    "iinfo",
    "isdtype",
    "result_type",
    # data type objects / results
    "finfo_object",
    "iinfo_object",
    # creation functions
    "arange",
    "asarray",
    "empty",
    "empty_like",
    "eye",
    "from_dlpack",
    "full",
    "full_like",
    "linspace",
    "meshgrid",
    "ones",
    "ones_like",
    "tril",
    "triu",
    "zeros",
    "zeros_like",
    # element-wise functions
    "abs",
    "acos",
    "acosh",
    "add",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "bitwise_and",
    "bitwise_invert",
    "bitwise_left_shift",
    "bitwise_or",
    "bitwise_right_shift",
    "bitwise_xor",
    "ceil",
    "clip",
    "conj",
    "copysign",
    "cos",
    "cosh",
    "divide",
    "equal",
    "exp",
    "expm1",
    "floor",
    "floor_divide",
    "greater",
    "greater_equal",
    "hypot",
    "imag",
    "isfinite",
    "isinf",
    "isnan",
    "less",
    "less_equal",
    "log",
    "log1p",
    "log2",
    "log10",
    "logaddexp",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "maximum",
    "minimum",
    "multiply",
    "negative",
    "nextafter",
    "not_equal",
    "positive",
    "pow",
    "real",
    "reciprocal",
    "remainder",
    "round",
    "sign",
    "signbit",
    "sin",
    "sinh",
    "square",
    "sqrt",
    "subtract",
    "tan",
    "tanh",
    "trunc",
    # indexing functions
    "take",
    "take_along_axis",
    # linear algebra functions (top-level)
    "matmul",
    "matrix_transpose",
    "tensordot",
    "vecdot",
    # manipulation functions
    "broadcast_arrays",
    "broadcast_shapes",
    "broadcast_to",
    "concat",
    "expand_dims",
    "flip",
    "moveaxis",
    "permute_dims",
    "repeat",
    "reshape",
    "roll",
    "squeeze",
    "stack",
    "tile",
    "unstack",
    # searching functions
    "argmax",
    "argmin",
    "count_nonzero",
    "nonzero",
    "searchsorted",
    "where",
    # set functions
    "isin",
    "unique_all",
    "unique_counts",
    "unique_inverse",
    "unique_values",
    "UniqueAllResult",
    "UniqueCountsResult",
    "UniqueInverseResult",
    # sorting functions
    "argsort",
    "sort",
    # statistical functions
    "cumulative_prod",
    "cumulative_sum",
    "max",
    "mean",
    "min",
    "prod",
    "std",
    "sum",
    "var",
    # utility functions
    "all",
    "any",
    "diff",
    # inspection & version
    "__array_api_version__",
    "__array_namespace_info__",
    "capabilities",
    "default_device",
    "default_dtypes",
    "devices",
    "dtypes",
    "Info",
    # extensions & results
    "linalg",
    "fft",
    "EighResult",
    "EigResult",
    "QRResult",
    "SlogdetResult",
    "SVDResult",
]
