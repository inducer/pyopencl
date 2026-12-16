import marimo


__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np

    import pyopencl as cl
    import pyopencl.array

    return cl, np


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Create an OpenCL context and a command queue:
    """)


@app.cell
def _(cl):
    ctx = cl.create_some_context(interactive=True)
    queue = cl.CommandQueue(ctx)
    return ctx, queue


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    -----

    Define and build an OpenCL kernel:
    """)


@app.cell
def _(cl, ctx):
    prg = cl.Program(
        ctx,
        r"""
        __kernel void sum_vector(__global const float *a,
        __global const float *b, __global float *c)
        {
          int gid = get_global_id(0);
          c[gid] = a[gid] + b[gid];
        }
        """,
    ).build(options=["-cl-fast-relaxed-math"])

    sum_vector = prg.sum_vector
    return (sum_vector,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The `sum_vector` kernel is now available by name in Python.

    Now create some data to work on:
    """)


@app.cell
def _(cl, np, queue):
    n = 10000

    a = cl.array.empty(queue, n, dtype=np.float32)
    a.fill(15)

    rng = np.random.default_rng()
    b_host = rng.normal(size=n).astype(np.float32)
    b = cl.array.to_device(queue, b_host)

    c = cl.array.empty_like(a)
    return a, b, b_host, c, n


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Run the kernel:
    """)


@app.cell
def _(a, b, c, n, queue, sum_vector):
    sum_vector(queue, (n,), None, a.data, b.data, c.data)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Check the result using `numpy` operations:
    """)


@app.cell
def _(b_host, c):
    assert (c.get() == b_host + 15).all()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
