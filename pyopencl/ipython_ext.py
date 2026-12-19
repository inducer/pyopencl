from __future__ import annotations

from typing import TYPE_CHECKING

from IPython.core.magic import Magics, cell_magic, line_magic, magics_class

import pyopencl as cl


if TYPE_CHECKING:
    from IPython.core.interactiveshell import InteractiveShell


@magics_class
class PyOpenCLMagics(Magics):
    def _run_kernel(self, kernel: str, options: str) -> None:
        assert self.shell is not None

        ctx = self.shell.user_ns.get("cl_ctx")
        if not isinstance(ctx, cl.Context):
            ctx = self.shell.user_ns.get("ctx")

        if not isinstance(ctx, cl.Context):
            raise RuntimeError(
                "unable to locate an OpenCL context: it must be present in "
                "namespace as 'cl_ctx' or 'ctx'")

        prg = cl.Program(ctx, kernel).build(options=options.split())

        for knl in prg.all_kernels():
            self.shell.user_ns[knl.function_name] = knl

    @cell_magic
    def cl_kernel(self, line: str, cell: str) -> None:
        kernel = cell

        opts, _args = self.parse_options(line, "o:")
        build_options = opts.get("o", "")

        self._run_kernel(kernel, build_options)

    def _load_kernel_and_options(self, line: str) -> tuple[str, str]:
        assert self.shell is not None
        opts, args = self.parse_options(line, "o:f:")

        build_options = opts.get("o", "")
        kernel = self.shell.find_user_code(opts.get("f") or args)

        return kernel, build_options

    @line_magic
    def cl_kernel_from_file(self, line: str) -> None:
        kernel, build_options = self._load_kernel_and_options(line)
        self._run_kernel(kernel, build_options)

    @line_magic
    def cl_load_edit_kernel(self, line: str) -> None:
        assert self.shell is not None

        kernel, build_options = self._load_kernel_and_options(line)
        header = "%%cl_kernel"

        if build_options:
            header = f'{header} -o "{build_options}"'

        content = f"{header}\n\n{kernel}"

        self.shell.set_next_input(content)


def load_ipython_extension(ip: InteractiveShell) -> None:
    ip.register_magics(PyOpenCLMagics)


def unload_ipython_extension(ip: InteractiveShell) -> None:
    manager = ip.magics_manager
    magics = manager.registry.pop("PyOpenCLMagics", None)
    if magics is None:
        return

    for kind in ("line", "cell"):
        for name, func in magics.magics[kind].items():
            if manager.magics[kind].get(name) == func:
                del manager.magics[kind][name]

    if magics in ip.configurables:
        ip.configurables.remove(magics)
