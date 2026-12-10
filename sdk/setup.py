# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    def run(self):
        super().run()
        src_lib = Path(__file__).resolve().parent / "lib"
        if src_lib.is_dir():
            dst_lib = Path(self.build_lib) / "pandora_cohere_transcribe" / "_lib"
            if dst_lib.exists():
                shutil.rmtree(dst_lib)
            shutil.copytree(src_lib, dst_lib)


setup(cmdclass={"build_py": build_py})
