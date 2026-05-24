import importlib.util
import sys
from pathlib import Path


def _register_dim_diffusers_package() -> None:
    if "dim_diffusers" in sys.modules:
        return

    package_root = Path(__file__).resolve().parents[1] / "src" / "diffusers"
    init_file = package_root / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "dim_diffusers",
        init_file,
        submodule_search_locations=[str(package_root)],
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["dim_diffusers"] = module
    spec.loader.exec_module(module)


_register_dim_diffusers_package()
