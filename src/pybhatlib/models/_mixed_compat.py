"""Import aliases for the original mixed-model API."""

from importlib import import_module
from importlib.machinery import ModuleSpec
import sys
from types import ModuleType


def expose_legacy_package(namespace, module_name, old_class, new_class, submodules):
    legacy_package = namespace["__name__"]
    legacy_name = legacy_package.rsplit(".", 1)[-1]
    package = import_module(f"pybhatlib.models.{module_name}")

    def legacy_symbol(name):
        return (
            name.replace(module_name, legacy_name)
            .replace(new_class, old_class)
            .replace(module_name.upper(), old_class.upper())
        )

    namespace["__all__"] = [legacy_symbol(name) for name in package.__all__]
    namespace.update(
        (legacy_symbol(name), getattr(package, name)) for name in package.__all__
    )

    # Preserve direct imports and pickle lookups through the old module paths.
    for suffix in submodules:
        target = import_module(f"{package.__name__}._{module_name}_{suffix}")
        short_name = f"_{legacy_name}_{suffix}"
        full_name = f"{legacy_package}.{short_name}"
        alias = ModuleType(full_name, target.__doc__)
        alias.__package__ = legacy_package
        alias.__spec__ = ModuleSpec(full_name, loader=None)
        vars(alias).update(
            (legacy_symbol(name), value)
            for name, value in vars(target).items()
            if not name.startswith("__")
        )
        sys.modules[full_name] = alias
        namespace[short_name] = alias
