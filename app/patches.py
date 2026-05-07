"""
Must be imported FIRST in main.py before any speechbrain imports.
Permanently patches the k2 lazy loader issue on Windows.
"""
import sys
import types


def apply_all():
    # 1. Fake k2 module
    if "k2" not in sys.modules:
        fake_k2 = types.ModuleType("k2")
        fake_k2.__spec__ = None
        sys.modules["k2"] = fake_k2

    # 2. Fake the speechbrain k2 integration
    for mod_name in [
        "speechbrain.integrations.k2_fsa",
        "speechbrain.integrations",
    ]:
        if mod_name not in sys.modules:
            fake = types.ModuleType(mod_name)
            fake.__spec__ = None
            sys.modules[mod_name] = fake

    # 3. Patch speechbrain importutils to never raise on k2
    try:
        import speechbrain.utils.importutils as iu

        original_ensure = iu.LazyModule.ensure_module

        def safe_ensure(self, stacklevel=1):
            try:
                return original_ensure(self, stacklevel + 1)
            except (ImportError, Exception):
                fake = types.ModuleType(str(self))
                fake.__spec__ = None
                return fake

        iu.LazyModule.ensure_module = safe_ensure
    except Exception:
        pass