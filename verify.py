import sys

print(f"Python version: {sys.version}\n")

checks = [
    ("torch",            "torch",            lambda m: m.__version__),
    ("torchaudio",       "torchaudio",       lambda m: m.__version__),
    ("transformers",     "transformers",     lambda m: m.__version__),
    ("speechbrain",      "speechbrain",      lambda m: m.__version__),
    ("whisper",          "whisper",          lambda m: "ok"),
    ("fastapi",          "fastapi",          lambda m: m.__version__),
    ("uvicorn",          "uvicorn",          lambda m: m.__version__),
    ("librosa",          "librosa",          lambda m: m.__version__),
    ("soundfile",        "soundfile",        lambda m: m.__version__),
    ("numpy",            "numpy",            lambda m: m.__version__),
    ("pydantic",         "pydantic",         lambda m: m.__version__),
    ("pydantic_settings","pydantic_settings",lambda m: m.__version__),
    ("aiofiles", "aiofiles", lambda m: "ok"),
]

all_ok = True
for name, module, version_fn in checks:
    try:
        import importlib
        m = importlib.import_module(module)
        print(f"  OK  {name:<20} {version_fn(m)}")
    except ImportError as e:
        print(f"  MISSING  {name:<20} {e}")
        all_ok = False

print()
if all_ok:
    print("All dependencies installed correctly. Ready for Phase 6!")
else:
    print("Some packages are missing — install them before continuing.")