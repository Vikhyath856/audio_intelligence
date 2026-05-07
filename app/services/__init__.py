import importlib

def __getattr__(name):
    if name == "separation_service":
        return importlib.import_module("app.services.separation").separation_service
    if name == "transcription_service":
        return importlib.import_module("app.services.transcription").transcription_service
    if name == "sentiment_service":
        return importlib.import_module("app.services.sentiment").sentiment_service
    raise AttributeError(f"module 'app.services' has no attribute {name!r}")