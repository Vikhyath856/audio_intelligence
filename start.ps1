cd "C:\\Users\\bmvik\\OneDLine\\Desktop\\audio-intelligence"
myenv1\Scripts\activate
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:HF_HUB_LOCAL_DIR_AUTO_SYMLINK_THRESHOLD = "0"
python -m uvicorn app.main:app --reload --port 8000