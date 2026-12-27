"""Download the YuNet face detection model (ONNX) from the OpenCV model zoo."""

import ssl
import urllib.request

import certifi

from counter.config import MODEL_PATH, MODEL_URL


def main():
    if MODEL_PATH.exists():
        print(f"Model already exists: {MODEL_PATH}")
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL_URL}")
    # certifi avoids SSL errors on macOS python.org installs
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(MODEL_URL, context=context) as response:
        MODEL_PATH.write_bytes(response.read())
    print(f"Saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
