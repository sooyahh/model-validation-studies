"""Fetch the two public sherpa-onnx assets without reading any call data."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile
from urllib.request import urlopen

from neural_diarizer import FILES


BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SEG = "sherpa-onnx-pyannote-segmentation-3-0"


def fetch(name):
    with urlopen(BASE + name, timeout=120) as response:
        return response.read()


def main():
    out = Path("build/diar_models")
    out.mkdir(parents=True, exist_ok=True)
    for filename, expected in FILES.items():
        path = out / filename
        if path.exists():
            data = path.read_bytes()
        elif filename == "model.onnx":
            archive = fetch("speaker-segmentation-models/" + SEG + ".tar.bz2")
            with tarfile.open(fileobj=BytesIO(archive), mode="r:bz2") as tar:
                data = tar.extractfile(SEG + "/model.onnx").read()
                license_path = out / "segmentation-LICENSE"
                if not license_path.exists():
                    license_path.write_bytes(tar.extractfile(SEG + "/LICENSE").read())
        else:
            # "recongition" is the spelling used in the upstream release tag.
            data = fetch("speaker-recongition-models/" + filename)
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected model file: {filename}")
        if not path.exists():
            path.write_bytes(data)
        print("Verified", filename)


if __name__ == "__main__":
    main()
