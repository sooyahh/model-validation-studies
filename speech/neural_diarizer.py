"""Two-speaker diarization of whole mono 8 kHz calls. No annotation inputs."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from diar_rules import exclusive

FILES = {
    "model.onnx": "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx":
        "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498",
}


def load(directory):
    import sherpa_onnx as so

    seg, emb = (Path(directory) / f for f in FILES)
    for path in (seg, emb):
        if sha256(path.read_bytes()).hexdigest() != FILES[path.name]:
            raise ValueError("Unexpected ONNX model version")
    net = so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg), window_shift_ratio=0.50)
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(pyannote=net, num_threads=1),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(emb), num_threads=1),
        clustering=so.FastClusteringConfig(num_clusters=2),
        min_duration_on=0.15, min_duration_off=0.10,
    )
    if not config.validate():
        raise ValueError("Invalid diarization configuration")
    return so.OfflineSpeakerDiarization(config)


def diarize(net, audio):
    if net.sample_rate != 16000 or audio.ndim != 1:
        raise ValueError("Check sample rate and channels")
    x = resample_poly(audio, 2, 1).astype(np.float32)
    turns = net.process(x).sort_by_start_time()
    return exclusive(((r.start, r.end, r.speaker) for r in turns), len(audio))
