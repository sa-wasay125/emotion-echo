"""
Export EmotionEcho's face and voice models to ONNX so they run in the browser
(onnxruntime-web). Both graphs output probabilities over the app's shared 7 labels
(FusionEmotionPredictor.EMOTIONS), so the browser does no label mapping.

    python ml/export_onnx.py            # writes ml/onnx/{face.onnx, face.f16w.onnx, audio.onnx}

The browser uses face.f16w.onnx: weights stored at half precision (172 MB download instead
of 343 MB) and widened back to float32 when the model loads, so it computes exactly like
the original. int8 versions were tried and rejected: up to 0.2 probability difference.

Checks every export against the PyTorch model it came from and prints the largest
probability difference; exits non-zero if they disagree beyond tolerance.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))

from predict_fusion import FusionEmotionPredictor  # noqa: E402
from models.face_model.face_model import FaceEmotionModel  # noqa: E402
from models.audio_model.audio_model_simple import SimpleAudioEmotionModel  # noqa: E402

OUT = ML / "onnx"
SHARED = FusionEmotionPredictor.EMOTIONS


def remap_matrix(mapping: dict, n_src: int) -> torch.Tensor:
    m = torch.zeros(n_src, len(SHARED))
    for s, d in mapping.items():
        m[s, d] = 1.0
    return m


class FaceProbs(nn.Module):
    """pixels (1,3,224,224), ImageNet-normalized -> shared-label probabilities (1,7)."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("remap", remap_matrix(FusionEmotionPredictor.FACE_TO_SHARED, 7))

    def forward(self, pixels):
        p = torch.softmax(self.model(pixels), dim=-1) @ self.remap
        return p / p.sum(dim=-1, keepdim=True)


class AudioProbs(nn.Module):
    """waveform (1, 48000) at 16 kHz, peak-normalized -> shared-label probabilities (1,7).

    The log-mel spectrogram is rebuilt from Conv1d + MatMul (numerically the same as the
    model's torchaudio MelSpectrogram) so the graph needs no STFT operator."""

    def __init__(self, model: SimpleAudioEmotionModel):
        super().__init__()
        mt = model.mel_transform
        spec = mt.spectrogram
        n_fft, hop = spec.n_fft, spec.hop_length
        win = spec.window if spec.window.numel() == n_fft else torch.hann_window(n_fft)
        k = torch.arange(n_fft // 2 + 1).float()[:, None]
        n = torch.arange(n_fft).float()[None, :]
        ang = 2 * math.pi * k * n / n_fft
        self.register_buffer("w_re", (torch.cos(ang) * win)[:, None, :])
        self.register_buffer("w_im", (-torch.sin(ang) * win)[:, None, :])
        self.register_buffer("fb", mt.mel_scale.fb.clone())          # (n_freqs, n_mels)
        self.n_fft, self.hop = n_fft, hop
        self.features, self.classifier = model.features, model.classifier
        n_src = model.classifier[-1].out_features
        self.register_buffer("remap", remap_matrix(FusionEmotionPredictor.AUDIO_TO_SHARED, n_src))

    def forward(self, wave):
        x = F.pad(wave[:, None, :], (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        re = F.conv1d(x, self.w_re, stride=self.hop)
        im = F.conv1d(x, self.w_im, stride=self.hop)
        power = re * re + im * im                                   # (1, n_freqs, frames)
        mel = torch.matmul(power.transpose(1, 2), self.fb).transpose(1, 2)
        mel = torch.log(mel + 1e-9)[:, None]                        # (1, 1, n_mels, frames)
        f = self.features(mel).flatten(1)
        p = torch.softmax(self.classifier(f), dim=-1) @ self.remap
        return p / p.sum(dim=-1, keepdim=True)


def export(module, example, path, in_name, out_name="probs"):
    module.eval()
    torch.onnx.export(module, (example,), str(path), input_names=[in_name], output_names=[out_name],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    print(f"  wrote {path.name}  {path.stat().st_size / 1e6:.1f} MB")


def check(path, module, inputs, in_name, tol):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst, agree = 0.0, 0
    for x in inputs:
        with torch.no_grad():
            ref = module(x).numpy()
        got = sess.run(None, {in_name: x.numpy()})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
        agree += int(ref.argmax() == got.argmax())
    ok = worst <= tol
    print(f"  {path.name}: max prob diff {worst:.4f}, same label {agree}/{len(inputs)}  {'OK' if ok else 'FAIL'}")
    return ok


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    ok = True

    # ── Face ──
    ckpt = torch.load(ML / "models/face_model/best_model.pth", map_location="cpu")
    face = FaceEmotionModel(num_classes=ckpt["num_classes"], load_pretrained=False)
    face.load_state_dict(ckpt["model_state_dict"])
    face_probs = FaceProbs(face.eval()).eval()
    print("Face model")
    export(face_probs, torch.randn(1, 3, 224, 224), OUT / "face.onnx", "pixels")

    f16_weights(OUT / "face.onnx", OUT / "face.f16w.onnx")

    faces = face_samples()
    ok &= check(OUT / "face.onnx", face_probs, faces, "pixels", 1e-3)
    ok &= check(OUT / "face.f16w.onnx", face_probs, faces, "pixels", 5e-3)

    # ── Voice ──
    ckpt = torch.load(ML / "models/audio_model/best_model.pth", map_location="cpu")
    audio = SimpleAudioEmotionModel(num_classes=ckpt["num_classes"], n_mels=ckpt.get("n_mels", 128))
    audio.load_state_dict(ckpt["model_state_dict"])
    audio.eval()

    class Reference(nn.Module):   # the original model path, for checking
        def forward(self, w):
            p = torch.softmax(audio(w), dim=-1) @ remap_matrix(FusionEmotionPredictor.AUDIO_TO_SHARED, ckpt["num_classes"])
            return p / p.sum(dim=-1, keepdim=True)

    audio_probs = AudioProbs(audio).eval()
    print("Voice model")
    export(audio_probs, torch.randn(1, 48000) * 0.1, OUT / "audio.onnx", "wave")
    ok &= check(OUT / "audio.onnx", Reference().eval(), audio_samples(), "wave", 2e-3)

    sys.exit(0 if ok else 1)


def f16_weights(src: Path, dst: Path):
    """Store large float32 weights as float16, each followed by a Cast back to float32.
    onnxruntime folds the casts when the model loads: half the download, float32 compute."""
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    m = onnx.load(str(src))
    g = m.graph
    keep, casts = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 1024:
            half = numpy_helper.from_array(arr.astype(np.float16), init.name + "__f16")
            keep.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT,
                                          name=init.name + "__cast"))
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(m, str(dst))
    print(f"  wrote {dst.name}  {dst.stat().st_size / 1e6:.1f} MB")


def face_samples():
    """Real faces where available (matplotlib's sample photo), through the real preprocessing,
    with lighting / crop / flip variations; plus a few random tensors."""
    import cv2
    import matplotlib.cbook as cbook
    from preprocessing.face_preprocess import FacePreprocessor
    pre = FacePreprocessor()
    img = cv2.imread(str(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)))
    tmp = OUT / "_sample.jpg"
    xs = []
    for i in range(24):
        v = img.astype(np.float32)
        v = np.clip(v * (0.6 + 0.05 * i) + (i % 5 - 2) * 12, 0, 255).astype(np.uint8)
        if i % 2:
            v = v[:, ::-1]
        h, w = v.shape[:2]
        c = i % 4 * 10
        v = np.ascontiguousarray(v[c:h - c, c:w - c])
        cv2.imwrite(str(tmp), v)
        t = pre.preprocess_image(str(tmp))
        if t is not None:
            xs.append(t[None])
    tmp.unlink(missing_ok=True)
    xs += [torch.randn(1, 3, 224, 224) for _ in range(4)]
    return xs


def audio_samples():
    """Speech-like signals (harmonic sweeps with noise), peak-normalized like the app does."""
    sr, xs = 16000, []
    t = torch.arange(48000) / sr
    for i in range(12):
        f0 = 110 + 25 * i
        s = sum(torch.sin(2 * math.pi * f0 * (k + 1) * t * (1 + 0.1 * torch.sin(2 * math.pi * 0.7 * t))) / (k + 1)
                for k in range(6))
        s = s * (0.5 + 0.5 * torch.sin(2 * math.pi * (1 + i % 3) * t)).abs() + 0.02 * torch.randn(48000)
        xs.append((s / s.abs().max())[None])
    return xs


if __name__ == "__main__":
    main()
