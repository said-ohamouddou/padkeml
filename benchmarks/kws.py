"""Jar 12 of docs/benchmark-plan.md: DS-CNN keyword spotting on Speech Commands v0.02, 20 test clips.

    python benchmarks/kws.py
    python benchmarks/kws.py --export-only      # the jar again from the saved weights

Twelve classes as in MLPerf Tiny: ten words, "unknown" (any other word) and "silence" (background noise).
Input: 10 MFCC x 49 frames of 1 s of 16 kHz audio (40 ms windows, 20 ms steps, 40 mel bands, power
spectrum), computed here with PyTorch; the WAV files are read with Python's wave module. Official
train/test lists (validation clips are not used); the test list is used once, at the end. Unknown and
silence are each about 10% of training and test clips; test silence is cut only from white_noise.wav,
which training never uses.

Not MLPerf Tiny's own test set or feature settings, so the accuracy can't be compared with theirs one to
one. The accuracy is measured on float features; the phone gets them as uint8 (train.json has both).
"""

import argparse
import json
import random
import sys
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import BENCH, ROOT, export_and_record, guard, load_weights  # noqa: E402

from retrobench import serialize  # noqa: E402

DATA = ROOT / "examples" / "data" / "speech_commands"
NAME = "12_kws_dscnn_49x10"
N = 20
WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
CLASSES = WORDS + ["unknown", "silence"]
RATE, WIN, HOP, MELS, MFCC = 16000, 640, 320, 40, 10
RECIPE = dict(seed=0, optimizer="AdamW", lr=3e-3, weight_decay=1e-4, schedule="OneCycleLR", batch=128,
              clip_selection="random.Random(0): training list first, then test list; ~10% unknown "
                             "(random other words) and ~10% silence (background noise pieces, random gain 0-1)",
              noise_files="training: every _background_noise_ file but the last (white_noise.wav); test: only it",
              augmentation="time shift up to 100 ms (torch.roll, one per batch); with p=0.8 noise from the "
                           "training noise files, gain up to 0.1",
              features_normalised="(MFCC - mean) / std, mean and std of the first 4000 training clips",
              jar_clips="test clips torch.randperm(n, seed 0)[:20]")


def read(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == RATE and w.getsampwidth() == 2 and w.getnchannels() == 1, path
        a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    out = np.zeros(RATE, dtype=np.int16)
    out[:min(RATE, len(a))] = a[:RATE]
    return out


def mel_matrix():
    def mel(f):
        return 2595 * np.log10(1 + f / 700)
    pts = 700 * (10 ** (np.linspace(mel(20), mel(4000), MELS + 2) / 2595) - 1)
    freqs = np.fft.rfftfreq(WIN, 1 / RATE)
    m = np.zeros((MELS, len(freqs)), dtype=np.float32)
    for i in range(MELS):
        lo, c, hi = pts[i:i + 3]
        m[i] = np.clip(np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), 0, None)
    return torch.tensor(m)


def dct_matrix():
    n = np.arange(MELS)
    d = np.cos(np.pi / MELS * (n[None, :] + 0.5) * np.arange(MFCC)[:, None]) * np.sqrt(2 / MELS)
    d[0] /= np.sqrt(2)
    return torch.tensor(d, dtype=torch.float32)


class Features:
    """(N, 16000) float audio -> (N, 1, 49, 10) MFCC."""

    def __init__(self, device):
        self.window = torch.hann_window(WIN, device=device)
        self.mel, self.dct = mel_matrix().to(device), dct_matrix().to(device)

    def __call__(self, audio):
        frames = audio.unfold(1, WIN, HOP) * self.window                       # (N, 49, 640)
        power = torch.fft.rfft(frames).abs() ** 2
        return (torch.log(power @ self.mel.T + 1e-6) @ self.dct.T).unsqueeze(1)


def dscnn():
    def cb(i, o, k, s=1, p=0, g=1):
        return [nn.Conv2d(i, o, k, stride=s, padding=p, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    layers = cb(1, 64, (10, 4), (2, 2), (5, 1))
    for _ in range(4):
        layers += cb(64, 64, 3, 1, 1, 64) + cb(64, 64, 1)
    return nn.Sequential(*layers, nn.Dropout(0.2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 12))


def split_lists():
    val = set((DATA / "validation_list.txt").read_text().split())
    test = set((DATA / "testing_list.txt").read_text().split())
    files = {"train": [], "test": []}
    for p in sorted(DATA.glob("*/*.wav")):
        if p.parent.name.startswith("_"):
            continue
        rel = f"{p.parent.name}/{p.name}"
        if rel in test:
            files["test"].append(rel)
        elif rel not in val:
            files["train"].append(rel)
    return files


def select(files, rng, noise_lengths, noise_names):
    """The clips of one split: word clips, ~10% unknown (random other words), ~10% silence (background noise
    pieces). Uses the random draws in a fixed order, so the selection can be replayed without reading audio.
    Returns [(label, file or (noise file, start, gain))]."""
    known = [f for f in files if f.split("/")[0] in WORDS]
    other = [f for f in files if f.split("/")[0] not in WORDS]
    extra = len(known) // 8                                                # 10% of the total each
    chosen = known + rng.sample(other, extra)
    clips = [(WORDS.index(f.split("/")[0]) if f.split("/")[0] in WORDS else 10, f) for f in chosen]
    for _ in range(extra):
        k = rng.randrange(len(noise_lengths))
        s = rng.randrange(noise_lengths[k] - RATE)
        clips.append((11, (noise_names[k], s, rng.uniform(0, 1))))
    return clips


def load(clips, noise):
    """Audio (N, 16000) int16 and labels of selected clips."""
    audio = []
    for _, c in clips:
        if isinstance(c, str):
            audio.append(read(DATA / c))
        else:
            name, s, gain = c
            audio.append((noise[name][s:s + RATE] * gain).astype(np.int16))
    return torch.tensor(np.stack(audio)), torch.tensor([label for label, _ in clips])


def splits():
    """Training and test clips, the same in every run."""
    noise = {p.name: read_long(p) for p in sorted((DATA / "_background_noise_").glob("*.wav"))}
    names = list(noise)
    files = split_lists()
    rng = random.Random(RECIPE["seed"])
    train = select(files["train"], rng, [len(noise[n]) for n in names[:-1]], names[:-1])
    test = select(files["test"], rng, [len(noise[n]) for n in names[-1:]], names[-1:])
    return train, test, noise, names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--export-only", action="store_true", help="the jar again from bench/<jar>/weights.pt")
    ap.add_argument("--force", action="store_true", help="train again although weights exist")
    a = ap.parse_args()
    out = BENCH / NAME
    train, test, noise, names = splits()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat = Features(device)
    if a.export_only:
        rec = json.loads((out / "train.json").read_text())
        finish(load_weights(dscnn(), out), test, noise, feat, rec["feature_mean"], rec["feature_std"], out,
               rec["epochs"], len(train))
        return
    guard(out, a.force)
    xtr, ytr = load(train, noise)
    print(f"{len(xtr)} training clips, {len(test)} test clips", flush=True)
    train_noise = [noise[n] for n in names[:-1]]                     # never white_noise.wav (test silence)
    with torch.no_grad():
        sample = feat(xtr[:4000].to(device).float() / 32768)
    mean, std = sample.mean().item(), sample.std().item()

    def features(a, augment):
        a = a.to(device).float() / 32768
        if augment:
            shift = torch.randint(-1600, 1601, (1,)).item()                 # up to 100 ms
            a = torch.roll(a, shift, 1)
            k = torch.randint(0, len(train_noise), (len(a),))
            starts = torch.randint(0, 16000 * 30, (len(a),))
            mix = torch.stack([torch.tensor(train_noise[int(i)][int(s) % (len(train_noise[int(i)]) - RATE):][:RATE]
                                            .astype(np.float32)) for i, s in zip(k, starts)]).to(device) / 32768
            a = a + mix * torch.rand(len(a), 1, device=device) * 0.1 * (torch.rand(len(a), 1, device=device) < 0.8)
        return (feat(a) - mean) / std

    torch.manual_seed(RECIPE["seed"])
    model = dscnn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    batch = RECIPE["batch"]
    steps = a.epochs * (len(xtr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=RECIPE["lr"], total_steps=steps)
    for epoch in range(a.epochs):
        model.train()
        order = torch.randperm(len(xtr))
        for b in range(len(xtr) // batch):
            i = order[b * batch:(b + 1) * batch]
            opt.zero_grad()
            F.cross_entropy(model(features(xtr[i], True)), ytr[i].to(device)).backward()
            opt.step()
            sched.step()
        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch + 1}/{a.epochs}", flush=True)
    model = model.cpu().eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "weights.pt")
    finish(model, test, noise, feat, mean, std, out, a.epochs, len(xtr))


def finish(model, test, noise, feat, mean, std, out, epochs, n_train):
    """Accuracy on the whole test list (float and uint8 features), then the jar with 20 fixed test clips."""
    device = feat.window.device
    xte, yte = load(test, noise)
    model = model.to(device).eval()
    with torch.no_grad():
        xf = torch.cat([((feat(xte[k:k + 512].to(device).float() / 32768) - mean) / std).cpu()
                        for k in range(0, len(xte), 512)])

        def accuracy(x):
            return torch.cat([model(x[k:k + 512].to(device)).argmax(1).cpu() for k in range(0, len(x), 512)])
        pred = accuracy(xf)
        _, _, _, seen = serialize.quantize_inputs(xf.numpy())
        pred_u8 = accuracy(torch.tensor(seen))
    acc = (pred == yte).float().mean().item()
    words = yte != 11
    per_class = {c: (pred[yte == i] == i).float().mean().item() for i, c in enumerate(CLASSES)}
    print(f"test accuracy {acc:.2%} on {len(xte)} clips; without silence {(pred[words] == yte[words]).float().mean():.2%}; "
          f"with uint8 features {(pred_u8 == yte).float().mean():.2%}")
    pick = torch.randperm(len(xte), generator=torch.Generator().manual_seed(0))[:N].tolist()
    clips = [test[i][1] if isinstance(test[i][1], str) else dict(zip(("noise_file", "start", "gain"), test[i][1]))
             for i in pick]
    export_and_record(model, xf[pick], yte[pick], out, NAME, CLASSES, dict(
        dataset="Speech Commands v0.02, 12 classes (10 words, unknown, silence)", epochs=epochs, recipe=RECIPE,
        training_clips=n_train, test_clips=len(xte), test_accuracy=acc,
        test_accuracy_without_silence=(pred[words] == yte[words]).float().mean().item(),
        test_accuracy_uint8_features=(pred_u8 == yte).float().mean().item(), per_class_accuracy=per_class,
        feature_mean=mean, feature_std=std, test_clip_indices=pick, test_clip_files=clips,
        test_clip_labels=yte[pick].tolist()))


def read_long(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == RATE and w.getsampwidth() == 2 and w.getnchannels() == 1, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()


if __name__ == "__main__":
    main()
