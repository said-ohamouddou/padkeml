"""File formats, the jar, the phone bytecode, the report parser and the CLI."""

import json
import struct
import zipfile

import numpy as np
import pytest
import torch
import torch.nn as nn

import retrobench
from retrobench import cli, serialize
from retrobench.convert import convert
from retrobench.jarfile import runtime_dir
from retrobench.report import Report, ResultsFormatError
from retrobench.runner import device_profile

from .conftest import needs_java


def test_int8_weights_roundtrip():
    w = np.random.RandomState(0).randn(8, 3, 3, 3).astype(np.float32)
    w[2] = 0                                          # an all-zero channel must not divide by zero
    q, scale, deq = serialize.quantize_int8(w)
    assert q.dtype == np.int8 and scale.shape == (8,)
    assert np.all(np.abs(deq - w) <= scale[:, None, None, None] / 2 + 1e-7)
    assert np.array_equal(deq, q.astype(np.float32) * scale[:, None, None, None])


def test_uint8_inputs_roundtrip():
    x = np.random.RandomState(0).randn(5, 3, 4, 4).astype(np.float32)
    x[:, 1] = 0.25                                    # constant channel
    q, scale, offset, deq = serialize.quantize_inputs(x)
    assert q.dtype == np.uint8 and scale.shape == (3,)
    assert np.all(np.abs(deq - x) <= scale[None, :, None, None] / 2 + 1e-6)
    assert np.allclose(deq[:, 1], 0.25)


def test_inputs_file_layout():
    x = np.random.rand(2, 1, 2, 2).astype(np.float32)
    data, seen = serialize.inputs_bytes(x, [3, 4], "float32")
    magic, version, n, size, ch, dtype = struct.unpack(">iiiiib", data[:21])
    assert (magic, version, n, size, ch, dtype) == (serialize.INPUTS_MAGIC, 1, 2, 4, 1, 0)
    assert struct.unpack(">ii", data[-8:]) == (3, 4)
    assert np.array_equal(seen, x)


def test_memory_plan_reuses_buffers():
    m = nn.Sequential(*[nn.Conv2d(4, 4, 3, padding=1) for _ in range(10)])
    g = convert(m.eval(), torch.randn(1, 4, 8, 8))
    sizes, _ = g.plan()
    assert len(sizes) == 2                            # ping-pong between two buffers


def test_jar_layout_and_jad(tmp_path):
    m = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    res = retrobench.export(m, torch.randn(3, 4), out_dir=tmp_path, name="Tiny Net!")
    with zipfile.ZipFile(res.jar) as z:
        names = z.namelist()
        assert names[0] == "META-INF/MANIFEST.MF"
        assert {"rb/BenchMIDlet.class", "rb/ResultsCanvas.class", "rb/Parts.class", "rb/icon.png", "model.bin.0",
                "inputs.bin.0", "bench.cfg", "ref.bin.0"} <= set(names)
        icon = z.read("rb/icon.png")
        assert icon[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", icon[16:24]) == (46, 46)
        assert not any("Qr" in n or "Pack" in n for n in names)          # QR codes were removed in 0.3
        assert "classes.bin" not in names
        assert "input_shape=4\n" in z.read("bench.cfg").decode()
        manifest = z.read("META-INF/MANIFEST.MF").decode()
    assert "MIDlet-1: Tiny Net_, /rb/icon.png, rb.BenchMIDlet" in manifest
    assert "MIDlet-Icon: /rb/icon.png" in manifest
    assert all(len(line.encode()) <= 72 for line in manifest.splitlines())
    jad = res.jad.read_text()
    assert f"MIDlet-Jar-Size: {res.jar.stat().st_size}" in jad
    assert "MicroEdition-Configuration: CLDC-1.1" in jad


def test_phone_classes_are_cldc_bytecode():
    """Java 1.3 class files (major version 47) with preverification (StackMap) data."""
    classes = list((runtime_dir("phone")).rglob("*.class"))
    assert len(classes) >= 8
    for c in classes:
        data = c.read_bytes()
        assert data[:4] == b"\xca\xfe\xba\xbe"
        assert struct.unpack(">H", data[6:8])[0] == 47, c.name
    assert b"StackMap" in (runtime_dir("phone") / "rb" / "Ops.class").read_bytes()


RESULTS = """retrobench-results 1
name=demo
model_id=abc123
platform=Nokia6600i
configuration=CLDC-1.1
profiles=MIDP-2.1
heap_total=2097152
heap_free_start=1900000
heap_free_loaded=1700000
heap_free_end=1690000
heap_total_loaded=2097152
heap_model_bytes=200000
params=100
load_ms=120
first_run_ms=95
n_inputs=3
runs=2
warmup=1
profile_reps=2
output_size=3
outputs=full
[runs]
0,0,0,50 52
1,1,2,49 51
2,-1,1,60 58
[outputs]
0,3.0 1.0 0.5
1,0.1 0.2 0.9
2,0.0 1.0 0.0
[layers]
0,conv1,conv,40,2
1,fc,linear,10,2
[end]
"""


def test_report_parsing(tmp_path):
    p = tmp_path / "r.txt"
    p.write_text(RESULTS)
    rep = retrobench.report(p)
    assert rep.n == 3
    assert rep.accuracy() == 0.5                      # one of two labelled inputs right
    lat = rep.latency()
    assert lat["median_ms"] == 51 and lat["min_ms"] == 49 and lat["max_ms"] == 60
    assert rep.memory()["model_and_inputs_bytes"] == 200000
    assert [round(r["share"], 2) for r in rep.layer_table()] == [0.8, 0.2]
    assert "Nokia6600i" in str(rep)
    assert rep.to_dict()["accuracy_top1"] == 0.5


def test_report_parity_and_mismatch(tmp_path):
    p = tmp_path / "r.txt"
    p.write_text(RESULTS)
    ref = tmp_path / "ref"
    ref.mkdir()
    outs = np.array([[3.0, 1.0, 0.5], [0.1, 0.2, 0.9], [0.0, 1.0, 0.0]])
    np.savez(ref / "reference.npz", export_outputs=outs, torch_outputs=outs, model_id=np.array("abc123"))
    rep = retrobench.report(p, ref=ref)
    assert rep.parity()["ok"] and rep.parity()["max_abs_diff"] == 0
    np.savez(ref / "reference.npz", export_outputs=outs, torch_outputs=outs, model_id=np.array("other"))
    rep = retrobench.report(p, ref=ref)
    assert rep.parity() is None and "does not match" in rep.notes[0]


def test_truncated_results_rejected(tmp_path):
    p = tmp_path / "r.txt"
    p.write_text(RESULTS.replace("[end]\n", ""))
    with pytest.raises(ResultsFormatError):
        Report.load(p)


def test_cli_report_and_info(tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text(RESULTS)
    assert cli.main(["report", str(p), "--json", str(tmp_path / "r.json"), "--layers-csv", str(tmp_path / "l.csv")]) == 0
    assert "demo" in capsys.readouterr().out
    assert (tmp_path / "r.json").exists() and (tmp_path / "l.csv").read_text().startswith("index,")
    m = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    retrobench.export(m, torch.randn(3, 4), out_dir=tmp_path / "e")
    assert cli.main(["info", str(tmp_path / "e")]) == 0
    assert "multiply-adds" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--version"])


def test_sample_helper():
    ds = [(torch.full((1, 2, 2), float(i)), i % 3) for i in range(20)]
    x, y = retrobench.sample(ds, n=5, seed=1)
    assert x.shape == (5, 1, 2, 2) and y.shape == (5,)
    assert torch.equal(y, x[:, 0, 0, 0].long() % 3)


def test_argument_validation(tmp_path):
    m = nn.Linear(4, 2)
    with pytest.raises(ValueError):
        retrobench.export(m, torch.randn(3, 4), [1, 2], out_dir=tmp_path)     # label count
    with pytest.raises(ValueError):
        retrobench.export(m, torch.randn(3, 4), out_dir=tmp_path, weights="int4")
    with pytest.raises(ValueError):
        retrobench.export(m, torch.randn(3, 4), out_dir=tmp_path, runs=0)


def test_caller_model_untouched(tmp_path):
    m = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5))
    m.train()
    before = [p.clone() for p in m.parameters()]
    retrobench.export(m, torch.randn(3, 4), out_dir=tmp_path)
    assert m.training
    assert all(torch.equal(a, b) for a, b in zip(before, m.parameters()))


DATA = __import__("pathlib").Path(__file__).parent / "data"


def test_real_phone_file_memory_flagged_and_old_timing_noted():
    """A real Nokia 6600i results file (0.1 jar): its heap figures can't hold the model."""
    rep = retrobench.report(DATA / "nokia6600i_lenet_v0.1.txt")
    mem = rep.memory()
    assert mem["model_and_inputs_bytes"] == 24376
    assert mem["model_and_inputs_min_bytes"] == 4 * 61706 and not mem["measured"]
    assert mem["heap_used_bytes"] == 2097152 - 1724212          # after loading: app + model + inputs
    text = str(rep)
    assert "364 KB in use after loading" in text and "at least 241 KB" in text and "NOT MEASURABLE" not in text
    assert any("redrew the progress screen" in n for n in rep.to_dict()["notes"])
    assert rep.latency()["median_ms"] == 322 and rep.accuracy() == 0.97


def test_memory_measured_and_isolated_timing(tmp_path):
    p = tmp_path / "r.txt"
    p.write_text(RESULTS.replace("params=100\n", "params=100\nheap_model_min_bytes=1000\ntiming=isolated\n"))
    rep = retrobench.report(p)
    assert rep.memory()["measured"]
    assert "model + inputs 195 KB" in str(rep) and "NOT MEASURABLE" not in str(rep)
    assert not any("redrew" in n for n in rep.to_dict()["notes"])


def test_steady_state_leaves_out_first_pass(tmp_path):
    rep = retrobench.report(DATA / "nokia6600i_lenet_v0.2.txt")
    st, full = rep.steady_state(), rep.latency()
    assert st["passes"] == "2-5" and st["measurements"] == 400 == full["measurements"] - 100
    expected = rep.times_ms[:, 1:]
    assert st["median_ms"] == np.median(np.median(expected, axis=1)) and st["max_ms"] == expected.max()
    assert st["mean_ms"] < full["mean_ms"]
    text = str(rep)
    assert "steady     passes 2-5 of 5 (pass 1 left out): median 317.0 ms" in text
    assert rep.to_dict()["latency_steady_state"]["passes"] == "2-5"
    assert not any("redrew" in n for n in rep.to_dict()["notes"])          # 0.2 jar
    one = tmp_path / "one.txt"                                              # a single pass: no steady line
    one.write_text(RESULTS.replace("runs=2", "runs=1").replace(" 52\n", "\n").replace(" 51\n", "\n")
                   .replace(" 58\n", "\n"))
    r1 = retrobench.report(one)
    assert r1.steady_state() is None and "steady" not in str(r1)


# ---------------------------------------------------------------- JSON results (0.3+)

RESULTS_JSON = {
    "format": "retrobench-results", "version": 2, "name": "demo", "model_id": "abc123",
    "platform": "Nokia6600i", "configuration": "CLDC-1.1", "profiles": "MIDP-2.1", "java_vm": None,
    "heap_total": 2097152, "heap_free_start": 1900000, "heap_free_loaded": 1700000, "heap_free_end": 1690000,
    "heap_total_loaded": 2097152, "heap_model_bytes": 200000, "params": 100, "load_ms": 120, "first_run_ms": 95, "n_inputs": 3, "runs": 2, "warmup": 1,
    "profile_reps": 2, "output_size": 3, "outputs": "full", "ref_agree": None, "ref_max_rel_diff": None,
    "labels": [0, 1, -1], "preds": [0, 2, 1], "times_ms": [[50, 52], [49, 51], [60, 58]],
    "output_values": [[3.0, 1.0, 0.5], [0.1, 0.2, 0.9], [0.0, 1.0, 0.0]],
    "layers": [{"index": 0, "name": "conv1", "kind": "conv", "ms_total": 40, "reps": 2},
               {"index": 1, "name": "fc", "kind": "linear", "ms_total": 10, "reps": 2}],
    "complete": True,
}


def test_json_results_read_like_the_old_text_file(tmp_path):
    j, t = tmp_path / "r.json", tmp_path / "r.txt"
    j.write_text(json.dumps(RESULTS_JSON))
    t.write_text(RESULTS)
    a, b = retrobench.report(j), retrobench.report(t)
    assert a.to_dict() == b.to_dict()
    assert a.accuracy() == 0.5 and a.latency()["median_ms"] == 51
    assert [round(r["share"], 2) for r in a.layer_table()] == [0.8, 0.2]


def test_json_results_top5_and_phone_parity(tmp_path):
    d = dict(RESULTS_JSON, outputs="top5", ref_agree=3, ref_max_rel_diff=2.5e-7)
    del d["output_values"]
    d["output_top5"] = [[[0, 3.0], [1, 1.0], [2, 0.5]], [[2, 0.9], [1, 0.2], [0, 0.1]], [[1, 1.0], [0, 0.0], [2, 0.0]]]
    p = tmp_path / "r.json"
    p.write_text(json.dumps(d))
    rep = retrobench.report(p)
    assert rep.top5[1][0] == (2, 0.9) and rep.top5_accuracy() == 1.0
    par = rep.parity()
    assert par["ok"] and par["max_rel_diff"] == 2.5e-7 and par["agree_with_export"] == 1.0


@pytest.mark.parametrize("change, message", [
    (lambda d: d.pop("complete"), "truncated"),
    (lambda d: d.update(version=3), "unsupported results version"),
    (lambda d: d.update(format="other"), "not a retrobench results file"),
    (lambda d: d.pop("times_ms"), "missing or has a bad field"),
    (lambda d: d.update(preds=[0, 1]), "different lengths"),
])
def test_bad_json_results_rejected(tmp_path, change, message):
    d = json.loads(json.dumps(RESULTS_JSON))
    change(d)
    p = tmp_path / "r.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ResultsFormatError, match=message):
        Report.load(p)


def test_cut_off_json_rejected(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps(RESULTS_JSON, indent=1)[:300])       # e.g. the phone stopped while saving
    with pytest.raises(ResultsFormatError, match="truncated or damaged"):
        Report.load(p)


def _strict_json(text):
    """json.loads that refuses NaN/Infinity, which are not valid JSON."""
    def bad(c):
        raise ValueError(f"not valid JSON: {c}")
    return json.loads(text, parse_constant=bad)


@needs_java
def test_phone_code_writes_strict_json(tmp_path):
    """The Java code (the same as on the phone) writes valid JSON: escaped names, no NaN."""
    m = nn.Sequential(nn.Conv2d(3, 4, 3), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 6 * 6, 3))
    x = torch.randn(6, 3, 8, 8)
    res = retrobench.export(m, x, [0, 1, 2, 0, 1, 2], out_dir=tmp_path / "e", name='Quote"Back\\slash',
                            runs=2, warmup=0, profile_reps=1, class_names=["cat", "déjà vu", "dog"])
    rep = retrobench.verify(res)
    text = (res.out_dir / "desktop_results.json").read_text(encoding="ascii")    # ASCII only
    d = _strict_json(text)
    assert d["format"] == "retrobench-results" and d["version"] == 2 and d["complete"] is True
    assert d["name"] == "Quote_Back_slash"                     # the export makes names manifest-safe
    assert len(d["preds"]) == len(d["times_ms"]) == 6 and all(len(t) == 2 for t in d["times_ms"])
    assert [l["kind"] for l in d["layers"]] == ["conv", "linear"]
    assert d["ref_agree"] == 6 and d["ref_max_rel_diff"] < 1e-3
    assert d["input_shape"] == [3, 8, 8] and d["batch_size"] == 1
    assert rep.parity()["ok"] and rep.n == 6
    assert rep.input_shape() == "3x8x8" and rep.batch_size == 1
    assert "6 inputs x 2 runs (+0 warm-up), input 3x8x8, batch 1," in str(rep)
    assert rep.to_dict()["benchmark"]["input_shape"] == "3x8x8" and rep.to_dict()["benchmark"]["batch_size"] == 1
    with zipfile.ZipFile(res.jar) as z:
        assert "input_shape=3,8,8\n" in z.read("bench.cfg").decode()
        names = z.read("classes.bin")
    assert struct.unpack(">i", names[:4])[0] == 3 and "déjà vu".encode() in names
    assert res.info["class_names"] == ["cat", "déjà vu", "dog"]


def test_class_names_must_match_outputs(tmp_path):
    m = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    with pytest.raises(ValueError, match="2 outputs"):
        retrobench.export(m, torch.randn(3, 4), out_dir=tmp_path, class_names=["a", "b", "c"])


def test_class_names_bytes_are_readutf_safe():
    data = serialize.class_names_bytes(["cat", "x" * 40, "\ud800!", "\U0001F600", "\x00"])
    count, pos, out = struct.unpack(">i", data[:4])[0], 4, []
    for _ in range(count):
        n = struct.unpack(">H", data[pos:pos + 2])[0]
        out.append(data[pos + 2:pos + 2 + n].decode("utf-8"))
        pos += 2 + n
    assert pos == len(data)
    assert out == ["cat", "x" * 24, "?!", "?", "?"]


def test_emulator_device_profile(tmp_path):
    """The screen-size profile for `retrobench emulate`, made from MicroEmulator's own device file."""
    original = """<device>
    <display resizable="true">
        <rectangle>
            <x>0</x>
            <y>0</y>
            <width>176</width>
            <height>220</height>
        </rectangle>
        <paintable>
            <x>0</x>
            <y>22</y>
            <width>176</width>
            <height>176</height>
        </paintable>
            <paintable>
                <x>78</x>
                <y>206</y>
            <paintable>
                <x>88</x>
                <y>206</y>
            <paintable>
                <x>1</x>
                <y>203</y>
            <paintable>
                <x>106</x>
                <y>203</y>
</device>"""
    jar = tmp_path / "emu.jar"
    with zipfile.ZipFile(jar, "w") as z:
        z.writestr("org/microemu/device/resizable/device.xml", original)
    path = device_profile(jar, tmp_path / "dev", 240, 320)
    xml = (tmp_path / "dev" / path).read_text()
    assert "<width>240</width>\n            <height>320</height>" in xml
    assert "<width>240</width>\n            <height>276</height>" in xml
    assert "<x>170</x>\n                <y>303</y>" in xml and 'resizable="false"' in xml
    png = (tmp_path / "dev" / "rbdevice" / "normal.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (240, 320)


def test_real_phone_json_file():
    """A real Nokia 6600i results file from a 0.3 jar: strict JSON, same model as the 0.2 run."""
    path = DATA / "nokia6600i_lenet_v0.3.json"
    d = _strict_json(path.read_text(encoding="ascii"))
    assert d["platform"] == "Nokia6600i-1c/36.16" and d["model_id"] == "554f28fb7a9d" and d["complete"]
    rep = retrobench.report(path)
    assert rep.accuracy() == 0.97 and rep.latency()["median_ms"] == 321
    assert rep.parity()["ok"] and not rep.memory()["measured"]
    old = retrobench.report(DATA / "nokia6600i_lenet_v0.2.txt")
    assert abs(rep.latency()["median_ms"] - old.latency()["median_ms"]) < 10       # same timed code


def test_real_phone_cifar10_json_file():
    """CIFAR-10 on a real Nokia 6600i (0.3 jar): class names in the export, about 2.1 s per photo."""
    path = DATA / "nokia6600i_cifar10_v0.3.json"
    d = _strict_json(path.read_text(encoding="ascii"))
    assert d["model_id"] == "26352dc7b81a" and d["n_inputs"] == 50 and d["runs"] == 3
    rep = retrobench.report(path)
    assert rep.accuracy() == 0.92 and rep.parity()["ok"]
    lat = rep.latency()
    assert lat["median_ms"] == 2114 and lat["max_ms"] == 2886
    per_input = np.median(rep.times_ms, axis=1)
    assert per_input.max() - per_input.min() < 50          # the pauses do not depend on the photo


def _cifar_like(side_pool=4):
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(3, 16), block(16, 32), block(32, 64), nn.AdaptiveAvgPool2d(side_pool), nn.Flatten(),
                         nn.Linear(64 * side_pool * side_pool, 10)).eval()


@needs_java
def test_single_big_image(tmp_path):
    """One 128x128 colour image: fits an old phone's heap where 50 would not, and runs end to end."""
    import warnings as w
    torch.manual_seed(0)
    with w.catch_warnings():
        w.simplefilter("error")                                   # no heap warning for one input
        res = retrobench.export(_cifar_like(), torch.randn(1, 3, 128, 128), [3], out_dir=tmp_path,
                                runs=2, warmup=0, profile_reps=1, class_names=[str(i) for i in range(10)])
    assert res.info["n_inputs"] == 1 and res.info["heap_estimate_bytes"] < 1900 * 1024
    rep = retrobench.verify(res)
    assert rep.n == 1 and rep.parity()["ok"]
    lat = rep.latency()
    assert lat["ci95_mean_ms"] >= 0.0 and lat["measurements"] == 2
    assert "parity     OK" in str(rep)


def test_heap_warning_says_how_many_inputs_fit(tmp_path):
    with pytest.warns(UserWarning, match=r"about \d\d inputs fit \(each takes 2\d KB\), e\.g\. inputs\[:\d\d\]"):
        retrobench.export(_cifar_like(), torch.randn(50, 3, 96, 96), out_dir=tmp_path / "a", profile_reps=0)
    with pytest.warns(UserWarning, match="Even one input does not fit.*activations smaller"):
        retrobench.export(_cifar_like(), torch.randn(1, 3, 160, 160), out_dir=tmp_path / "b", profile_reps=0)


def test_old_results_get_input_shape_from_the_export():
    """0.2 text files carry no shape: the report takes it from the export folder."""
    rep = retrobench.report(DATA / "nokia6600i_lenet_v0.2.txt", ref=DATA.parent.parent / "examples" / "bench_lenet")
    assert rep.input_shape() == "1x28x28" and rep.batch_size == 1
    assert "100 inputs x 5 runs (+2 warm-up), input 1x28x28, batch 1, 61,706 parameters" in str(rep)
    assert retrobench.report(DATA / "nokia6600i_lenet_v0.2.txt").input_shape() is None


def test_real_phone_big256_json_file():
    """One 256x256 colour photo on a real Nokia 6600i: it fits, about 36 s per run, same answer as the PC."""
    path = DATA / "nokia6600i_big256_v0.3.json"
    d = _strict_json(path.read_text(encoding="ascii"))
    assert d["input_shape"] == [3, 256, 256] and d["n_inputs"] == 1 and d["complete"]
    rep = retrobench.report(path)
    assert rep.parity()["ok"] and rep.preds[0] == 4 and rep.labels[0] == 7          # deer, truly a horse
    assert rep.latency()["median_ms"] == 36126 and rep.input_shape() == "3x256x256"


def test_jar_data_is_stored_in_small_parts(tmp_path):
    """Phones hold each opened jar file whole in memory: the data files are cut into small parts."""
    import warnings as w
    from retrobench.serialize import PART_BYTES
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 600), nn.ReLU(), nn.Linear(600, 10)).eval()     # ~175 KB of weights
    with w.catch_warnings():
        w.simplefilter("error")
        res = retrobench.export(m, torch.randn(700, 64), out_dir=tmp_path, profile_reps=0)
    with zipfile.ZipFile(res.jar) as z:
        sizes = {i.filename: i.file_size for i in z.infolist()}
        cfg = dict(line.split("=", 1) for line in z.read("bench.cfg").decode().splitlines())
        for base, magic in (("model.bin", b"RBM1"), ("inputs.bin", b"RBI1"), ("ref.bin", b"RBR1")):
            count = int(cfg[base.replace(".bin", "_parts")])
            parts = [f"{base}.{i}" for i in range(count)]
            assert set(parts) == {n for n in sizes if n.startswith(base)} and base not in sizes
            assert all(sizes[n] == PART_BYTES for n in parts[:-1]) and 0 < sizes[parts[-1]] <= PART_BYTES
            assert z.read(parts[0])[:4] == magic
        assert int(cfg["model_parts"]) > 4 and int(cfg["inputs_parts"]) > 1
        model_bin = b"".join(z.read(f"model.bin.{i}") for i in range(int(cfg["model_parts"])))
        in_bin = b"".join(z.read(f"inputs.bin.{i}") for i in range(int(cfg["inputs_parts"])))
    import hashlib
    assert hashlib.sha256(model_bin + in_bin).hexdigest()[:12] == res.info["model_id"]     # formats unchanged


@needs_java
def test_parts_load_on_desktop(tmp_path):
    """Several parts of model, inputs and reference, read back by the phone's own code."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 600), nn.ReLU(), nn.Linear(600, 10)).eval()
    for dtype, weights in (("uint8", "float32"), ("float32", "int8")):
        res = retrobench.export(m, torch.randn(700, 64), out_dir=tmp_path / dtype, runs=1, warmup=0,
                                profile_reps=0, input_dtype=dtype, weights=weights)
        rep = retrobench.verify(res)
        assert rep.parity()["ok"] and rep.meta["ref_agree"] in (700, "700")
    none = retrobench.export(m, torch.randn(2, 64), out_dir=tmp_path / "noref", runs=1, embed_reference="none")
    assert retrobench.verify(none).meta.get("ref_agree") in ("", None)


def test_estimate_counts_everything(tmp_path):
    """Weights + buffers + overhead, and per input: the input, the PC's outputs, the results text and times."""
    res = retrobench.export(nn.Linear(4, 3), torch.randn(5, 4), out_dir=tmp_path, profile_reps=0)
    i = res.info
    assert i["reference_heap_bytes"] == 4 * 5 * (3 + 1)
    per_input = 4 + 4 * 4 + 6 * (24 + 8 * 5 + 3 + 13 * 3) + 8 * 5 + 100
    assert i["heap_per_input_bytes"] == per_input
    assert i["heap_estimate_bytes"] == 4 * (i["params"] + i["buffer_floats"]) + 5 * per_input + 64 * 1024


def test_results_text_bound_covers_real_files():
    """The bound on the results text is above every real phone file, and not far above."""
    from retrobench.export import results_text_chars
    for path in sorted(DATA.glob("*.json")):
        d = json.loads(path.read_text())
        fixed, each = results_text_chars(d["runs"], d["output_size"], 100, len(d["layers"]))
        size = len(path.read_text())
        assert size <= fixed + each * d["n_inputs"] <= 1.6 * size + 1500, path.name


def test_many_inputs_are_limited_by_the_results_text(tmp_path):
    """Small inputs, many of them with many outputs: the results text is what does not fit."""
    with pytest.warns(UserWarning, match="results .* KB.*inputs fit"):
        res = retrobench.export(nn.Linear(4, 100), torch.randn(1500, 4), out_dir=tmp_path, profile_reps=0, force=True)
    i = res.info
    assert i["results_heap_bytes"] > 10 * i["inputs_heap_bytes"]


def test_heap_warning_names_the_biggest_part(tmp_path):
    big = nn.Sequential(nn.Linear(16, 700), nn.ReLU(), nn.Linear(700, 700), nn.ReLU(), nn.Linear(700, 4))
    with pytest.warns(UserWarning, match="mostly the weights.*fewer parameters"):
        retrobench.export(big, torch.randn(2, 16), out_dir=tmp_path / "w", profile_reps=0)


def test_ci_of_the_mean_counts_the_pauses():
    """The +- of the mean comes from all timed runs, not from the per-input medians that hide pauses."""
    rep = retrobench.report(DATA / "nokia6600i_lenet_v0.3.json")
    t = rep.times_ms.reshape(-1)
    assert rep.latency()["ci95_mean_ms"] == pytest.approx(1.96 * t.std(ddof=1) / np.sqrt(t.size), rel=1e-2)
    assert 2.9 < rep.latency()["ci95_mean_ms"] < 3.3
    three = retrobench.report(DATA / "nokia6600i_big256_v0.3.json")               # 3 runs: Student's t = 4.30
    t = three.times_ms.reshape(-1)
    assert three.latency()["ci95_mean_ms"] == pytest.approx(4.303 * t.std(ddof=1) / np.sqrt(3), rel=1e-3)


@pytest.mark.parametrize("name,used_kb", [("lenet", 364), ("cifar10", 393), ("big256", 1341)])
def test_heap_in_use_after_loading_on_real_phone(name, used_kb):
    rep = retrobench.report(DATA / f"nokia6600i_{name}_v0.3.json")
    mem = rep.memory()
    assert round(mem["heap_used_bytes"] / 1024) == used_kb
    assert 0 < mem["heap_used_bytes"] - mem["model_and_inputs_min_bytes"] < 40 * 1024
    assert f"{used_kb} KB in use after loading" in str(rep)


@needs_java
def test_parity_catches_one_wrong_weight(tmp_path):
    """Parity must fail when exactly one weight differs, not only when the model is badly broken."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(1, 6, 5), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(6, 16, 5), nn.ReLU(),
                          nn.Flatten(), nn.Linear(16 * 8 * 8, 10)).eval()
    x = torch.randn(20, 1, 28, 28)
    good = retrobench.export(model, x, out_dir=tmp_path / "good", profile_reps=0)
    with torch.no_grad():
        model[3].weight[7, 2, 1, 3] *= 1.5                   # one weight of the second convolution
    bad = retrobench.export(model, x, out_dir=tmp_path / "bad", profile_reps=0)
    with zipfile.ZipFile(good.jar) as z:
        files = {n: z.read(n) for n in z.namelist()}
    with zipfile.ZipFile(bad.jar) as z:
        changed = {n: z.read(n) for n in z.namelist() if n.startswith("model.bin.")}
    assert changed.keys() == {n for n in files if n.startswith("model.bin.")}
    assert sum(changed[n] != files[n] for n in changed) == 1                # one part differs: one weight
    files.update(changed)
    with zipfile.ZipFile(good.jar, "w", zipfile.ZIP_DEFLATED) as z:      # the good jar with the bad weights
        for n, b in files.items():
            z.writestr(n, b)
    rep = retrobench.verify(good)
    assert not rep.parity()["ok"] and "MISMATCH" in str(rep)
    assert 1e-5 < rep.parity()["max_rel_diff"] < 1e-2


def test_phone_folder_option_in_the_config(tmp_path):
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    for flag, expected in ((None, "phone_folder=1"), (True, "phone_folder=1"), (False, "phone_folder=0")):
        kw = {} if flag is None else {"phone_folder": flag}
        res = retrobench.export(model, torch.randn(2, 4), out_dir=tmp_path / str(flag), name="t", **kw)
        with zipfile.ZipFile(res.jar) as z:
            assert expected in z.read("bench.cfg").decode().splitlines()


def test_far_too_big_model_refused_unless_forced(tmp_path):
    big = nn.Sequential(nn.Flatten(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 10))     # ~4.2 MB of weights
    with pytest.raises(retrobench.ModelTooBigError, match="more than twice") as e:
        retrobench.export(big, torch.randn(1, 1024), out_dir=tmp_path / "a", name="big")
    assert "fewer parameters" in str(e.value) and "force=True" in str(e.value)
    assert not list((tmp_path / "a").glob("*"))                                        # nothing written
    with pytest.warns(UserWarning, match="Java heap"):
        res = retrobench.export(big, torch.randn(1, 1024), out_dir=tmp_path / "b", name="big", force=True)
    assert res.jar.exists() and res.info["heap_estimate_bytes"] > 2 * 1900 * 1024


def test_over_the_limit_but_under_twice_only_warns(tmp_path):
    mid = nn.Sequential(nn.Flatten(), nn.Linear(1024, 600), nn.ReLU(), nn.Linear(600, 10))       # ~2.4 MB of weights
    with pytest.warns(UserWarning, match="Java heap"):
        res = retrobench.export(mid, torch.randn(1, 1024), out_dir=tmp_path, name="mid")
    assert res.jar.exists() and 1900 * 1024 < res.info["heap_estimate_bytes"] <= 2 * 1900 * 1024
