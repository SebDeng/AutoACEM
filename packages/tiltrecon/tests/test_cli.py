import json

import numpy as np

from tiltrecon import sim
from tiltrecon.cli import main


def told(capsys):
    return json.loads(capsys.readouterr().out)


def test_demo_then_volume_then_shape(tmp_path, capsys):
    assert main(["demo", str(tmp_path), "--json"]) == 0
    made = told(capsys)
    vol = tmp_path / "out" / "volume.npy"
    args = ["volume", made["series"], "--out", str(vol), "--blur-a", "4", "--iters", "30",
            "--rounds", "1", "--axis-deg", str(made["axis_deg"]), "--json"]
    assert main(args) == 0
    rec = told(capsys)
    assert rec["ok"] and len(rec["tilts"]) == 15 and rec["axis_from"] == "given"
    assert np.load(vol).dtype == np.float32
    assert json.loads(vol.with_suffix(".json").read_text())["voxel_a"] == 1.0
    assert main(["shape", str(vol), made["truth"], "--voxel-a", "1", "--lowpass-nm", "0.6",
                 "--json"]) == 0
    assert told(capsys)["dice"] > 0.85


def test_lattice_and_the_exit_status(tmp_path, capsys):
    names = []
    for side, pair in zip("ab", sim.lattice_pair(), strict=True):
        for kind, img in zip(("detail", "shape"), pair, strict=True):
            names.append(str(tmp_path / f"{side}_{kind}.npy"))
            np.save(names[-1], img)
    args = ["lattice", "--a", *names[:2], "--b", *names[2:], "--pixel-a", "0.25"]
    assert main([*args, "--fast-axis-deg", "0", "--json"]) == 0
    assert told(capsys)["fitted"]
    assert main(args) == 0
    assert "correlation in the particle" in capsys.readouterr().out
    assert main(["shape", names[0], names[2], "--voxel-a", "1", "--json"]) == 2
    assert not told(capsys)["ok"]
    assert main(["volume", str(tmp_path / "none.json"), "--out", str(tmp_path / "v.npy")]) == 2
