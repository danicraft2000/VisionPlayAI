import json
import os
import warnings

import numpy as np
import pytest

from conftest import needs_ffmpeg
from visionengine.data import licenses

torch = pytest.importorskip("torch")


def test_licenses():
    assert licenses.check("own") == (True, "own")
    assert licenses.check("Creative Commons BY")[0]
    assert licenses.check("CC0 / domínio público") == (True, "cc0")
    ok, why = licenses.check("Gravei da TV aberta")
    assert not ok and "licença" in why
    assert not licenses.check("")[0]


def test_synthetic_dataset_items():
    from visionengine.data import SyntheticBroadcastDataset, collate
    ds = SyntheticBroadcastDataset(n=12, frames=9, size=(48, 32), num_channels=3)
    items = [ds[i] for i in range(6)]
    for it in items:
        v = it["video"]
        assert v.shape == (3, 9, 32, 48) and v.min() >= -1 and v.max() <= 1
        assert it["caption"] and 1 <= it["genre"] <= 6 and 1 <= it["channel"] <= 3
    assert len({it["genre"] for it in items}) == 6  # um clipe de cada gênero
    b = collate(items[:4])
    assert b["video"].shape == (4, 3, 9, 32, 48) and b["genre"].dtype == torch.long
    again = ds[0]["video"]
    assert torch.equal(again, items[0]["video"])  # determinístico


@needs_ffmpeg
def test_ffmpeg_write_read_hls_and_image(tmp_path):
    from visionengine.media import VideoWriter, probe, read_frames, to_hls, write_image, write_video
    frames = [np.full((32, 48, 3), i * 10, np.uint8) for i in range(24)]
    mp4 = write_video(frames, str(tmp_path / "a.mp4"), fps=12, quiet=True)
    info = probe(mp4)
    assert (info["width"], info["height"]) == (48, 32) and abs(info["duration"] - 2.0) < 0.2
    back = read_frames(mp4, (24, 16), fps=12)
    assert back.shape[1:] == (16, 24, 3) and 20 <= len(back) <= 25
    pl = to_hls(mp4, str(tmp_path / "hls"), segment_seconds=1, quiet=True)
    assert os.path.exists(pl) and "#EXTM3U" in open(pl).read()
    with VideoWriter(str(tmp_path / "up.mp4"), (48, 32), 12, out_size=(96, 64), quiet=True) as vw:
        vw.write_many(frames[:6])
    assert probe(str(tmp_path / "up.mp4"))["width"] == 96
    img = write_image(frames[5], str(tmp_path / "t.jpg"), size=(96, 64))
    assert os.path.getsize(img) > 0
    with pytest.raises(ValueError):
        VideoWriter(str(tmp_path / "x.mp4"), (47, 32), 12, quiet=True)


@needs_ffmpeg
def test_manifest_and_clip_dataset(tmp_path):
    from visionengine.data import VideoClipDataset, build_manifest
    from visionengine.media import write_video
    folder = tmp_path / "clipes"
    folder.mkdir()
    write_video([np.full((40, 64, 3), 100, np.uint8)] * 20, str(folder / "abertura_do_jornal.mp4"), fps=10, quiet=True)
    with pytest.raises(ValueError):
        build_manifest(str(folder), "TV aberta", "telejornal")
    man = build_manifest(str(folder), "own", "telejornal", channel="horizonte")
    assert man["items"][0]["caption"] == "abertura do jornal"
    man["items"].append(dict(man["items"][0], license="desconhecida"))
    path = tmp_path / "m.json"
    path.write_text(json.dumps(man))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ds = VideoClipDataset(str(path), frames=9, size=(32, 16), fps=10, channel_ids={"horizonte": 2})
    assert len(ds) == 1 and any("licen" in str(x.message) for x in w)
    it = ds[0]
    assert it["video"].shape == (3, 9, 16, 32) and it["channel"] == 2 and it["genre"] == 1


def test_lora_inject_merge_and_reload():
    from visionengine.models.dit import VideoDiT
    from visionengine.train.lora import LoRALinear, inject_lora, load_lora, lora_state_dict, merge_lora
    torch.manual_seed(0)
    dit = VideoDiT(in_ch=4, dim=32, depth=2, heads=2, text_dim=16, num_channels=2)
    for p in dit.parameters():  # pesos não nulos para a saída não ser zero
        torch.nn.init.normal_(p, std=0.05)
    x, t = torch.randn(1, 4, 2, 4, 4), torch.rand(1)
    c = {"text": torch.randn(1, 3, 16), "text_mask": torch.ones(1, 3), "text_pooled": torch.randn(1, 16)}
    with torch.no_grad():
        base = dit(x, t, **c)
    names = inject_lora(dit, rank=4, alpha=8)
    assert names and all(isinstance(dit.get_submodule(n), LoRALinear) for n in names)
    assert all(not p.requires_grad for n, p in dit.named_parameters() if ".base." in n)
    with torch.no_grad():
        assert torch.allclose(dit(x, t, **c), base, atol=1e-6)  # up = 0: não muda nada no começo
        for m in dit.modules():
            if isinstance(m, LoRALinear):
                torch.nn.init.normal_(m.up.weight, std=0.1)
        tuned = dit(x, t, **c)
    assert not torch.allclose(tuned, base)
    sd = {k: v.clone() for k, v in lora_state_dict(dit).items()}
    assert len(sd) == 2 * len(names)
    merge_lora(dit)
    assert not any(isinstance(m, LoRALinear) for m in dit.modules())
    with torch.no_grad():
        assert torch.allclose(dit(x, t, **c), tuned, atol=1e-5)  # somado nos pesos, mesmo resultado
    torch.manual_seed(0)
    dit2 = VideoDiT(in_ch=4, dim=32, depth=2, heads=2, text_dim=16, num_channels=2)
    inject_lora(dit2, rank=4, alpha=8)
    assert load_lora(dit2, sd) == len(sd)
