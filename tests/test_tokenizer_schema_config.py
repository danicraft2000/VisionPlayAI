import json

import pytest

from visionengine import config, jsonschema_lite
from visionengine.tokenizer import BOS, EOS, PAD, BPETokenizer

CORPUS = ["telejornal: apresentador no estúdio, tarja da manchete",
          "esportes: campo de futebol visto de cima, bola cruzando o gramado",
          "documentário: ondas do mar ao pôr do sol, câmera calma",
          "comercial: produto redondo girando sobre fundo colorido"] * 20


def test_bpe_roundtrip_and_compression():
    tok = BPETokenizer.train(CORPUS, vocab_size=400, min_freq=2)
    assert 260 < tok.vocab_size <= 400
    for text in CORPUS[:4] + ["Ação! Informação com ç, ã, é e emoji 📺", ""]:
        ids = tok.encode(text)
        assert tok.decode(ids) == text
    text = CORPUS[0]
    assert len(tok.encode(text)) < len(text.encode("utf-8")) / 2  # as fusões comprimem


def test_bpe_batch_and_files(tmp_path):
    tok = BPETokenizer.train(CORPUS, vocab_size=300)
    ids, mask = tok.batch(["telejornal", "", "x" * 500], max_len=16)
    assert all(len(r) == 16 for r in ids) and all(len(m) == 16 for m in mask)
    assert ids[0][0] == BOS and EOS in ids[0] and ids[0][-1] == PAD
    assert ids[1][:2] == [BOS, EOS] and sum(mask[1]) == 2      # legenda vazia ainda tem 2 tokens
    assert ids[2][-1] == EOS and sum(mask[2]) == 16             # texto longo é cortado com EOS no fim
    path = tmp_path / "tok.json"
    tok.save(str(path))
    back = BPETokenizer.load(str(path))
    assert back.merges == tok.merges
    bad = json.loads(path.read_text())
    bad["merges"] = [[999999, 4]]
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        BPETokenizer.load(str(path))


def test_channel_schema_accepts_example_and_rejects_errors():
    from visionengine.channel import package
    schema = jsonschema_lite.load_schema(config.schema_path("channel.schema.json"))
    ex = package.example()
    assert jsonschema_lite.validate(ex, schema) == []
    bad = json.loads(json.dumps(ex))
    bad["channel"]["color"] = "azul"
    bad["programs"][0]["duration_min"] = 300
    bad["programs"][0]["start"] = "25:00"
    bad["programs"][0]["days"] = [1, 1]
    del bad["channel"]["name"]
    errs = jsonschema_lite.validate(bad, schema)
    joined = "\n".join(errs)
    for frag in ("color", "duration_min", "start", "days", "name"):
        assert frag in joined, frag


def test_dataset_schema():
    schema = jsonschema_lite.load_schema(config.schema_path("dataset.schema.json"))
    ok = {"schema": "visionengine.dataset/1", "root": "/x", "items": [
        {"path": "a.mp4", "caption": "telejornal", "genre": "telejornal", "license": "own"}]}
    assert jsonschema_lite.validate(ok, schema) == []
    ok["items"][0]["license"] = "TV aberta"
    assert jsonschema_lite.validate(ok, schema)


def test_yaml_inherit_and_overrides(tmp_path):
    cfg = config.load_config("train/dit_gpu12gb.yaml", ["train.lr=5e-5", "data.frames=33", "novo.valor=true"])
    assert cfg["model"]["dit"]["dim"] == 576 and cfg["model"]["dit"]["heads"] == 9
    assert cfg["data"]["size"] == [512, 288]
    assert cfg["train"]["lr"] == 5e-5 and cfg["data"]["frames"] == 33 and cfg["novo"]["valor"] is True
    assert cfg["train"]["cond_dropout"] == 0.1  # herdado do dit_gpu8gb
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("inherit: b.yaml\nx: 1\n")
    b.write_text("inherit: a.yaml\ny: 2\n")
    with pytest.raises(ValueError):
        config.load_yaml(str(a))


@pytest.mark.parametrize("name", ["smoke_cpu", "vae_gpu8gb", "vae_gpu12gb", "vae_gpu24gb", "dit_gpu8gb",
                                  "dit_gpu12gb", "dit_gpu24gb"])
def test_all_train_configs_are_consistent(name):
    cfg = config.load_config(f"train/{name}.yaml")
    w, h = cfg["data"]["size"]
    assert (cfg["data"]["frames"] - 1) % 4 == 0
    if "dit" in cfg.get("model", {}):
        assert w % 16 == 0 and h % 16 == 0, "o DiT precisa de múltiplos de 16"
        d = cfg["model"]["dit"]
        assert d["dim"] % d["heads"] == 0 and (d["dim"] // d["heads"]) % 2 == 0
    else:
        assert w % 8 == 0 and h % 8 == 0
