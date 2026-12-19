import json
import struct

import numpy as np
import pytest

from visionengine import safetensors_io as st

torch = pytest.importorskip("torch")


def _sample():
    g = torch.Generator().manual_seed(0)
    return {
        "f32": torch.randn(3, 4, generator=g),
        "f16": torch.randn(5, generator=g).half(),
        "bf16": torch.randn(2, 3, generator=g).bfloat16(),
        "i64": torch.arange(6).reshape(2, 3),
        "i32": torch.tensor([1, -2, 3], dtype=torch.int32),
        "i8": torch.tensor([-5, 7], dtype=torch.int8),
        "u8": torch.tensor([0, 255], dtype=torch.uint8),
        "bool": torch.tensor([True, False, True]),
        "scalar": torch.tensor(3.5),
        "empty": torch.zeros(0, 4),
    }


def test_roundtrip_all_dtypes(tmp_path):
    data = _sample()
    path = tmp_path / "w.safetensors"
    st.save_file(data, str(path), metadata={"origem": "teste", "versão": "0.5.0"})
    back = st.load_file(str(path))
    assert set(back) == set(data)
    for k, v in data.items():
        assert back[k].dtype == v.dtype and back[k].shape == v.shape
        assert torch.equal(back[k], v), k
    assert st.load_metadata(str(path)) == {"origem": "teste", "versão": "0.5.0"}
    info = st.summarize(str(path))
    assert info["tensors"] == len(data)
    assert info["params"] == sum(v.numel() for v in data.values())


def test_numpy_framework(tmp_path):
    path = tmp_path / "n.safetensors"
    st.save_file({"a": torch.arange(4, dtype=torch.float32)}, str(path))
    arr = st.load_file(str(path), framework="np")["a"]
    assert isinstance(arr, np.ndarray) and arr.tolist() == [0, 1, 2, 3]


def test_official_package_compat(tmp_path):
    official = pytest.importorskip("safetensors.torch")
    data = {k: v for k, v in _sample().items()}
    ours = tmp_path / "ours.safetensors"
    st.save_file(data, str(ours))
    loaded = official.load_file(str(ours))
    for k, v in data.items():
        assert torch.equal(loaded[k], v), k
    theirs = tmp_path / "theirs.safetensors"
    official.save_file(data, str(theirs), metadata={"a": "b"})
    back = st.load_file(str(theirs))
    for k, v in data.items():
        assert torch.equal(back[k], v), k
    assert st.load_metadata(str(theirs)) == {"a": "b"}


def _write_raw(path, header: dict, payload: bytes):
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + payload)


@pytest.mark.parametrize("header,payload", [
    ({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 12]}}, b"\0" * 12),   # tamanho não bate
    ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
      "b": {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]}}, b"\0" * 6),     # sobreposição
    ({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 8]}}, b"\0" * 4),     # passa do fim
    ({"a": {"dtype": "XYZ", "shape": [1], "data_offsets": [0, 4]}}, b"\0" * 4),     # tipo desconhecido
])
def test_rejects_corrupt_files(tmp_path, header, payload):
    path = tmp_path / "bad.safetensors"
    _write_raw(str(path), header, payload)
    with pytest.raises(st.SafeTensorsError):
        st.load_file(str(path))


def test_rejects_huge_header(tmp_path):
    path = tmp_path / "huge.safetensors"
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", 1 << 40) + b"{}")
    with pytest.raises(st.SafeTensorsError):
        st.read_header(str(path))
