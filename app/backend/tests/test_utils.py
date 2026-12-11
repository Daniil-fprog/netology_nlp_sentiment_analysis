"""Tests for shared backend utilities."""

from types import SimpleNamespace

import pytest

from app.utils import (
    clean_text,
    get_positive_class,
    get_torch_device,
    remove_file_if_exists,
)


class FakeTorch:
    def __init__(self, *, cuda_available: bool, mps_available: bool):
        self.cuda = SimpleNamespace(is_available=lambda: cuda_available)
        self.backends = SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: mps_available)
        )

    @staticmethod
    def device(name: str) -> str:
        return name


def test_cuda_has_highest_priority():
    torch = FakeTorch(cuda_available=True, mps_available=True)
    assert get_torch_device(torch) == "cuda"


def test_mps_is_used_when_cuda_is_unavailable():
    torch = FakeTorch(cuda_available=False, mps_available=True)
    assert get_torch_device(torch) == "mps"


def test_cpu_is_used_as_fallback():
    torch = FakeTorch(cuda_available=False, mps_available=False)
    assert get_torch_device(torch) == "cpu"


def test_remove_file_if_exists(tmp_path):
    temporary_file = tmp_path / "audio.ogg"
    temporary_file.write_bytes(b"audio")

    remove_file_if_exists(temporary_file)
    remove_file_if_exists(temporary_file)
    remove_file_if_exists(None)

    assert not temporary_file.exists()


def test_clean_text_normalizes_training_input():
    text = "Hello &amp; GREAT!!! @user https://example.com Café"
    assert clean_text(text) == "hello great caf"


@pytest.mark.parametrize(
    ("classes", "expected"),
    [
        ([0, 1], 1),
        ([0, 4], 4),
        (["negative", "positive"], "positive"),
        (["negative", "custom-positive"], "custom-positive"),
    ],
)
def test_get_positive_class(classes, expected):
    assert get_positive_class(classes) == expected


def test_get_positive_class_rejects_non_binary_classes():
    with pytest.raises(RuntimeError, match="два класса"):
        get_positive_class([0, 2, 3])
