"""Unit tests for device selection and inference utilities."""

from bharattraffic.models.device import get_hardware_info, select_device


def test_device_selection() -> None:
    device = select_device("auto")
    assert device in {"cuda", "mps", "cpu"}
    assert select_device("cpu") == "cpu"


def test_hardware_info() -> None:
    info = get_hardware_info()
    assert "selected_device" in info
    assert "torch_version" in info
