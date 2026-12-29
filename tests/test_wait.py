"""Waiting for the graphics card and for mains power."""
from scripts import wait_for_gpu


def test_waits_until_the_card_has_been_free_for_a_while(monkeypatch, capsys):
    busy = iter([True, False, True, False, False, False])
    monkeypatch.setattr(wait_for_gpu, "others_busy", lambda: next(busy))
    monkeypatch.setattr(wait_for_gpu, "plugged_in", lambda: True)
    monkeypatch.setattr(wait_for_gpu.time, "sleep", lambda _: None)
    wait_for_gpu.main()
    assert next(busy, "all used") == "all used"
    assert "graphics card in use" in capsys.readouterr().out
