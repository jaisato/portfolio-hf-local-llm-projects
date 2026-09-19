from scripts.check_egress import can_connect


def test_can_connect_false_when_socket_fails(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise OSError("blocked")

    monkeypatch.setattr("socket.create_connection", fail)
    assert can_connect("1.1.1.1", 443) is False
