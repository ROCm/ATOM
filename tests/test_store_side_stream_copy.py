import importlib


def test_side_stream_copy_flag(monkeypatch):
    import atom.kv_transfer.offload.kv_store.worker as W

    monkeypatch.delenv("ATOM_STORE_SIDE_STREAM_COPY", raising=False)
    W = importlib.reload(W)
    assert W.KVStoreOffloadConnector.STAGES_ON_FORWARD_STREAM is True
    monkeypatch.setenv("ATOM_STORE_SIDE_STREAM_COPY", "1")
    W = importlib.reload(W)
    assert W.KVStoreOffloadConnector.STAGES_ON_FORWARD_STREAM is False
    monkeypatch.delenv("ATOM_STORE_SIDE_STREAM_COPY")
    importlib.reload(W)
