from types import SimpleNamespace

from app.db import ScanStore


def fake(priority="LOW", top="Nodule", score=0.3, flagged=(), latency=1000.0):
    findings = [SimpleNamespace(pathology=top, score=score, flagged=bool(flagged))]
    findings += [SimpleNamespace(pathology=p, score=0.6, flagged=True) for p in flagged if p != top]
    return SimpleNamespace(
        sha256="ab" * 32,
        priority=priority,
        reason="r",
        findings=findings,
        ood_score=40.0,
        timings_ms={"total": latency},
    )


def test_add_get_delete(tmp_path):
    s = ScanStore(tmp_path / "x.db")
    row = s.add(filename="a.png", analysis=fake())
    assert s.get(row["id"])["filename"] == "a.png"
    assert s.delete(row["id"]) is True
    assert s.get(row["id"]) is None
    assert s.delete(row["id"]) is False


def test_list_filters_and_paginates(tmp_path):
    s = ScanStore(tmp_path / "x.db")
    for i in range(5):
        s.add(filename=f"{i}.png", analysis=fake(priority="HIGH" if i % 2 else "LOW"))
    items, total = s.list(limit=2)
    assert total == 5 and len(items) == 2
    high, total_high = s.list(priority="HIGH")
    assert total_high == 2 and all(r["priority"] == "HIGH" for r in high)


def test_stats(tmp_path):
    s = ScanStore(tmp_path / "x.db")
    s.add(filename="a", analysis=fake(priority="MEDIUM", flagged=("Nodule", "Mass"), latency=900))
    s.add(filename="b", analysis=fake(priority="LOW", latency=1100))
    st = s.stats()
    assert st["total_scans"] == 2
    assert st["by_priority"] == {"HIGH": 0, "MEDIUM": 1, "LOW": 1}
    assert st["latency_ms"]["p50"] in (900, 1100)
    assert st["top_flagged_findings"]["Mass"] == 1


def test_filename_is_truncated(tmp_path):
    s = ScanStore(tmp_path / "x.db")
    row = s.add(filename="x" * 500, analysis=fake())
    assert len(row["filename"]) == 200
