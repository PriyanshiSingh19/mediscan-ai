from app.triage import Priority, triage


def scores(**kw):
    base = {p: 0.1 for p in ["Atelectasis", "Cardiomegaly", "Pneumothorax", "Pneumonia", "Nodule", "Edema"]}
    base.update(kw)
    return base


def test_nothing_flagged_is_low():
    d = triage(scores())
    assert d.priority is Priority.LOW
    assert d.flagged == []


def test_flag_at_exact_operating_point():
    assert triage(scores(Nodule=0.5)).priority is Priority.MEDIUM


def test_non_time_sensitive_finding_is_medium_even_if_confident():
    d = triage(scores(Cardiomegaly=0.95))
    assert d.priority is Priority.MEDIUM
    assert d.flagged == ["Cardiomegaly"]


def test_time_sensitive_but_borderline_is_medium():
    assert triage(scores(Pneumothorax=0.55)).priority is Priority.MEDIUM


def test_time_sensitive_and_confident_is_high():
    d = triage(scores(Pneumothorax=0.8, Nodule=0.6))
    assert d.priority is Priority.HIGH
    assert "Pneumothorax" in d.reason


def test_flagged_sorted_by_score():
    d = triage(scores(Nodule=0.6, Atelectasis=0.9, Edema=0.55))
    assert d.flagged == ["Atelectasis", "Nodule", "Edema"]
