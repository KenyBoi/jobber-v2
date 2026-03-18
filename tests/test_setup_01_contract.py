from setup_01_contract import Setup01Contract, Setup01SignalState


def test_setup_01_rejects_when_any_core_signal_is_missing():
    contract = Setup01Contract()
    state = Setup01SignalState(
        midband=True,
        trigger=True,
        structure=False,
        volume=True,
        finesse=True,
    )

    result = contract.evaluate(state)

    assert result.qualified is False
    assert result.status == "REJECTED"
    assert result.reason == "missing_core_signals"
    assert result.missing_core_signals == ("structure",)
    assert result.core_signal_count == 3


def test_setup_01_qualifies_with_all_core_signals_when_finesse_is_optional():
    contract = Setup01Contract(require_finesse=False)
    state = Setup01SignalState(
        midband=True,
        trigger=True,
        structure=True,
        volume=True,
        finesse=None,
    )

    result = contract.evaluate(state)

    assert result.qualified is True
    assert result.status == "QUALIFIED"
    assert result.reason == "qualified_core_stack"
    assert result.missing_core_signals == ()
    assert result.core_signal_count == 4


def test_setup_01_requires_finesse_only_when_enabled():
    contract = Setup01Contract(require_finesse=True)
    state = Setup01SignalState(
        midband=True,
        trigger=True,
        structure=True,
        volume=True,
        finesse=False,
    )

    result = contract.evaluate(state)

    assert result.qualified is False
    assert result.status == "REJECTED"
    assert result.reason == "finesse_required"
    assert result.missing_core_signals == ()
    assert result.core_signal_count == 4
