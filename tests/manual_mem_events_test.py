#!/usr/bin/env python
"""
Manual testing script for MEM events instrumentation.

Run with: python tests/manual_mem_events_test.py

This script tests 3 realistic trading scenarios:
1. Winning trade with TP exit
2. Losing trade with SL exit
3. Multiple symbols and sides
"""
import sys
sys.path.insert(0, '.')

from unittest.mock import patch, MagicMock
from datetime import datetime, timezone
from ledgers.confidence.live_scorer import LiveMEMScorer
from exit_engine_loop import ExitOrderItem, ExitOrderThread


def test_scenario_1_winning_trade():
    """Scenario 1: Winning trade with TP exit."""
    print("\n" + "="*70)
    print("SCENARIO 1: Winning Trade with TP Exit")
    print("="*70)
    
    scorer = LiveMEMScorer(combo_table={})
    
    mock_exit_engine = MagicMock()
    exit_thread = ExitOrderThread(
        order_queue=MagicMock(),
        exit_engine=mock_exit_engine,
        execute_fn=MagicMock(return_value=True),
        retry_manager=None,
        price_snapshot=None,
    )
    
    # Capture both events
    with patch('ledgers.confidence.live_scorer.capture_event') as mock_scorer_capture:
        with patch('exit_engine_loop.capture_event') as mock_exit_capture:
            # STEP 1: Entry signal (mem_prediction event)
            print("\n[STEP 1] Entry signal generates mem_prediction event")
            with patch.object(scorer, '_lookup_combo',
                            return_value=("MES|BUY|DaysRange_v4|RTH", 0.78, {"win_rate": 0.55})):
                result = scorer.score_trade(
                    symbol="MES",
                    side="BUY",
                    entry_price=4720.50,
                    strategy_name="DaysRange_v4"
                )
            
            if mock_scorer_capture.called:
                event_name = mock_scorer_capture.call_args[0][0]
                props = mock_scorer_capture.call_args[0][1]
                print(f"  Event: {event_name}")
                print(f"  Symbol: {props['symbol']}")
                print(f"  Side: {props['side']}")
                print(f"  Confidence: {props['confidence_level']} (ensemble={result.ensemble:.2f})")
                print(f"  [SUCCESS] mem_prediction event captured")
            else:
                print(f"  [FAILED] mem_prediction event NOT captured")
                return False
            
            # STEP 2: Exit with profit (mem_outcome event)
            print("\n[STEP 2] Exit fills with profit, generates mem_outcome event")
            exit_thread.exit_engine.get_position.return_value = MagicMock(
                entry_price=4720.50,
                entry_time=datetime.now(timezone.utc),
                side="BUY",
                strategy_name="DaysRange_v4",
            )
            
            item = ExitOrderItem(
                position_id="scenario-1",
                symbol="MES",
                side="SELL",
                contracts=1,
                exit_price=4725.75,
                exit_reason="TP",
                queued_at=0,
            )
            
            exit_thread._store_trade_outcome_in_memory(item)
            
            if mock_exit_capture.called:
                event_name = mock_exit_capture.call_args[0][0]
                props = mock_exit_capture.call_args[0][1]
                print(f"  Event: {event_name}")
                print(f"  Outcome: {props['outcome']}")
                print(f"  P&L: ${props['pnl_dollars']:.2f} ({props['pnl_ticks']} ticks)")
                print(f"  Confidence: {props['confidence_level']}")
                print(f"  Exit reason: {props['exit_reason']}")
                print(f"  [SUCCESS] mem_outcome event captured")
            else:
                print(f"  [FAILED] mem_outcome event NOT captured")
                return False
    
    return True


def test_scenario_2_losing_trade():
    """Scenario 2: Losing trade with SL exit."""
    print("\n" + "="*70)
    print("SCENARIO 2: Losing Trade with SL Exit (Stopped Out)")
    print("="*70)
    
    scorer = LiveMEMScorer(combo_table={})
    
    mock_exit_engine = MagicMock()
    exit_thread = ExitOrderThread(
        order_queue=MagicMock(),
        exit_engine=mock_exit_engine,
        execute_fn=MagicMock(return_value=True),
        retry_manager=None,
        price_snapshot=None,
    )
    
    with patch('ledgers.confidence.live_scorer.capture_event') as mock_scorer_capture:
        with patch('exit_engine_loop.capture_event') as mock_exit_capture:
            # STEP 1: Entry signal (medium confidence)
            print("\n[STEP 1] Entry signal with medium confidence")
            with patch.object(scorer, '_lookup_combo',
                            return_value=("MNQ|SELL|TrendFollow|RTH", 0.62, {"win_rate": 0.48})):
                result = scorer.score_trade(
                    symbol="MNQ",
                    side="SELL",
                    entry_price=19800.00,
                    strategy_name="TrendFollow"
                )
            
            if mock_scorer_capture.called:
                props = mock_scorer_capture.call_args[0][1]
                print(f"  Symbol: {props['symbol']}")
                print(f"  Confidence: {props['confidence_level']} (ensemble={result.ensemble:.2f})")
                print(f"  [SUCCESS] mem_prediction event captured")
            else:
                print(f"  [FAILED] mem_prediction event NOT captured")
                return False
            
            # STEP 2: Exit with loss (stopped out)
            print("\n[STEP 2] Stopped out with loss")
            exit_thread.exit_engine.get_position.return_value = MagicMock(
                entry_price=19800.00,
                entry_time=datetime.now(timezone.utc),
                side="SELL",
                strategy_name="TrendFollow",
            )
            
            item = ExitOrderItem(
                position_id="scenario-2",
                symbol="MNQ",
                side="BUY",
                contracts=1,
                exit_price=19810.00,
                exit_reason="SL",
                queued_at=0,
            )
            
            exit_thread._store_trade_outcome_in_memory(item)
            
            if mock_exit_capture.called:
                props = mock_exit_capture.call_args[0][1]
                print(f"  Outcome: {props['outcome']}")
                print(f"  P&L: ${props['pnl_dollars']:.2f} ({props['pnl_ticks']} ticks)")
                print(f"  Confidence: {props['confidence_level']} (L1 for SL)")
                print(f"  [SUCCESS] mem_outcome event captured with LOSS")
            else:
                print(f"  [FAILED] mem_outcome event NOT captured")
                return False
    
    return True


def test_scenario_3_multiple_symbols():
    """Scenario 3: Multiple trades across different symbols."""
    print("\n" + "="*70)
    print("SCENARIO 3: Multiple Symbols and Sides")
    print("="*70)
    
    scorer = LiveMEMScorer(combo_table={})
    
    mock_exit_engine = MagicMock()
    exit_thread = ExitOrderThread(
        order_queue=MagicMock(),
        exit_engine=mock_exit_engine,
        execute_fn=MagicMock(return_value=True),
        retry_manager=None,
        price_snapshot=None,
    )
    
    trades = [
        {
            "symbol": "MGC",
            "side": "BUY",
            "entry_price": 3800.00,
            "exit_price": 3802.50,
            "exit_reason": "TP",
            "confidence": 0.75,
        },
        {
            "symbol": "MCL",
            "side": "SELL",
            "entry_price": 85.50,
            "exit_price": 85.45,
            "exit_reason": "TP",
            "confidence": 0.72,
        },
        {
            "symbol": "M2K",
            "side": "BUY",
            "entry_price": 22100.00,
            "exit_price": 22090.00,
            "exit_reason": "SL",
            "confidence": 0.58,
        },
    ]
    
    success_count = 0
    for i, trade in enumerate(trades, 1):
        print(f"\n[TRADE {i}] {trade['symbol']} {trade['side']}")
        
        with patch('ledgers.confidence.live_scorer.capture_event') as mock_scorer_capture:
            with patch('exit_engine_loop.capture_event') as mock_exit_capture:
                # Entry
                with patch.object(scorer, '_lookup_combo',
                                return_value=(f"{trade['symbol']}|{trade['side']}|MultiSymbol|RTH",
                                            trade['confidence'], {})):
                    scorer.score_trade(
                        symbol=trade['symbol'],
                        side=trade['side'],
                        entry_price=trade['entry_price'],
                        strategy_name="MultiSymbol"
                    )
                
                if not mock_scorer_capture.called:
                    print(f"  [FAILED] mem_prediction not captured")
                    continue
                
                # Exit
                exit_thread.exit_engine.get_position.return_value = MagicMock(
                    entry_price=trade['entry_price'],
                    entry_time=datetime.now(timezone.utc),
                    side=trade['side'],
                    strategy_name="MultiSymbol",
                )
                
                item = ExitOrderItem(
                    position_id=f"scenario-3-{trade['symbol']}",
                    symbol=trade['symbol'],
                    side="SELL" if trade['side'] == "BUY" else "BUY",
                    contracts=1,
                    exit_price=trade['exit_price'],
                    exit_reason=trade['exit_reason'],
                    queued_at=0,
                )
                
                exit_thread._store_trade_outcome_in_memory(item)
                
                if mock_exit_capture.called:
                    outcome_props = mock_exit_capture.call_args[0][1]
                    print(f"  Entry confidence: {mock_scorer_capture.call_args[0][1]['confidence_level']}")
                    print(f"  Exit outcome: {outcome_props['outcome']}")
                    print(f"  [SUCCESS] {trade['symbol']} trade complete")
                    success_count += 1
                else:
                    print(f"  [FAILED] mem_outcome not captured")
    
    return success_count == len(trades)


def main():
    """Run all manual test scenarios."""
    print("\n" + "#"*70)
    print("# MEM Events Instrumentation - Manual Test Suite")
    print("#"*70)
    
    results = []
    
    try:
        results.append(("Scenario 1: Winning Trade", test_scenario_1_winning_trade()))
        results.append(("Scenario 2: Losing Trade", test_scenario_2_losing_trade()))
        results.append(("Scenario 3: Multiple Symbols", test_scenario_3_multiple_symbols()))
    except Exception as e:
        print(f"\n[ERROR] Exception during testing: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    for name, passed in results:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{status} {name}")
    
    all_passed = all(passed for _, passed in results)
    print("\n" + "="*70)
    if all_passed:
        print("ALL MANUAL TESTS PASSED")
        print("="*70)
        return 0
    else:
        print("SOME TESTS FAILED")
        print("="*70)
        return 1


if __name__ == "__main__":
    sys.exit(main())
