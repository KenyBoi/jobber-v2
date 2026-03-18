from __future__ import annotations

from pathlib import Path

from brokers.rithmic.market_data import (
    build_front_month_contract_request,
    build_subscribe_requests,
    decode_front_month_contract_frame,
    decode_market_data_frame,
    inspect_market_data_readiness,
)
from brokers.rithmic.proto.best_bid_offer_pb2 import BestBidOffer
from brokers.rithmic.proto.last_trade_pb2 import LastTrade
from brokers.rithmic.proto.request_front_month_contract_pb2 import RequestFrontMonthContract
from brokers.rithmic.proto.request_market_data_update_pb2 import RequestMarketDataUpdate
from brokers.rithmic.proto.response_front_month_contract_pb2 import ResponseFrontMonthContract
from brokers.rithmic.proto.response_market_data_update_pb2 import ResponseMarketDataUpdate


def test_rithmic_market_data_readiness_is_true() -> None:
    readiness = inspect_market_data_readiness()
    assert readiness.provider_module_present is True
    assert readiness.missing_proto_modules == []
    assert readiness.ready is True


def test_build_subscribe_requests_for_nq() -> None:
    requests = build_subscribe_requests("NQ")

    assert len(requests) == 2
    assert all(isinstance(request, RequestMarketDataUpdate) for request in requests)
    assert [request.template_id for request in requests] == [100, 100]
    assert [request.exchange for request in requests] == ["CME", "CME"]
    assert all(request.symbol.startswith("NQ") for request in requests)
    assert [request.request for request in requests] == [
        RequestMarketDataUpdate.SUBSCRIBE,
        RequestMarketDataUpdate.SUBSCRIBE,
    ]
    assert [request.update_bits for request in requests] == [
        RequestMarketDataUpdate.LAST_TRADE,
        RequestMarketDataUpdate.BBO,
    ]


def test_build_front_month_contract_request_for_nq() -> None:
    request = build_front_month_contract_request("NQ")

    assert isinstance(request, RequestFrontMonthContract)
    assert request.template_id == 113
    assert request.symbol == "NQ"
    assert request.exchange == "CME"
    assert request.need_updates is False


def test_decode_trade_frame_to_canonical_trade() -> None:
    trade = LastTrade()
    trade.template_id = 150
    trade.symbol = "NQ"
    trade.exchange = "CME"
    trade.trade_price = 20123.25
    trade.trade_size = 4
    trade.presence_bits = LastTrade.LAST_TRADE
    trade.source_ssboe = 1_710_000_000
    trade.source_usecs = 123_456

    decoded = decode_market_data_frame(trade.SerializeToString())

    assert decoded is not None
    assert decoded.trade is not None
    assert decoded.trade.symbol == "NQ"
    assert decoded.trade.exchange == "CME"
    assert decoded.trade.trade_price == 20123.25
    assert decoded.trade.trade_size == 4
    assert decoded.trade.timestamp_utc.endswith("+00:00")


def test_decode_ack_frame_exposes_rp_code() -> None:
    ack = ResponseMarketDataUpdate()
    ack.template_id = 101
    ack.user_msg.append("subscribing")
    ack.rp_code.append("0")

    decoded = decode_market_data_frame(ack.SerializeToString())

    assert decoded is not None
    assert decoded.ack is True
    assert decoded.ack_rp_code == ("0",)
    assert decoded.ack_user_msg == ("subscribing",)


def test_decode_front_month_contract_frame() -> None:
    response = ResponseFrontMonthContract()
    response.template_id = 114
    response.user_msg.append("algotrendy-front-month-NQ")
    response.rp_code.append("0")
    response.symbol = "NQ"
    response.exchange = "CME"
    response.trading_symbol = "NQM26"
    response.trading_exchange = "CME"

    decoded = decode_front_month_contract_frame(response.SerializeToString())

    assert decoded is not None
    assert decoded.root_symbol == "NQ"
    assert decoded.trading_symbol == "NQM26"
    assert decoded.trading_exchange == "CME"


def test_decode_quote_frame_to_canonical_quote() -> None:
    quote = BestBidOffer()
    quote.template_id = 114
    quote.symbol = "ES"
    quote.exchange = "CME"
    quote.bid_price = 5200.25
    quote.ask_price = 5200.50
    quote.bid_size = 10
    quote.ask_size = 8
    quote.presence_bits = BestBidOffer.BID | BestBidOffer.ASK
    quote.ssboe = 1_710_000_000
    quote.usecs = 654_321

    decoded = decode_market_data_frame(quote.SerializeToString())

    assert decoded is not None
    assert decoded.quote is not None
    assert decoded.quote.symbol == "ES"
    assert decoded.quote.bid_price == 5200.25
    assert decoded.quote.ask_price == 5200.50
    assert decoded.quote.bid_size == 10
    assert decoded.quote.ask_size == 8
