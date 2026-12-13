from ledger import fee_for, settle


def test_tier_bounds_belong_to_the_higher_tier():
    # exactly 100.00 USD is the 250 bps tier, exactly 1,000.00 USD the 190 bps tier
    assert fee_for(10_000, "USD") == 250
    assert fee_for(100_000, "USD") == 1_900


def test_settle_batch():
    txs = [
        {"id": 1, "amount": 10_000, "currency": "USD"},
        {"id": 2, "amount": 9_999, "currency": "USD"},
        {"id": 3, "amount": 1_000_000, "currency": "USD"},
        {"id": 4, "amount": 2_500, "currency": "USD"},
    ]
    r = settle(txs)
    assert r["count"] == 4
    assert r["gross_usd"] == 1_022_499
    assert r["fees_usd"] == 250 + 290 + 12_000 + 72
    assert r["net_usd"] == r["gross_usd"] - r["fees_usd"]
