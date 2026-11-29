from datetime import date

from twquant.opening_capture import CUTOFF, session_us


def test_order_book_follows_eligible_trial_and_uses_the_lower_price_tick_at_band_boundary():
    from scripts.research_opening_book import forecast
    day = date(2026,11,27)
    due = session_us(day,CUTOFF)
    def case(price,ref,received=due-1,book=0.5):
        row = dict(trial_price=price,trial_gap=price/ref-1,trial_exchange_us=due-10,
                   trial_received_us=received,book_imbalance=book)
        return forecast(day,row,official=99.9,official_timely=False)
    prediction = case(100,100)
    assert not prediction['direct'] and prediction['book_at_tie'] and prediction['book_within_tick']
    assert prediction['official_reconstructed'] and not prediction['official_received']
    assert case(99.9,100)['book_within_tick']
    assert not case(99.8,100)['book_within_tick']
    assert not case(100,100,received=due)['book_at_tie']
    assert not case(100,100,book=None)['book_at_tie']
    assert forecast(day,None,official=99,official_timely=True)['direct'] is None


def test_only_predeadline_official_close_can_replace_quote_and_missing_sessions_stay_in_grid():
    from scripts.research_opening_book import score
    from twquant.universe import TRAINING_TICKERS
    from datetime import datetime, timedelta
    from twquant.opening_capture import TZ
    days = [date(2026,11,d) for d in (23,24,25,26)]
    symbols = [*TRAINING_TICKERS,'2002']
    observed, refs, receipts = {}, {}, {}
    bars = {d:{s:(101.,99.) for s in symbols} for d in days}
    for i, day in enumerate(days[1:3]):
        due = session_us(day,CUTOFF)
        received = datetime.combine(day,CUTOFF,TZ) - timedelta(microseconds=i)
        receipts[days[i]] = dict(received_at=received.isoformat())
        observed[str(day)] = [dict(ticker=s,trial_exchange_us=due-2,trial_received_us=due-1,
                                   trial_price=100.,trial_gap=0.,book_imbalance=0.5) for s in symbols]
        refs[str(day)] = {s:dict(close=100.,received_us=due-10) for s in symbols}
    mature = {str(d):{s:False for s in TRAINING_TICKERS} for d in days[1:-1]}
    result = score(days,symbols,observed,dict(calibration_labels=mature,held_out=str(days[-1])),bars,receipts,refs)
    assert result['selected'] == 'direct'
    assert result['reference_checked'] == result['reference_mismatches'] == 22
    assert result['timed_official_comparisons'] == 11
    assert result['full']['official_received']['correct'] == 11
    assert result['full']['official_reconstructed']['correct'] == 22
    assert result['full']['direct']['expected'] == 33 and result['holdout']['direct']['answered'] == 0
    assert result['bands']['missing_trial']['errors'] == 11


def test_previous_close_extraction_reads_only_same_day_predecision_websocket_quotes(tmp_path):
    import sqlite3
    from datetime import timedelta
    from scripts.research_opening_book import read_references
    day = date(2026,11,27)
    cutoff = session_us(day,CUTOFF)
    with sqlite3.connect(tmp_path/f'{day}.sqlite') as db:
        db.execute('CREATE TABLE quotes(symbol,source,previous_close,received_us)')
        db.executemany('INSERT INTO quotes VALUES (?,?,?,?)',[
            ('2330','websocket',100,cutoff-1),('2330','websocket',90,cutoff),
            ('2330','rest',80,cutoff-1),('2454','websocket',1,session_us(day-timedelta(days=1),CUTOFF))])
    refs = read_references(tmp_path,[day],['2330','2454'])
    assert refs == {str(day):{'2330':{'close':100,'received_us':cutoff-1}}}
