"""Rescore sealed historical opening forecasts on a roster reconstructed from supplied index reviews."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re

import pandas as pd

from twquant import opening_gap as gap
from twquant.direction_audit import load_membership_snapshot
from twquant.source_store import SourceStore


def review(path):
    doc = json.loads(path.read_bytes())
    if (not re.fullmatch(r'https://taiwanindex\.com\.tw/news/\d+', doc['url'])
            or hashlib.sha256(doc['html'].encode()).hexdigest() != doc['sha256']):
        raise ValueError('Unexpected review source or fingerprint')
    text = ' '.join(html.unescape(re.sub('<[^>]+>', ' ', doc['html'])).split())
    (year, month, day), = set(re.findall(r'亦即自(\d{4})年(\d{1,2})月(\d{1,2})日（星期.）起生效', text))
    (adds, removes), = re.findall(r'臺灣50指數\s*成分股納入：([^。]+)。\s*成分股刪除：([^。]+)。', text)
    # A notice can also cover mid-cap and sector indices. Only the named Taiwan 50 block qualifies.
    def codes(field):
        values = re.findall(r'[（(](\d{4})[）)]', field)
        if (not values and field.strip() != '無') or len(set(values)) != len(values):
            raise ValueError('Ambiguous Taiwan 50 review constituents')
        return set(values)
    return pd.Timestamp(year=int(year),month=int(month),day=int(day)), codes(adds), codes(removes)


def grids(dates, anchor, reviews):
    current = set(anchor)
    pending = sorted(reviews, key=lambda change:change[0])
    if len({day for day,_,_ in pending}) != len(pending):
        raise ValueError('Ambiguous review date')
    result = {}
    for day in sorted(dates, reverse=True):
        while pending and day < pending[-1][0]:
            _, entered, left = pending.pop()
            if not entered <= current or current & left or len(entered) != len(left):
                raise ValueError('Review is inconsistent with the post-review universe')
            current = (current-entered) | left
        result[day] = set(current)
    return result


def fill_absent(grid, sealed_index, supplements):
    keys = ['date','ticker']
    columns = ['probability_up','control_overnight_sign']
    original = grid.set_index(keys)
    extra = supplements.set_index(keys)[columns]
    absent = original.index.difference(sealed_index)
    if (not extra.index.is_unique or extra.isna().any().any() or not extra.index.sort_values().equals(absent.sort_values())
            or not extra.apply(lambda p: p.between(0, 1)).all().all()):
        raise ValueError('Transfer replay must answer exactly the absent roster rows')
    original.loc[extra.index,columns] = extra
    return original.reset_index()


def run(predictions, members, reviews, store, prior, supplements=None):
    report = json.loads(predictions.with_name('report.json').read_text())
    if (report['evidence_kind'] != 'historical' or report['task'] != gap.TASK
            or gap._sha(predictions) != report['artifacts']['predictions.parquet']):
        raise ValueError('Expected sealed historical opening study')
    columns = ['ticker','date','phase','probability_up','actual_return','control_overnight_sign']
    frame = pd.read_parquet(predictions, columns=columns, filters=[('phase','=','final')])
    days = sorted(frame.date.unique())
    latest = load_membership_snapshot(members)
    if latest['constituent_count'] != 50 or max([days[-1],*[r[0] for r in reviews]]) > pd.Timestamp(latest['as_of']):
        raise ValueError('Expected an anchor membership on or after the last observation and supplied review')
    grid = grids(days, latest['tickers'], reviews)
    if prior >= days[0] or frame.duplicated(['date','ticker']).any():
        raise ValueError('Invalid prior session or forecast grid')
    prices = {}
    receipts = {}
    for item in store.manifests():
        if (item['provider'],item['dataset']) != ('finmind','TaiwanStockPrice'):
            continue
        batch = store.read(item['snapshot_id'])
        ticker = batch.metadata['symbol']
        bars = pd.DataFrame(batch.records)
        if ticker in receipts or not bars.stock_id.eq(ticker).all() or bars.date.duplicated().any():
            raise ValueError('Expected one distinct raw price series per issuer')
        receipts[ticker] = dict(sha256=item['sha256'],received_at=batch.retrieved_at)
        for r in bars.itertuples():
            if r.Trading_Volume > 0:
                prices[(pd.Timestamp(r.date),ticker)] = (r.open,r.close)
    source = frame.set_index(['date','ticker'])
    def score(rosters, additions=None):
        index = pd.MultiIndex.from_tuples([(d,s) for d in days for s in sorted(rosters[d])],names=['date','ticker'])
        data = source.reindex(index).reset_index()
        sealed_probabilities = data.probability_up.copy()
        if additions is not None:
            data = fill_absent(data, source.index, additions)
        preceding = dict(zip(days,[prior,*days[:-1]],strict=True))
        mismatches = 0
        for i,r in data.loc[data.ticker.isin(receipts)].iterrows():
            opening = prices.get((r.date,r.ticker),(None,None))[0]
            close = prices.get((preceding[r.date],r.ticker),(None,None))[1]
            value = opening/close-1 if opening and close else float('nan')
            if pd.notna(value) and pd.notna(r.actual_return):
                mismatches += int((value > 0) != (r.actual_return > 0))
            data.at[i,'actual_return'] = value
        baseline = data.control_overnight_sign
        universe = data.ticker.unique()
        result = dict(score=gap._metrics(data, universe), night=gap._metrics(data.assign(probability_up=baseline),universe),
                    paired_to_night=gap._paired_hits(data,baseline),
                    paired_to_not_up=gap._paired_hits(data,pd.Series(0.,index=data.index)),
                    label_direction_mismatches=mismatches,
                    missing_forecasts=data.loc[data.probability_up.isna()].groupby('ticker').size().to_dict(),
                    missing_by_date={str(d.date()):int(n) for d,n in
                                     data.loc[data.probability_up.isna()].groupby('date').size().items()})
        if additions is not None:
            new_labels = additions.set_index(['date','ticker']).actual_return.sort_index()
            labels = data.set_index(['date','ticker']).actual_return.reindex(new_labels.index)
            if not (new_labels.notna().equals(labels.notna()) and new_labels.gt(0).equals(labels.gt(0))):
                raise ValueError('Transfer labels disagree with the scoring source by stock and session')
            result['paired_to_original'] = gap._paired_hits(data,sealed_probabilities)
            result['by_ticker'] = {s: gap._metrics(rows,[s]) for s,rows in data.groupby('ticker')}
        return result
    result = dict(evidence_kind='historical_quarterly_review_reconstruction', timely_issued_sessions=0,
                prediction_sha256=gap._sha(predictions), anchor_sha256=latest['snapshot_sha256'], raw_receipts=receipts,
                sessions=len(days), dates_with_changed_roster=sum(s!=set(latest['tickers']) for s in grid.values()),
                fixed=score(dict.fromkeys(days,latest['tickers'])), reconstructed=score(grid))
    if supplements is not None:
        result['transfer_replay'] = score(grid,supplements)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('predictions','membership','prices'):
        parser.add_argument('--'+key, required=True,type=Path)
    parser.add_argument('--reviews',nargs='+',required=True,type=Path)
    parser.add_argument('--previous',required=True,type=pd.Timestamp)
    args = parser.parse_args()
    result = run(args.predictions,args.membership,[review(p) for p in args.reviews],SourceStore(args.prices),args.previous)
    result['reviews'] = [dict(url=d['url'],received_at=d['received_at'],sha256=d['sha256'])
                         for p in args.reviews for d in [json.loads(p.read_bytes())]]
    print(json.dumps(result,allow_nan=False,indent=2))


if __name__ == '__main__':
    main()
