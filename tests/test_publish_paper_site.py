from datetime import datetime
import json

from scripts.paper_dashboard import LOCAL


def test_publisher_extracts_only_finished_daily_counts_without_provider_or_stock_rows(tmp_path):
    from scripts.publish_paper_site import settled_results
    day = '2026-12-03'
    (tmp_path/f'daily-opening-{day}.json').write_text(json.dumps(dict(
        official_bars_complete=True,state='settled',correct=42,known=50,answered=50,by_ticker={'2330':'PRIVATE'})))
    (tmp_path/f'daily_evaluation_{day}.json').write_text(json.dumps(dict(
        publication_on_time=False,directions=[['2330',1,False]],
        horizons={'60':dict(correct=0,unknown=0,missing=0),'300':dict(correct=0,unknown=2,missing=0)})))
    dates = dict(opening_dates=[day,'2026-12-04'],intraday_dates=[day,'2026-12-04'])
    data = settled_results(tmp_path,tmp_path,dates,datetime(2026,12,4,18,30,tzinfo=LOCAL))
    assert data == [
        dict(date=day,target='opening',state='settled',expected=50,correct=42,known=50,answered=50),
        dict(date=day,target='60',state='late',expected=50,correct=0,known=50,answered=0),
        dict(date=day,target='300',state='late',expected=50,correct=0,known=48,answered=0)]
    assert 'PRIVATE' not in json.dumps(data)
