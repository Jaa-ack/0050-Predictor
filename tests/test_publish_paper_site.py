from datetime import datetime
from io import BytesIO
import json
from urllib.error import HTTPError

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


def test_strategy_publisher_identifies_the_authenticated_client(monkeypatch):
    from scripts import publish_paper_site

    class Site:
        def open(self, request, timeout):
            if request.get_header('User-agent') != 'TWQuant-Paper-Publisher/3':
                raise HTTPError(request.full_url, 403, 'Unrecognized client', {}, None)
            assert request.get_header('Oai-sites-authorization') == 'Bearer test-credential'
            if request.get_method() == 'GET':
                assert request.full_url.endswith('/api/results?strategies=all')
                return BytesIO(b'{"results":[]}')
            assert request.full_url.endswith('/api/strategy-settlements')
            assert json.loads(request.data) == {'version': 3, 'results': [row]}
            return BytesIO(b'{"accepted":1}')

    row = dict(strategy='v1', date='2026-12-04', target='1', target_date='2026-12-07',
               matured=False, state='pending', expected=50, answered=50, known=0, correct=0,
               predicted_up=50, changed_calls=None, night_input=None)
    monkeypatch.setattr(publish_paper_site, 'build_opener', lambda _: Site())
    assert publish_paper_site.publish([row], 'test-key', service_token='test-credential', version=3) == 1
