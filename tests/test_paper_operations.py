def test_units_use_only_declared_dates_and_keep_website_on_private_runner():
    from scripts.prepare_paper_operations import build_units
    units = build_units(['2026-12-03','2026-12-04'],['2026-12-03'],'a'*64)
    issue = units['twquant-paper-early-delivery.timer']
    assert 'OnCalendar=2026-12-03 08:58:10 Asia/Taipei' in issue
    assert 'OnCalendar=2026-12-04 08:58:10 Asia/Taipei' in issue
    assert 'Persistent=false' in issue
    assert '2026-12-04' not in units['twquant-paper-trade-capture.timer']
    assert '--port 8710' in units['twquant-paper-web.service']
    assert all('twquant-pilot-forecast.timer' not in body for body in units.values())


def test_showcase_publisher_retries_after_settlement_on_committed_sessions():
    from scripts.prepare_paper_operations import build_showcase_units
    units = build_showcase_units(['2026-12-03', '2026-12-04'])
    timer = units['twquant-paper-site-publish.timer']
    service = units['twquant-paper-site-publish.service']
    assert timer.count('OnCalendar=') == 6
    assert 'OnCalendar=2026-12-03 18:25:00 Asia/Taipei' in timer
    assert 'OnCalendar=2026-12-04 20:30:00 Asia/Taipei' in timer
    assert 'Persistent=true' in timer
    assert '-m scripts.publish_paper_site' in service
    assert 'EnvironmentFile=/opt/twquant-paper-202612/site-publisher.env' in service
    assert 'ReadWritePaths=' not in service
