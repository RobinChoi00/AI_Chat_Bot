"""Shadow second opinion on Sales turns the rules routed toward a person."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import sales_route_check as check
from script.quality_v4_product import SalesLog
from script.simulate_chatbot_quality import offline_api


def _reply(intent, handoff=False):
    return SimpleNamespace(intent=intent, handoff=handoff)


def test_only_typed_turns_routed_toward_a_person_are_checked(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    monkeypatch.delenv('SALES_ROUTE_CHECK', raising=False)
    assert check.should_check(_reply('warranty_redirect'), 'my chair is not working')
    assert check.should_check(_reply('eta_shipping', handoff=True), 'where is my chair')
    assert not check.should_check(_reply('specs'), 'how many airbags')
    assert not check.should_check(_reply('eta_shipping'), 'how long is delivery')
    assert not check.should_check(_reply('warranty_redirect'), '')


def test_check_is_off_without_a_key_or_when_disabled(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    assert not check.should_check(_reply('warranty_redirect'), 'my chair is not working')
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    monkeypatch.setenv('SALES_ROUTE_CHECK', 'off')
    assert not check.should_check(_reply('warranty_redirect'), 'my chair is not working')


def test_labels_for_the_same_team_agree():
    assert check.same_route('warranty_redirect', 'parts_technician')
    assert check.same_route('cancel_refund', 'order_change')
    assert not check.same_route('warranty_redirect', 'contact')
    assert not check.same_route('human', 'specs')


@pytest.fixture
def client(monkeypatch):
    with offline_api() as api:
        # offline_api removes API keys; the check only needs to see one.
        monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
        monkeypatch.setenv('SALES_AI_ANSWERS', '0')
        monkeypatch.delenv('SALES_ROUTE_CHECK', raising=False)
        yield api
        assert not api.attempted_external_delivery


def _rows():
    with check.warranty_db_session() as db:
        return [(row.routed_intent, row.model_label, row.agrees, row.failed, row.user_message_id)
                for row in db.query(check.SalesRouteCheck).order_by(check.SalesRouteCheck.id)]


def test_warranty_offer_is_checked_after_the_reply_without_changing_it(client, monkeypatch):
    seen = []

    def model(message, previous_reply=''):
        seen.append((message, previous_reply))
        return ('contact', 'high')

    monkeypatch.setattr(check, 'ask_model', model)
    log = SalesLog(client, 'route-check-offer')
    assert log.setup_ok
    log.say('What is your phone number?')
    reply = log.say('my chair is not working')
    assert reply['intent'] == 'warranty_redirect'
    assert 'route_check' not in ' '.join(reply['tools_used'])
    assert seen[-1][0] == 'my chair is not working'
    assert 'ext. 2' in seen[-1][1]
    (row,) = _rows()
    assert row[:4] == ('warranty_redirect', 'contact', False, False)
    from sales_models import SalesMessage
    with check.warranty_db_session() as db:
        assert db.get(SalesMessage, row[4]).content == 'my chair is not working'

    summary = check.summarize(days=1)
    assert summary['checked'] == 1 and summary['disagreed_high_confidence'] == 1
    assert summary['disagreement_pairs'] == {'warranty_redirect -> contact': 1}
    (latest,) = summary['recent_disagreements']
    assert latest['customer_message'] == 'my chair is not working'
    assert latest['session_record_id']


def test_shopping_turns_are_not_checked(client, monkeypatch):
    monkeypatch.setattr(check, 'ask_model', lambda *a, **k: pytest.fail('shopping turn was checked'))
    log = SalesLog(client, 'route-check-shopping')
    log.say('How many airbags does the OS-Pro Maestro have?')
    assert _rows() == []


def test_a_failed_check_is_recorded_and_never_breaks_the_chat(client, monkeypatch):
    monkeypatch.setattr(check, 'ask_model', lambda *a, **k: None)
    log = SalesLog(client, 'route-check-failed')
    assert log.say('my chair is not working')['intent'] == 'warranty_redirect'
    monkeypatch.setattr(check, 'ask_model', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('boom')))
    assert log.say('the remote is broken too')['intent'] == 'warranty_redirect'
    assert [row[3] for row in _rows()] == [True]


def test_route_check_rows_follow_sales_retention(tmp_path, monkeypatch):
    from privacy_retention import purge_chat_records

    monkeypatch.setenv('PRIVACY_RETENTION_LEGAL_HOLD', 'off')
    path = tmp_path / 'records.db'
    old = '2020-01-01 12:00:00'
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE sales_sessions (id INTEGER PRIMARY KEY, session_id TEXT, status TEXT, created_at TEXT, updated_at TEXT);
            CREATE TABLE sales_messages (id INTEGER PRIMARY KEY, session_id TEXT, created_at TEXT);
            CREATE TABLE sales_route_checks (id INTEGER PRIMARY KEY, session_id TEXT, created_at TEXT);
        """)
        db.execute("INSERT INTO sales_sessions VALUES (1, 'old-sale', 'closed', ?, ?)", (old, old))
        db.execute("INSERT INTO sales_messages VALUES (1, 'old-sale', ?)", (old,))
        db.execute("INSERT INTO sales_route_checks VALUES (1, 'old-sale', ?)", (old,))
    result = purge_chat_records(db_path=path, upload_root=tmp_path, now=datetime(2026, 10, 26, tzinfo=timezone.utc), apply=True)
    assert result['ok'] and result['applied']
    with sqlite3.connect(path) as db:
        assert db.execute('SELECT COUNT(*) FROM sales_route_checks').fetchone()[0] == 0


def test_admin_summary_requires_the_admin_key(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import sales_metrics

    monkeypatch.setattr(sales_metrics, '_ADMIN_API_KEY', 'admin-test-key')
    monkeypatch.setattr(check, 'summarize', lambda **kwargs: {'checked': 0, **kwargs})
    app = FastAPI()
    app.include_router(sales_metrics.router)
    api = TestClient(app)
    assert api.get('/admin/sales/route-checks').status_code in {401, 403}
    response = api.get('/admin/sales/route-checks?days=7', headers={'X-Admin-Key': 'admin-test-key'})
    assert response.status_code == 200
    assert response.json() == {'checked': 0, 'days': 7, 'limit': 50}
