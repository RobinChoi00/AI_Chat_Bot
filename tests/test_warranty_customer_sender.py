"""Customers see the warranty sender; staff notices keep the SMTP account."""

from __future__ import annotations

import pytest

import config
import warranty_email
import warranty_resume

WARRANTY_FROM = "Osaki & Titan Warranty <service@osakititan.com>"


@pytest.fixture
def outbox(monkeypatch):
    sent = []

    class FakeSMTP:
        def __init__(self, *_args, **_kwargs):
            pass

        def ehlo(self):
            return None

        def starttls(self, **_kwargs):
            return None

        def login(self, user, _password):
            assert user == "staff.person@example.test"  # login stays the SMTP account

        def send_message(self, msg):
            sent.append(msg)
            return {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    for module in (warranty_email, config):
        monkeypatch.setattr(module, "EMAIL_SENDER", "staff.person@example.test")
        monkeypatch.setattr(module, "EMAIL_PASSWORD", "secret")
    monkeypatch.setattr(warranty_email, "WARRANTY_TEAM_EMAIL", "team@example.test")
    monkeypatch.setattr(warranty_email.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setattr(warranty_resume.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setattr(config, "SMTP_PORT", 587)
    return sent


@pytest.fixture
def warranty_sender(monkeypatch):
    monkeypatch.setattr(warranty_email, "WARRANTY_CUSTOMER_FROM", WARRANTY_FROM)
    monkeypatch.setattr(config, "WARRANTY_CUSTOMER_FROM", WARRANTY_FROM)


def _customer_mail():
    assert warranty_email.send_admin_decision_customer_email(
        to_email="buyer@example.test", ticket_id="WR-77", decision="rejected", customer_message="Not covered.",
    )
    assert warranty_email.send_customer_receipt_email(
        to_email="buyer@example.test", case_reference="WR-20261211-ABCDEF",
    )
    assert warranty_resume._send_resume_email(
        "buyer@example.test", "https://example.test/resume", "WR-77", "OS-4000T", "osakiusa.com",
    )


def test_customer_mail_shows_the_warranty_sender_and_reply_to(outbox, warranty_sender):
    _customer_mail()
    assert len(outbox) == 3
    for msg in outbox:
        assert msg["To"] == "buyer@example.test"
        assert msg["From"] == WARRANTY_FROM
        assert msg["Reply-To"] == "service@osakititan.com"
        assert "staff.person@example.test" not in msg.as_string()


def test_staff_notice_keeps_the_smtp_account_as_sender(outbox, warranty_sender):
    assert warranty_email.send_warranty_transcript_email(
        customer_email="buyer@example.test", session_id="s-1", ticket_id="WR-77",
    )
    assert outbox[-1]["To"] == "team@example.test"
    assert outbox[-1]["From"] == "staff.person@example.test"


def test_unset_warranty_sender_keeps_the_smtp_account(outbox):
    _customer_mail()
    assert {msg["From"] for msg in outbox} == {"staff.person@example.test"}
