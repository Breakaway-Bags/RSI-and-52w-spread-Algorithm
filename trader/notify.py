"""Alerts: always printed; also sent to Slack and/or email when configured.

Slack: set SLACK_WEBHOOK_URL.
Email: set SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASSWORD, NOTIFY_EMAIL_TO.
"""
from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage

import requests


def notify(subject: str, body: str) -> list[str]:
    print(f"\n### {subject}\n{body}")
    problems = []

    hook = os.environ.get("SLACK_WEBHOOK_URL")
    if hook:
        try:
            r = requests.post(hook, json={"text": f"*{subject}*\n```{body}```"}, timeout=15)
            if r.status_code >= 400:
                problems.append(f"Slack alert failed: {r.status_code}")
        except requests.RequestException as e:
            problems.append(f"Slack alert failed: {e}")

    host, to = os.environ.get("SMTP_HOST"), os.environ.get("NOTIFY_EMAIL_TO")
    if host and to:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = os.environ.get("SMTP_USER", to)
        msg["To"] = to
        msg.set_content(body)
        try:
            with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", "587")), timeout=30) as s:
                s.starttls()
                if os.environ.get("SMTP_USER"):
                    s.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASSWORD", ""))
                s.send_message(msg)
        except (OSError, smtplib.SMTPException) as e:
            problems.append(f"Email alert failed: {e}")

    for p in problems:
        print(p)
    return problems
