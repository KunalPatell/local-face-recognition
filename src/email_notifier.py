"""Asynchronous SMTP email sender.

Emails are pushed onto a queue and sent on a background thread, so the camera /
recognition loop never blocks on network I/O. If SMTP is not configured (no host
or credentials), messages are logged to the console instead of sent, which makes
local testing safe and keeps the rest of the system working.
"""

from __future__ import annotations

import queue
import smtplib
import threading
import time
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path
from typing import NamedTuple


class _Mail(NamedTuple):
    to: str
    subject: str
    body: str
    attachment: str | None


class EmailNotifier:
    """Queue + worker thread that delivers emails via SMTP (STARTTLS)."""

    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        sender: str,
        sender_name: str = "",
        use_tls: bool = True,
        max_retries: int = 3,
    ) -> None:
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.sender = sender
        self.sender_name = sender_name
        self.use_tls = use_tls
        self.max_retries = max_retries

        # Without a host (and, for authenticated servers, credentials) we cannot
        # actually send — fall back to logging the message.
        self.can_send = bool(host and sender)
        self.queue: "queue.Queue[_Mail]" = queue.Queue()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        if not self.can_send:
            print("EmailNotifier: SMTP not configured; emails will be logged only.", flush=True)

    def enqueue(self, to: str, subject: str, body: str, attachment: str | None = None) -> None:
        """Queue one email for async delivery. No-op if ``to`` is empty."""
        if not to:
            print(f"EmailNotifier: no recipient for '{subject}', skipping.", flush=True)
            return
        self.queue.put(_Mail(to=to, subject=subject, body=body, attachment=attachment))

    def _run(self) -> None:
        while self.running:
            try:
                mail = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._deliver(mail)
            except Exception as exc:  # never let a bad send kill the worker
                print(f"EmailNotifier: failed to send to {mail.to}: {exc}", flush=True)
            finally:
                self.queue.task_done()

    def _build_message(self, mail: _Mail) -> EmailMessage:
        msg = EmailMessage()
        msg["From"] = formataddr((self.sender_name, self.sender)) if self.sender_name else self.sender
        msg["To"] = mail.to
        msg["Subject"] = mail.subject
        msg.set_content(mail.body)

        if mail.attachment:
            path = Path(mail.attachment)
            if path.exists():
                data = path.read_bytes()
                subtype = path.suffix.lstrip(".").lower() or "jpeg"
                if subtype == "jpg":
                    subtype = "jpeg"
                msg.add_attachment(data, maintype="image", subtype=subtype, filename=path.name)
        return msg

    def _deliver(self, mail: _Mail) -> None:
        if not self.can_send:
            print(f"EmailNotifier [LOG-ONLY] to={mail.to} subject={mail.subject!r}", flush=True)
            return

        msg = self._build_message(mail)
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with smtplib.SMTP(self.host, self.port, timeout=20) as server:
                    server.ehlo()
                    if self.use_tls:
                        server.starttls()
                        server.ehlo()
                    if self.user:
                        server.login(self.user, self.password)
                    server.send_message(msg)
                print(f"EmailNotifier: sent login email to {mail.to}", flush=True)
                return
            except Exception as exc:
                last_exc = exc
                print(
                    f"EmailNotifier: attempt {attempt}/{self.max_retries} to {mail.to} failed: {exc}",
                    flush=True,
                )
                time.sleep(min(2 ** attempt, 10))
        if last_exc is not None:
            raise last_exc

    def stop(self) -> None:
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
