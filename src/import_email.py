"""Bring bank emails from Gmail into the expense agent. Gmail access is read-only.

    python src/import_email.py senders             # find which addresses your banks use
    python src/import_email.py fetch               # preview matching emails, nothing is sent
    python src/import_email.py fetch --process     # send them to the model and save expenses

Needs credentials.json (a Google "Desktop app" OAuth client) in the project folder, and
the bank domains you trust in .env:  BANK_DOMAINS=bank-one.com,bank-two.com
"""

import argparse
import base64
import os
import re
from collections import Counter
from datetime import date
from email.utils import parseaddr
from html.parser import HTMLParser
from pathlib import Path

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from expense_agent import Message, connect, process  # also loads .env

ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS, TOKEN = ROOT / "credentials.json", ROOT / "token.json"
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
BANK_NAMES = 'from:(bancolombia OR bankofamerica OR "bank of america" OR nubank OR nu.com.co)'


def gmail():
    creds = Credentials.from_authorized_user_file(TOKEN, SCOPES) if TOKEN.exists() else None
    if creds and not creds.valid:
        try:
            creds.refresh(Request())
        except RefreshError:  # expired or revoked: log in again
            creds = None
    if creds is None:
        if not CREDENTIALS.exists():
            raise SystemExit(f"Missing {CREDENTIALS}. Create a Desktop app OAuth client first.")
        creds = InstalledAppFlow.from_client_secrets_file(CREDENTIALS, SCOPES).run_local_server(port=0)
    with open(os.open(TOKEN, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)


def search(service, query: str, fmt: str, limit: int | None = None):
    """Yield matching emails, newest first."""
    api, page, count = service.users().messages(), None, 0
    while True:
        result = api.list(userId="me", q=query, pageToken=page).execute()
        for item in result.get("messages", []):
            if count == limit:
                return
            count += 1
            yield api.get(userId="me", id=item["id"], format=fmt).execute()
        page = result.get("nextPageToken")
        if not page:
            return


def header(email: dict, name: str) -> str:
    """The first header with this name; Gmail puts its own checks on top."""
    for h in email["payload"].get("headers", []):
        if h["name"].lower() == name.lower():
            return h["value"]
    return ""


def verified_domain(email: dict) -> str | None:
    """The sender's domain if Gmail confirmed it (DMARC), else None. "From" alone can be faked."""
    result = header(email, "Authentication-Results")
    if not result.strip().startswith("mx.google.com;"):
        return None
    match = re.search(r"\bdmarc=pass\b[^;]*?\bheader\.from=([\w.-]+)", result)
    return match.group(1).lower() if match else None


def is_trusted(domain: str | None, trusted: list[str]) -> bool:
    return bool(domain) and any(domain == t or domain.endswith("." + t) for t in trusted)


class TextOnly(HTMLParser):
    BREAKS = {"p", "div", "br", "tr", "li", "table", "h1", "h2", "h3"}

    def __init__(self):
        super().__init__()
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        self.hidden += tag in ("style", "script")
        self.parts.append("\n" if tag in self.BREAKS else " " if tag == "td" else "")

    def handle_endtag(self, tag):
        self.hidden -= tag in ("style", "script") and self.hidden > 0

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def body_text(payload: dict) -> str:
    """Readable text of an email: the plain version if there is one, else the HTML version."""
    found = {"text/plain": [], "text/html": []}

    def walk(part):
        data = part.get("body", {}).get("data")
        if data and part.get("mimeType") in found and not part.get("filename"):
            raw = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
            charset = re.search(r'charset="?([\w-]+)', header({"payload": part}, "Content-Type"))
            try:
                text = raw.decode(charset.group(1) if charset else "utf-8", errors="replace")
            except LookupError:  # unknown charset name
                text = raw.decode("utf-8", errors="replace")
            found[part["mimeType"]].append(text)
        for child in part.get("parts", []):
            walk(child)

    walk(payload)
    text = "\n".join(found["text/plain"])
    if not text.strip():
        parser = TextOnly()
        parser.feed("\n".join(found["text/html"]))
        parser.close()
        text = "".join(parser.parts)
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def to_message(email: dict) -> Message:
    return Message(
        id=email["id"], source="email", sender=parseaddr(header(email, "From"))[1],
        received_at=date.fromtimestamp(int(email["internalDate"]) / 1000),
        body=f"Subject: {header(email, 'Subject')}\n{body_text(email['payload'])}",
    )


def senders(service) -> None:
    counts = Counter(
        (parseaddr(header(e, "From"))[1].lower(), verified_domain(e) or "NOT VERIFIED")
        for e in search(service, f"{BANK_NAMES} newer_than:1y", "metadata", limit=300)
    )
    print("emails  verified domain                 address")
    for (address, domain), n in counts.most_common():
        print(f"{n:>6}  {domain:<32}{address}")
    print("\nAdd the domains you recognize to .env as BANK_DOMAINS=a.com,b.com")


def fetch(service, db_path: str, days: int, send: bool) -> None:
    trusted = [d.strip().lower() for d in os.getenv("BANK_DOMAINS", "").split(",") if d.strip()]
    if not trusted:
        raise SystemExit("Set BANK_DOMAINS in .env first. The senders command helps you find them.")
    db = connect(db_path) if send else None
    used = skipped = 0
    for email in search(service, f"from:({' OR '.join(trusted)}) newer_than:{days}d", "full"):
        msg = to_message(email)
        label = f"{msg.received_at}  {msg.sender[:36]:<38}{header(email, 'Subject')[:50]:<52}"
        if not is_trusted(verified_domain(email), trusted):
            skipped += 1
            print(f"{label}SKIPPED: sender not verified")
            continue
        used += 1
        print(label + (process(db, msg) if send else ""))
    print(f"\n{used} bank emails, {skipped} skipped" + ("" if send else
          ". Preview only: add --process to send them to the model"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Import bank emails from Gmail")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("senders")
    f = commands.add_parser("fetch")
    f.add_argument("--db", default="expenses.db")
    f.add_argument("--days", type=int, default=30)
    f.add_argument("--process", action="store_true")
    args = parser.parse_args()
    if args.command == "senders":
        senders(gmail())
    else:
        fetch(gmail(), args.db, args.days, args.process)


if __name__ == "__main__":
    main()
