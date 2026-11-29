import json
import click
import uvicorn
from piel.ledger import AuditLedger


@click.group()
def main():
    """PIEL — Verifiable, Model-Agnostic Context & Audit Proxy."""


@main.command()
@click.option("--host", default="127.0.0.1", help="Bind host")
@click.option("--port", default=8080, help="Bind port")
def start(host: str, port: int):
    """Start the PIEL transparent proxy server."""
    click.echo(f"Starting PIEL proxy on http://{host}:{port}/v1")
    uvicorn.run("piel.server:app", host=host, port=port, reload=False)


@main.command()
@click.argument("session_id")
@click.option("--out", default="receipt.json", help="Output JSON receipt path")
@click.option("--db", default="piel_ledger.db", help="Path to SQLite ledger")
def export(session_id: str, out: str, db: str):
    """Export a standalone signed compliance receipt for a session."""
    ledger = AuditLedger(db_path=db)
    receipt = ledger.export_session(session_id)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    click.echo(f"Exported {len(receipt['checkpoints'])} checkpoints to {out}")


@main.command()
@click.argument("receipt_path")
def verify(receipt_path: str):
    """Verify a signed PIEL receipt offline without database access."""
    with open(receipt_path, "r", encoding="utf-8") as f:
        receipt = json.load(f)
    result = AuditLedger.verify_receipt(receipt)
    click.echo(json.dumps(result, indent=2))
    if not result["valid"]:
        raise SystemExit(1)