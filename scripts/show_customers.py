"""Print saved caller records and test-drive requests.  Usage: python scripts/show_customers.py"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config.settings import PROJECT_ROOT, get_settings  # noqa: E402
from backend.database.customer_store import SQLiteCustomerStore  # noqa: E402

store = SQLiteCustomerStore(PROJECT_ROOT / get_settings().customer_db_path)
customers = store.list_customers()
print(f"CUSTOMERS ({len(customers)})")
for c in customers:
    confirmed = "confirmed" if c.phone_confirmed else "NOT confirmed"
    print(f"  {c.created_at:%Y-%m-%d %H:%M} | {c.customer_name or '-'} | {c.customer_phone or '-'} ({confirmed}) | "
          f"{c.customer_location or '-'} | interested in: {c.interested_model or '-'}")
requests = store.list_test_drive_requests()
print(f"\nTEST-DRIVE REQUESTS ({len(requests)})")
for r in requests:
    print(f"  {r.created_at:%Y-%m-%d %H:%M} | {r.customer_name} | {r.customer_phone} | {r.model_name} | "
          f"{r.preferred_date} at {r.preferred_time} | {r.status}")

sessions = store.list_conversation_sessions()
names = {c.session_id: c.customer_name for c in customers}
print(f"\nCONVERSATIONS ({len(sessions)})")
for session_id in sessions:
    lines = store.list_messages(session_id)
    print(f"\n  --- {names.get(session_id) or 'Unknown caller'} | started {lines[0]['created_at'][:16].replace('T', ' ')} UTC "
          f"| {len(lines)} lines | session {session_id[:8]}")
    for line in lines:
        who = "Customer" if line["speaker"] == "customer" else "Agent   "
        cut = "  [interrupted by customer]" if line["interrupted"] else ""
        print(f"  {who}: {line['text']}{cut}")
