"""Equivalent revision membership without a continuation scan per retained pair."""
from pathlib import Path
src=Path(__file__).with_name('scope.py').read_text()
src=src.replace("('    approved_sources =",'''("        for i in range(max(0, len(turns) - 2 * MAX_INDEXED_RECORDS), len(turns), 2):",
 """        boundaries = {row['revision'] for row in document.get('continuations', {}).values()}
        for i in range(max(0, len(turns) - 2 * MAX_INDEXED_RECORDS), len(turns), 2):"""),
("document, i, (user, reply)))","document, i, (user, reply), i // 2 in boundaries))"),
("document, i, pair in sorted(exchanges", "document, i, pair, follows_delivery in sorted(exchanges"),
('    approved_sources =''')
src=src.replace("if any(row['revision'] == i // 2 for row in document.get('continuations', {}).values()):","if follows_delivery:").replace("scope.patch","bounded.patch")
exec(compile(src,'scope.py','exec'))
