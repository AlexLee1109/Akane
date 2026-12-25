"""Withhold even simulated private-process prose from shareable synthetic ledgers."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def redact(row):
    if row.get('key') == 'private' and row['event'] == 'turn' and 'answer_hash' not in row:
        answer = row['answer']
        row.update(answer_hash=sha256(answer.encode()).hexdigest(), words=len(answer.split()),
                   opening=answer.split()[:2], question='?' in answer, answer='[withheld]' if answer else '')
    return row


if __name__ == '__main__':
    for path in map(Path, sys.argv[1:]):
        rows = list(map(json.loads, path.read_text().splitlines()))
        assert rows[-1]['event'] == 'complete'
        path.write_text(''.join(json.dumps(redact(row), ensure_ascii=False)+'\n' for row in rows))
