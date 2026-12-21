"""Post-review sensitivity check. Existing cases, unused seed, no updates to scores."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import run

KEYS = {'bridge', 'crown', 'edit', 'number', 'past', 'send', 'private', 'window'}


def follow_up():
    return [(k, c, 947, texts) for split in ('dev', 'held')
            for k, c, s, texts in run.cases(split) if k in KEYS and s == 320]


if __name__ == '__main__':
    variant, output = sys.argv[1:]
    root = Path.cwd()
    assert __debug__ and root.name == 'live' and (root/'models').is_symlink() and not (root/'.git').exists()
    assert root != run.HERE.parents[1] and variant in ('base', 'grounded')
    guide = run.HERE.parent/'step7s7b/original.md' if variant=='base' else run.HERE/'grounded.md'
    assert (root/'app/ai/conversation/conversation.md').read_bytes() == guide.read_bytes()
    os.umask(0o077)
    with TemporaryDirectory() as tmp, Path(output).open('x') as run.out:
        data = Path(tmp).resolve()/'synthetic'
        os.environ.update(AKANE_NEXT_DATA_DIR=str(data), AKANE_DATA_DIR=str(data.parent/'legacy'))
        run.emit('plan', variant=variant, seed=947, driver=run.digest(Path(__file__).read_text()))
        with run.opened(data) as app:
            for key, category, seed, texts in follow_up():
                assert not app.messages(key)
                for i, text in enumerate(texts):
                    _, outcome = run.turn(app, key, category, seed, i, text, None)
                    if outcome != 'completed':
                        break
                app.reset(key)
        run.emit('complete')
