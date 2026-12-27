from pathlib import Path
from difflib import unified_diff
from subprocess import check_output
file='app/ai/memory/retrieval.py'
source=check_output(['git','show','2511db3:'+file],text=True)
before='''        task_hits = current & subject_terms(item.task)
        hits = task_hits | (current & subject_terms(item.finding.text))'''
after='''        task_hits = current & subject_terms(item.task)
        # Shared background-work phrasing can clear both the lexical
        # and embedding thresholds on unrelated tasks. Require independent
        # subject evidence for these pairs. Keep exact and single-term lookups.
        shared_request = 'background' in task_hits and not task_hits.isdisjoint({'analyze', 'check', 'work'})
        if shared_request:
            task_hits -= {'analyze', 'check', 'work', 'each'}
        hits = task_hits | (current & subject_terms(item.finding.text))'''
assert source.count(before)==1
edited=source.replace(before,after).replace('if len(item.task) <= MAX_EMBEDDED_CHARACTERS:', 'if not shared_request and len(item.task) <= MAX_EMBEDDED_CHARACTERS:')
Path(__file__).with_name('narrow.patch').write_text(''.join(unified_diff(
 source.splitlines(True),edited.splitlines(True),'a/'+file,'b/'+file)))
