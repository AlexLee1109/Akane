"""Keep identical follow-ups to distinct deliveries separate. No durable metadata."""
from pathlib import Path
from difflib import unified_diff
from subprocess import check_output
def change(module,edits):
    file='app/ai/memory/'+module+'.py'
    source=out=check_output(['git','show','2511db3:'+file],text=True)
    for before,after in edits:
        assert out.count(before)==1
        out=out.replace(before,after)
    return ''.join(unified_diff(source.splitlines(True),out.splitlines(True),'a/'+file,'b/'+file))
s=change('findings',[
('    archives: list\n','    archives: list\n    followups: set[SourceAttribution]\n'),
('    approved_sources = set(active.values())','    followups = set()\n    approved_sources = set(active.values())'),
('            pairs.append(bound)','''            pairs.append(bound)
            if any(row['revision'] == i // 2 for row in document.get('continuations', {}).values()):
                followups.add(bound[0].source)'''),
('HistoricalEvidence(findings, pairs, replies, support, archives)','HistoricalEvidence(findings, pairs, replies, support, archives, followups)')])
s+=change('context',[
('from .findings import bound_source, historical_evidence','from .findings import bound_source, delivery_uri, historical_evidence'),
('                    history = tuple(ContextRecord(e.text, (e.source,)) for pair in chosen for e in pair)','''                    # A repeated question immediately after two different deliveries
                    # is ambiguous. Avoid importing the other task's answer unless
                    # the older analysis was independently selected.
                    if (recent and chosen and chosen[0][0].text == memory_query
                            and chosen[0][0].source in past.followups
                            and not (analysis and analysis.origin)
                            and any(not item.origin and recent[-1].source.uri == delivery_uri(item.task_id)
                                    for item in past.findings)):
                        chosen = ()
                    history = tuple(ContextRecord(e.text, (e.source,)) for pair in chosen for e in pair)''')])
Path(__file__).with_name('scope.patch').write_text(s)
