"""Check stored Qwen findings and each public synthesis under identical native seeds."""
from audit import check_replay,audit
from read import events
def deliveries():
    refs={}
    for tag in ('base','basenew'):
        for row in check_replay('fidelity-replay'+tag):
            refs[row['source']]=row['answer']
    altered=[]
    for tag in ('base','basenew'):
        for row in check_replay('block-replay'+tag):
            n=row['source']
            baseline=audit(n)
            indented=any(l.strip() and l.startswith((' ','\t')) for l in baseline['finding'].splitlines()[1:])
            answer=refs[n] if indented else baseline['delivery']
            assert row['answer']==answer,(n,row['answer'],answer)
            if indented:altered.append(n)
            print(n,'layout' if indented else 'ordinary','matched')
    print('changed scope',altered)
    assert len(refs)==11 and set(altered)=={'base-qcode_617','base-qboxes_617'}
if __name__=='__main__':
    deliveries()
