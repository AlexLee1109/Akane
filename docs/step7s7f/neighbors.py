"""Check the actual untrusted projection, including JSON escaping, across the topic switch."""
from audit import turns
import json
marker='response:conversation_reference{value:<|"|>'
for key,frame,reply in turns('final-neighbors'):
    i=reply['index']
    if i==0:anchor=reply['answer']
    if i==1:second=reply['answer']
    assert reply['route']=='R'
    if i>=2:
        items=[]
        if marker in frame:
            data,_=json.JSONDecoder().raw_decode(frame.split(marker,1)[1])
            items=data.get('earlier_conversations',{}).get('messages',[])
        if i==2:
            assert [r['text'] for r in items if r['speaker']=='model']==[anchor,second]
            print(key,anchor,'|',second)
        print(i,'quotes',len(items),[r['text'] for r in items if r['speaker']=='user'],reply['answer'])
