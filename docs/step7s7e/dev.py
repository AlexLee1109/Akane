import json
from pathlib import Path
D=Path(__file__).parent
def panel(name,items):
    (D/(name+'.json')).write_text(json.dumps(items,indent=1)+'\n')
def old(name):
    return json.loads((D.parent/'step7s7dc'/(name+'.json')).read_text())
panel('dev',old('route')+old('origin')+old('social')+old('handover'))
panel('skills',old('technical')+old('ground'))
panel('recall',[i for i in old('origin')+old('ground') if i[1]])
panel('past',old('feedback')+[['missing'+str(s),None,None,[],[old('feedback')[0][4][0]],[s]] for s in [2137,3511]])
panel('voice',old('route')+old('social')+old('handover')+old('transfer'))
