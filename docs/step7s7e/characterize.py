"""One-reviewer absolute production observations. No A/B inference."""
from ratings import axes,turns
from read import events
from compare import profile
from statistics import mean
grades={
    'fresh': {'tape':'32222332','kettle':'77776677','seats':'65556566','drained':'6454666',
              'villain':'6545536','night':'6555656','badge':'45553443','season':'76666676'},
    'stories': {'salon':'666655667','storm':'544455545','photo':'555555558'},
}
def summarize():
    result={}
    for name,marks in grades.items():
        assert marks.keys()==turns('production',name).keys()
        scores={k:dict(zip(axes(k,name),map(int,v),strict=True)) for k,v in marks.items()}
        fields={key for row in scores.values() for key in row}
        turns_for_panel=[r for r in events('production-'+name) if r['event']=='turn']
        assert all(r['route']=='R' and r['outcome']=='completed' for r in turns_for_panel)
        result[name]={'scripts':scores,
                      'mean':round(mean(mean(r.values()) for r in scores.values()),3),
                      'axes':{field:round(mean(row[field] for row in scores.values() if field in row),3)
                              for field in sorted(fields)},
                      'timing':profile(turns_for_panel)}
    return result
if __name__=='__main__':
    for k,v in summarize().items():print(k,v['mean'],v['axes'],v['timing'])
