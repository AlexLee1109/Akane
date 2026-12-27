labels=['fare_617','shift_1291','boxes_617','logs_1291','code_617','logic_1291','tie_617']
new=['stalls_2081','stage_3181','alias_2081','votes_3181']
repeat=['logs_617']
def worker(arm,label):
    if arm=='combined' and label in ('boxes_617','logs_1291','code_617'):
        return 'whole-q'+label
    return ('joint' if arm=='combined' else arm)+'-q'+label
