"""Recount saved attribution predictions and create plot data, without inference."""
import argparse, collections, csv, hashlib, json, math, re
from pathlib import Path

def exact(a, b):
    n = a + b
    return 1 if not n else min(1, 2*sum(math.comb(n,k) for k in range(min(a,b)+1))/2**n)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    r = a.workspace / 'cods/Who_And_When/Automated_FA'
    hashes = {}
    def read(path):
        raw = path.read_bytes()
        hashes[str(path.relative_to(a.workspace))] = hashlib.sha256(raw).hexdigest()
        return raw.decode('utf-8-sig')
    logs = {i:json.loads(read(r.parent/'Who&When/Hand-Crafted'/f'{i}.json')) for i in range(1,59)}
    scan = csv.DictReader(read(r/'hand_crafted_content_filter_scan.csv').splitlines())
    cf = {int(x['file']) for x in scan if x['harness_exc']=='BadRequestError'}
    def ending(i):
        if i in cf: return 'content_filter'
        if i==17: return 'connection'
        for name, pattern in [('max_rounds','max(imum)? rounds'), ('max_time','max(imum)? time'), ('no_agent','No agent selected')]:
            if re.search(pattern, logs[i]['history'][-1]['content'], re.I): return name
        return 'other'
    labels = {i:d['mistake_agent'] for i,d in logs.items()}
    def predictions(path):
        blocks = re.findall(r'Prediction for ([0-9]+)[.]json:(.*?)(?=Prediction for [0-9]+[.]json:|\Z)',read(path),re.S)
        out = {}
        for i,b in blocks:
            name = re.search(r'Agent Name\W*?[:：][\s*_`]*([A-Za-z][\w-]*)',b)
            step = re.search(r'Step Number\W*?[:：][\s*_`]*([0-9]+)',b)
            out[int(i)] = {'name':name[1] if name else None, 'step':int(step[1]) if step else None, 'failed':'Failed to get prediction.' in b}
        assert len(out)==len(blocks)
        return out
    files = {'gemini31':'all_at_once_gemini-3.1-flash-lite_handcrafted.txt', 'gemini35':'all_at_once_gemini-3.5-flash-lite_handcrafted.txt', 'binary':'binary_search_gemini-3.5-flash-lite_handcrafted.txt', 'noanswer':'all_at_once_gemini-3.5-flash-lite_handcrafted_abl_noanswer.txt', 'nocrash':'all_at_once_gemini-3.5-flash-lite_handcrafted_abl_nocrash.txt', 'repeat':'all_at_once_gemini-3.5-flash-lite_handcrafted_abl_rerun.txt'}
    pred = {k:predictions(r/'outputs'/v) for k,v in files.items()}
    groups = [list(logs),[i for i in logs if i not in cf],sorted(cf)]
    accuracy = [[sum(pred[k][i]['name']==labels[i] for i in group) for k in ('gemini31','gemini35','binary')]+[sum(labels[i]=='WebSurfer' for i in group)] for group in groups]
    assert accuracy==[[23,30,26,33],[13,16,17,14],[10,14,9,19]]
    stop = [sum(pred[k][i]['name']==labels[i] for i in cf) for k in ('gemini35','repeat','nocrash')]
    assert stop==[14,11,17]
    pairs = {}
    for k in ('gemini35','repeat'):
        up=sum(pred['nocrash'][i]['name']==labels[i] and pred[k][i]['name']!=labels[i] for i in cf)
        down=sum(pred['nocrash'][i]['name']!=labels[i] and pred[k][i]['name']==labels[i] for i in cf)
        pairs[k]={'up':up,'down':down,'p':exact(up,down)}
    root = r/'exp_endcut/outputs/kilo__nvidia_nemotron_3_5_super_vl_free'
    cut = {k:predictions(root/f'{k}.txt') for k in ('full','rerun','cut')}
    failed=sorted({i for ps in cut.values() for i,v in ps.items() if v['failed']})
    assert failed==[14]
    keep=[i for i in logs if i not in failed]
    endcut={k:{'correct':sum(ps[i]['name']==labels[i] for i in keep),'other_web':sum(ps[i]['name']=='WebSurfer' for i in keep if ending(i)!='no_agent'), 'no_agent_web':sum(ps[i]['name']=='WebSurfer' for i in keep if ending(i)=='no_agent')} for k,ps in cut.items()}
    assert [[v['correct'],v['other_web'],v['no_agent_web']] for v in endcut.values()]==[[39,31,8],[38,28,5],[35,28,8]]
    removed=[i for i in keep if int(logs[i]['mistake_step'])==len(logs[i]['history'])-1]
    assert len(removed)==7
    sensitivity=[i for i in keep if i not in removed]
    sensitive_groups=[[sum(cut['cut'][i]['name']=='WebSurfer' for i in sensitivity if (ending(i)=='no_agent')==g),sum((ending(i)=='no_agent')==g for i in sensitivity)] for g in (False,True)]
    assert sensitive_groups==[[25,30],[8,20]]
    # These Fisher p values are checked against the stored score report; no new experiment is run.
    def fisher(a,b,c,d):
        n=a+b+c+d; col=a+c; row=a+b
        prob=lambda k:math.comb(col,k)*math.comb(n-col,row-k)/math.comb(n,row)
        observed=prob(a)
        return min(1,sum(prob(k) for k in range(max(0,row-(n-col)),min(row,col)+1) if prob(k)<=observed+1e-14))
    fisher_values={k:fisher(v['other_web'],37-v['other_web'],v['no_agent_web'],20-v['no_agent_web']) for k,v in endcut.items()}
    fisher_values['cut_without_reference_step']=fisher(25,5,8,12)
    changed={'increase':sum(cut['cut'][i]['name']=='WebSurfer' and cut['full'][i]['name']!='WebSurfer' for i in keep), 'decrease':sum(cut['cut'][i]['name']!='WebSurfer' and cut['full'][i]['name']=='WebSurfer' for i in keep)}
    changed['p']=exact(changed['increase'],changed['decrease'])
    ending_labels={k:dict(collections.Counter(labels[i] for i in logs if ending(i)==k)) for k in ('content_filter','connection','max_rounds','max_time','other','no_agent')}
    noanswer=sum(pred['noanswer'][i]['name']==labels[i] for i in logs)
    assert noanswer==27
    result={'unit':'task', 'benchmark':'When&Who / Who&When', 'ending_labels':ending_labels,'accuracy':accuracy,'accuracy_denominators':[58,33,25], 'stop_ablation':stop,'stop_pairs':pairs,'noanswer':{'model':'gemini-3.5-flash-lite','original':30,'removed':noanswer,'n':58},'endcut':endcut,'endcut_fisher':fisher_values,'endcut_reference_removed_ids':removed,'endcut_sensitive_groups':sensitive_groups,'endcut_web_change':changed,'hashes':hashes}
    with a.output.open('x') as f: json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='hashes'},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
