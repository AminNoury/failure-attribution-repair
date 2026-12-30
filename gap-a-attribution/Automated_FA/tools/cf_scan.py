import json,sys,glob,os,re,collections
root=sys.argv[1]
files=sorted(glob.glob(os.path.join(root,'*.json')),key=lambda p:int(os.path.basename(p)[:-5]))
print('files',len(files))
pats={'content_filter':r'content_filter|ResponsibleAIPolicyViolation','traceback':r'Traceback \(most recent call last\)','badreq':r'BadRequestError','pubmsg':r'Error processing publish message'}
rows=[]
for f in files:
    d=json.load(open(f)); h=d['history']; n=int(os.path.basename(f)[:-5])
    hits={k:[i for i,m in enumerate(h) if re.search(p,str(m.get('content','')))] for k,p in pats.items()}
    cf=hits['content_filter']
    final=''
    for m in h[::-1]:
        mm=re.search(r'FINAL ANSWER:(.*)',str(m.get('content','')))
        if mm: final=mm.group(1).strip()[:60];break
    rows.append(dict(f=n,len=len(h),agent=d['mistake_agent'],step=int(d['mistake_step']),cf=cf,tb=hits['traceback'],gt=str(d['ground_truth'])[:40],final=final,corr=d.get('is_corrected')))
cf=[r for r in rows if r['cf']]
print('content_filter files:',len(cf),'of',len(rows))
print('traceback files:',sum(1 for r in rows if r['tb']),'| badreq', )
same=[r for r in cf if r['step'] in r['cf']]
print('label step == crash step:',len(same))
print('label step < first crash:',sum(1 for r in cf if r['step']<r['cf'][0]),' > last crash:',sum(1 for r in cf if r['step']>r['cf'][-1]))
print('label agent among cf files:',collections.Counter(r['agent'] for r in cf))
print('crash msg role:',collections.Counter(json.load(open(f"{root}/{r['f']}.json"))['history'][r['cf'][0]]['role'] for r in cf))
print('crash at last step:',sum(1 for r in cf if r['cf'][-1]==r['len']-1))
print('multi-hit cf:',[ (r['f'],r['cf']) for r in cf if len(r['cf'])>1])
print('traceback but no cf:',[r['f'] for r in rows if r['tb'] and not r['cf']])
print('is_corrected:',collections.Counter(str(r['corr']) for r in rows))
print()
for r in cf: print(r['f'],'len',r['len'],'label',r['agent'],r['step'],'crash',r['cf'],'final:',r['final'],'| gt:',r['gt'])
json.dump(rows,open('cf_rows.json','w'))
