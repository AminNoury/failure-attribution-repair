"""Draw the six proposal figures from data/*.json."""
import argparse
import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

root = pathlib.Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--font-dir", type=pathlib.Path, required=True, help="folder with Vazirmatn-Regular.ttf and Vazirmatn-Bold.ttf")
parser.add_argument("--output", type=pathlib.Path, default=root / "figures")
args = parser.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
for weight in ("Regular", "Bold"):
    fm.fontManager.addfont(str(args.font_dir / f"Vazirmatn-{weight}.ttf"))
plt.rcParams.update({"font.family": "Vazirmatn", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.dpi": 200})


def load(name):
    return json.loads((root / "data" / name).read_text(encoding="utf-8"))


att = load("attribution_verified.json")
ref = load("reference_sensitivity.json")
rep = load("repair_verified.json")
fa=lambda x:str(x).translate(str.maketrans("0123456789","۰۱۲۳۴۵۶۷۸۹"))
def frac(a,b): return f"{fa(a)} از {fa(b)}"
C=["#1F6E8C","#E39B4B","#8494A6","#4F9A86"]
def pct(ax,axis="y"):
    t=[0,20,40,60,80,100]
    if axis=="y": ax.set_ylim(0,100); ax.set_yticks(t,[fa(i) for i in t])
    else: ax.set_xlim(0,100); ax.set_xticks(t,[fa(i) for i in t])
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (100*(p-(c-h)),100*((c+h)-p))
def save(fig,name): fig.savefig(out/name,bbox_inches="tight"); plt.close(fig)

# 1 end states
names = {"content_filter": "فیلتر محتوا", "max_rounds": "حداکثر نوبت", "max_time": "حداکثر زمان",
         "connection": "قطع اتصال", "other": "سایر", "no_agent": "انتخاب‌نشدن عامل بعدی"}
rows = []
for key, name in names.items():
    d = att["ending_labels"][key]
    w, o = d.get("WebSurfer", 0), d.get("Orchestrator", 0)
    rows.append((name, w, o, sum(d.values()) - w - o))
fig,ax=plt.subplots(figsize=(8,4.2))
for i,(n,w,o,r) in enumerate(rows):
    tot=w+o+r; left=0
    for j,(v,lab) in enumerate(((w,"عامل مرورگر وب"),(o,"عامل هماهنگ‌کننده"),(r,"سایر عامل‌ها"))):
        wd=100*v/tot
        ax.barh(i,wd,left=left,color=C[j],label=lab if i==0 else None)
        if v and wd>=8: ax.text(left+wd/2,i,frac(v,tot),ha="center",va="center",color="white",fontsize=11)
        left+=wd
ax.set_yticks(range(len(rows)),[f"{r[0]} ({fa(sum(r[1:]))} تسک)" for r in rows]); ax.invert_yaxis(); pct(ax,"x")
ax.set_xlabel("درصد تسک‌های هر ردیف"); ax.legend(ncol=3,frameon=False,loc="lower center",bbox_to_anchor=(.4,1.0))
save(fig, "f1.png")

def grouped(name,groups,series,vals,ns,ylabel,ci=False,w=8,h=3.8,ncol=2,colors=C):
    fig,ax=plt.subplots(figsize=(w,h)); k=len(series); bw=.8/k
    for j,s in enumerate(series):
        for g in range(len(groups)):
            v,n=vals[g][j],ns[g][j]; x=g-.4+bw*(j+.5); y=100*v/n
            ax.bar(x,y,bw*.92,color=colors[j],label=s if g==0 else None)
            if ci:
                lo,hi=wilson(v,n); ax.errorbar(x,y,yerr=[[lo],[hi]],color="#333",capsize=3,lw=1)
            ax.text(x,4,frac(v,n),rotation=90,ha="center",va="bottom",color="white",fontsize=10.5)
    ax.set_xticks(range(len(groups)),groups); pct(ax); ax.set_ylabel(ylabel)
    if k>1: ax.legend(ncol=ncol,frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),fontsize=11)
    save(fig,name)

grouped("f2.png",["همه (۵۸ تسک)","بدون توقف فیلتر (۳۳ تسک)","با توقف فیلتر (۲۵ تسک)"],
 ["Gemini 3.1، خواندن یکجا","Gemini 3.5، خواندن یکجا","Gemini 3.5، جست‌وجوی دودویی","قاعدهٔ همیشه مرورگر"],
 att["accuracy"],[[n]*4 for n in att["accuracy_denominators"]],"درصد تشخیص درست",ci=True,h=4.1)
grouped("f3.png",["ورودی اصلی","تکرار همان ورودی","بدون پیام توقف"],["x"],[[v] for v in att["stop_ablation"]],[[25]]*3,"درصد تشخیص درست",ci=True,w=6,h=2.9)
grouped("f4.png",["ورودی کامل","تکرار ورودی کامل","بدون پیام پایانی"],["سایر وضعیت‌های پایان (۳۷ تسک)","انتخاب‌نشدن عامل بعدی (۲۰ تسک)"],
 [[v["other_web"],v["no_agent_web"]] for v in att["endcut"].values()],[[37,20]]*3,"درصد انتخاب مرورگر",w=7,h=3.3)

# 5 reference sensitivity
lab=["برچسب منتشرشده"]+[f"نخستین گام، متخصص انسانی {fa(i)}" for i in (1,2,3)]+[f"هر عامل، متخصص انسانی {fa(i)}" for i in (1,2,3)]
m=[s["model"] for s in ref["scores"]]; b=[s["always_WebSurfer"] for s in ref["scores"]]
fig,ax=plt.subplots(figsize=(8,5.6))
for i in range(7):
    for off,v,c,s in ((-.2,m[i],C[0],"مدل زبانی Gemini 3.5"),(.2,b[i],C[3],"قاعدهٔ همیشه مرورگر")):
        ax.barh(i+off,100*v/57,.38,color=c,label=s if i==0 else None)
        ax.text(100*v/57+1,i+off,frac(v,57),va="center",ha="left",fontsize=10.5)
ax.set_yticks(range(7),lab); ax.invert_yaxis(); pct(ax,"x")
for y in (.5,3.5): ax.axhline(y,color="#bbb",lw=.8,ls="--")
ax.set_xlabel("درصد تسک با پاسخ پذیرفته‌شده"); ax.legend(ncol=2,frameon=False,loc="lower center",bbox_to_anchor=(.4,1.0))
save(fig, "f5.png")

grouped("f6.png",["بازبینی توسط همان عامل","بازبینی توسط عامل دیگر"],["بدون راهنما","با راهنمای شمارهٔ گام"],
 [[rep["totals"][a][k] for k in ("control","guided")] for a in ("self","handoff")],[[rep["tasks"]]*2]*2,"درصد ادامهٔ موفق",w=6.5,h=3.1,colors=[C[0],C[3]])
