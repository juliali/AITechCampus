"""按主体和口径合并重合区间，保留原始事件；日期范围采用明示的首尾口径。"""
from datetime import timedelta
from caseio import day,required,unique,run
def calculate(c):
    groups={};pending=[]
    mode=c["口径"]
    if mode not in ("含首含尾","含首不含尾"):raise ValueError("日期口径不明")
    for r in unique(c["区间"],"凭证号"):
        key=required(r["主体与事项"]);required(r["来源"])
        if r["状态"]=="待核":pending.append(r);continue
        if r["状态"]!="确认":raise ValueError("未知状态")
        a=day(r["自"]);b=day(r["至"])
        if b<a:raise ValueError("区间反向")
        stop=b+timedelta(days=int(mode=="含首含尾"))
        groups.setdefault(key,[]).append((a,stop,r["凭证号"]))
    out=[]
    for key,periods in groups.items():
        merged=[];naive=0
        for a,b,src in sorted(periods):
            naive+=(b-a).days
            if merged and a<=merged[-1][1]:
                merged[-1][1]=max(merged[-1][1],b);merged[-1][2].append(src)
            else:merged.append([a,b,[src]])
        total=sum((b-a).days for a,b,_ in merged)
        out.append({"主体与事项":key,"逐项天数之和":naive,"合并天数":total,"重复覆盖天数":naive-total,"合并区间":[{"首日":a,"不含终点":b,"凭证":ids} for a,b,ids in merged]})
    return {"分组":out,"待核区间":pending}
if __name__=="__main__":run(calculate)
