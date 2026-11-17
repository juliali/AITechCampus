"""核对已列明日期的一周或多周照护安排，保留真实参与人的约束。"""
from datetime import datetime
from itertools import combinations
from caseio import required,unique,run
def calculate(c):
    rows=[]
    for r in unique(c["安排"],"编号"):
        a=datetime.fromisoformat(r["自"]);b=datetime.fromisoformat(r["至"])
        if a.tzinfo or b.tzinfo or b<=a:raise ValueError("使用同一地点本地时间且结束晚于开始")
        persons={required(p) for p in r["必须参与"]}
        if not persons:raise ValueError("须指定需检查的人员")
        rows.append((a,b,persons,r["编号"],required(r["依据"])))
    conflicts=[]
    for (a,b,p,i,_),(x,y,q,j,_) in combinations(rows,2):
        overlap=p&q
        if overlap and max(a,x)<min(b,y):
            conflicts.append({"安排":[i,j],"人员":sorted(overlap),"冲突自":max(a,x),"冲突至":min(b,y)})
    return {"冲突":conflicts,"安排数":len(rows),"待确认":"排期仅检查同人时间冲突，另核路程、本人意愿、安全条件及假期例外。"}
if __name__=="__main__":run(calculate)
