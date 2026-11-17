"""按证据支持的最早与最晚日期排序；交叠区间保留，未知日期不被补造。"""
from caseio import day,required,unique,run
def calculate(c):
    events=unique(c["事件"],"记录号");dated=[];unknown=[]
    for r in events:
        for k in ("事件","原时间表述","来源"):required(r[k])
        a,b=r.get("最早"),r.get("最晚")
        if not a and not b:unknown.append(r);continue
        if not a or not b:raise ValueError("未知范围请两端留空，或人工界定上下界")
        if day(b)<day(a):raise ValueError("区间反向")
        dated.append(r)
    dated.sort(key=lambda r:(day(r["最早"]),day(r["最晚"]),r["记录号"]))
    overlaps=[]
    for i,r in enumerate(dated):
        for s in dated[i+1:]:
            if day(s["最早"])>day(r["最晚"]):break
            overlaps.append([r["记录号"],s["记录号"]])
    return {"有依据的日期":dated,"区间重叠先后待定":overlaps,"未知日期":unknown}
if __name__=="__main__":run(calculate)
