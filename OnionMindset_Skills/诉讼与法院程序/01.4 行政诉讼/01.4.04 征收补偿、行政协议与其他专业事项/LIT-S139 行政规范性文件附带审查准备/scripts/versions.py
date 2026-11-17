"""从已取得的官方文本索引按效力区间和行为时点筛选；交叠与未知单列。"""
from caseio import day,required,unique,run
def calculate(c):
    t=day(c["行为日"]);law=required(c["规范"]);hits=[];unknown=[];not_in=[]
    for r in unique(c["版本"],"版本号"):
        if r["规范"]!=law:continue
        required(r["官方原文"]);required(r["条款位置"])
        if r["效力状态"] not in ("有效至今","已失效","待核"):raise ValueError("未知效力状态")
        if r["效力状态"]=="待核" or not r.get("施行日") or (r["效力状态"]=="已失效" and not r.get("失效日")):
            unknown.append(r);continue
        start=day(r["施行日"]);stop=day(r["失效日"]) if r.get("失效日") else None
        if stop and stop<=start:raise ValueError("失效日应晚于施行日")
        if r["效力状态"]=="有效至今" and stop:raise ValueError("有效至今与失效日冲突")
        (hits if start<=t and (not stop or t<stop) else not_in).append(r)
    return {"日期满足的版本":hits,"效力未核":unknown,"不在日期区间":not_in,"后续":"对命中版本回查溯及、特别及过渡条款，多个命中需解释，工具不替代法律适用。"}
if __name__=="__main__":run(calculate)
