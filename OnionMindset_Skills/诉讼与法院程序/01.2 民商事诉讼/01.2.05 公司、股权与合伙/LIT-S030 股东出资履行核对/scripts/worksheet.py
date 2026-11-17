"""依据本目录口径表，逐笔复算经审核的项目，保留争议行及互斥方案。"""
from pathlib import Path
import json
from caseio import D, money, required, num, run
def calculate(c):
    """同一方案、分组和币种内汇总，每个凭证行只计一次。"""
    spec=json.loads(Path(__file__).with_name("口径.json").read_text("utf8"))
    keys=spec["金额因子"];groups={};pending=[];seen=set();result=[]
    for row in c["分项"]:
        group=tuple(required(row[k]) for k in ["方案","分组","币种"])
        key=(*group,required(row["凭证行"]));source=required(row["来源"])
        if key in seen:raise ValueError("同一方案同组凭证行重复")
        seen.add(key)
        state=row["状态"]
        if state in ("待核","排除"):
            pending.append({"组":group,"凭证行":key[-1],"状态":state,"来源":source,"原因":required(row["原因"])});continue
        if state!="确认":raise ValueError("未知状态")
        values=[num(row[k]) for k in keys]
        if any(v<0 for v in values):raise ValueError("负数须按单独的调整或扣减栏说明")
        # 每行的金额由乘积项和加减项组成。系数为经确认的小数，互斥方案分开录入。
        total=D(0);parts=[]
        for signed,indices in spec["项"]:
            prod=D(signed)
            for i in indices:prod*=values[i]
            total+=prod;parts.append(str(prod))
        groups[group]=groups.get(group,D(0))+total
        result.append({"组":group,"凭证行":key[-1],"来源":source,"输入":dict(zip(keys,values)),"算项":parts,"金额":str(total)})
    if not seen:raise ValueError("缺少分项")
    return {"口径":spec["公式"],"明细":result,"同组汇总":[{"方案":k[0],"分组":k[1],"币种":k[2],"金额":money(v)} for k,v in sorted(groups.items())],"未入账":pending}
if __name__=="__main__":run(calculate)
