"""按审核后的本金事件和单利日率重建账本，单一主体、币种、适用方案。"""
from caseio import D,day,pos,unique,required,money,run
def calculate(c):
    start=day(c["起算日"]);end=day(c["截至日"]);balance=pos(c["期初本金"]);interest=pos(c["期初利息"])
    rate=pos(c["期初日率"]);required(c["利率及抵充依据"]);rows=[];previous=start
    if end<start:raise ValueError("日期反向")
    items=unique(c["流水"],"行号")
    if any(r["类型"]=="截止" for r in items):raise ValueError("截止事件由工具生成")
    for r in [*items,{"行号":"合计","日期":end.isoformat(),"类型":"截止"}]:
        d=day(r["日期"])
        if not previous<=d<=end:raise ValueError("请按事件顺序输入范围内的流水")
        days=(d-previous).days;accrued=balance*rate*days;interest+=accrued
        before=balance;kind=r["类型"]
        if kind!="截止":required(r["来源"])
        if kind=="发放":balance+=pos(r["实付本金"])
        elif kind=="还款":
            pr=pos(r["抵本金"]);it=pos(r["抵利息"])
            if pr+it!=pos(r["实收"]) or pr>balance or it>interest:raise ValueError("抵充分项不平或超过已计金额")
            balance-=pr;interest-=it
        elif kind=="变更日率":rate=pos(r["新日率"])
        elif kind=="换据":required(r["旧据编号"])
        elif kind!="截止":raise ValueError("未知流水类型")
        rows.append({"行号":r["行号"],"起":previous,"止不含":d,"天数":days,"段初本金":before,"本段单利":accrued,"段末本金":balance,"未收利息":interest});previous=d
    return {"逐段":rows,"本金":money(balance),"利息":money(interest),"合计":money(balance+interest),"边界":"按左闭右开计息，换据只留关联，资本化或法定上限须另核。"}
if __name__=="__main__":run(calculate)
