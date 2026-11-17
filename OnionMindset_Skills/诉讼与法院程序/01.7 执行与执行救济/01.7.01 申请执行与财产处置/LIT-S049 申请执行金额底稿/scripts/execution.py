"""执行金额单项试算，按经确认的首个计息日与支付日切段。"""
from caseio import D, day, money, pos, required, unique, run
from datetime import timedelta
def calculate(c):
    """一项金钱债务，一般利息以剩余本金为基数；还款按已确认的抵充拆分。"""
    begin,end=day(c["首个计息日"]),day(c["截止日"])
    if end<begin:raise ValueError("截止日在计息起点前")
    principal=pos(c["本金"]);other=pos(c["其他纳入加倍基数的债务"])
    ordinary=pos(c["期初一般利息"]);extra=pos(c["期初加倍利息"])
    rate=pos(c["一般日利率"]);penalty=pos(c["加倍部分日利率"]);required(c["执行依据"])
    payments=sorted(unique(c["付款"],"凭证号"),key=lambda r:day(r["日期"]))
    excluded=set()
    for s in c.get("加倍利息停计区间",[]):
        a,b=day(s["自"]),day(s["至"]);required(s["依据"])
        if not begin<=a<=b<=end:raise ValueError("停计区间超出本方案")
        excluded.update(a+timedelta(days=i) for i in range((b-a).days+1))
    rows=[];cursor=begin
    def accrue(stop):
        nonlocal ordinary,extra,cursor
        if stop<cursor:return
        days=(stop-cursor).days+1;charged=days-sum(cursor<=d<=stop for d in excluded)
        oi=principal*rate*days;di=(principal+other)*penalty*charged
        rows.append({"自":cursor,"至":stop,"本金":principal,"一般天数":days,"加倍天数":charged,"加倍基数":principal+other,"一般利息":oi,"加倍利息":di})
        ordinary+=oi;extra+=di;cursor=stop+timedelta(days=1)
    for r in payments:
        pday=day(r["日期"])
        if not begin<=pday<=end:raise ValueError("付款日不在试算期间")
        accrue(pday)
        shares=[pos(r[k]) for k in ("抵本金","抵其他","抵一般利息","抵加倍利息")]
        if sum(shares)!=pos(r["实付"]) or any(v>bal for v,bal in zip(shares,[principal,other,ordinary,extra])):
            raise ValueError("还款抵充分项不平或超过余额")
        principal-=shares[0];other-=shares[1];ordinary-=shares[2];extra-=shares[3]
    accrue(end)
    return {"期间":rows,"已分配付款":payments,"剩余本金":money(principal),"剩余其他":money(other),"一般利息余额":money(ordinary),"加倍利息余额":money(extra),"申请金额试算":money(principal+other+ordinary+extra)}
if __name__=="__main__":run(calculate)