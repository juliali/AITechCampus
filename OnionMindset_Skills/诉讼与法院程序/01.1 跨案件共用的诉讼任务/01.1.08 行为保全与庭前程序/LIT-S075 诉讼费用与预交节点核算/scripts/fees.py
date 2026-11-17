from caseio import D, required, pos, money, run
def calculate(c):
    """财产案件受理费按所请求价额计算，每个请求组合或上诉范围单独运行。"""
    amount=pos(c["计费价额"]);required(c["价额依据"]);factor=pos(c["经确认缴费比例"])
    if factor>1 or c["费用类型"]!="财产案件受理费":raise ValueError("仅支持已确认的财产案件受理费")
    details=[{"区间":"不超过10000元","费用":"50"}];fee=D(50);lower=D(10000)
    for bound,rate in [(100000,".025"),(200000,".02"),(500000,".015"),(1000000,".01"),(2000000,".009"),(5000000,".008"),(10000000,".007"),(20000000,".006"),(None,".005")]:
        if amount<=lower:break
        width=(min(amount,D(bound)) if bound else amount)-lower
        part=width*D(rate);details.append({"起点":lower,"区间额":width,"费率":rate,"费用":part});fee+=part
        if bound:lower=D(bound)
    return {"分段明细":details,"全额":money(fee),"本方案应预交":money(fee*factor),"通知差额":money(pos(c["通知预交"])-fee*factor),"通知来源":required(c["通知来源"])}
if __name__=="__main__":run(calculate)
