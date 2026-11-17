"""逐笔购入、卖出与基准日剩余持仓核算。仅接收经审核的可纳入交易及定价参数。"""
from caseio import D,day,pos,unique,required,money,run
def calculate(c):
    if c["成本方法"]!="移动加权平均":raise ValueError("本工具仅支持移动加权平均示例；其他司法口径须另算")
    required(c["基准依据"]);end=day(c["基准日"]);price=pos(c["基准价"])
    count=D(0);cost=D(0);realized=D(0);lines=[];last=None;pending=[]
    for r in unique(c["成交"],"成交号"):
        t=day(r["日期"])
        if t>end or (last and t<last):raise ValueError("需按成交时序输入基准日内交易")
        last=t;required(r["凭证"]);state=r["纳入"]
        if state not in ("确认","待核","排除"):raise ValueError("无效纳入状态")
        if state!="确认":pending.append(r);continue
        n=pos(r["数量"]);p=pos(r["单价"])
        if n==0:raise ValueError("零数量")
        if r["方向"]=="买":count+=n;cost+=p*n;loss=D(0)
        elif r["方向"]=="卖":
            if n>count:raise ValueError("确认持仓不足，核对期初或遗漏交易")
            avg=cost/count;loss=(avg-p)*n;realized+=loss;cost-=avg*n;count-=n
            if count==0:cost=D(0)
        else:raise ValueError("方向应为买或卖")
        lines.append({"成交号":r["成交号"],"期末持仓":count,"账面成本":cost,"实现差额":loss})
    remaining=cost-price*count;deduct=pos(c["经核外因扣除"]);other=pos(c["其他核定费用"])
    return {"逐笔":lines,"已售差额":money(realized),"剩余持仓":count,"剩余基准差额":money(remaining),"综合试算":money(realized+remaining+other-deduct),"未纳入":pending,"说明":"各项盈亏采用有符号差额；该口径不是对交易因果或可赔额的司法认定。"}
if __name__=="__main__":run(calculate)
