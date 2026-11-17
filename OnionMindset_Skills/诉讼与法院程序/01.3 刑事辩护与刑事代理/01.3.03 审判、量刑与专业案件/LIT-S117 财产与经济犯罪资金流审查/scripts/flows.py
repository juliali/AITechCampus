from caseio import D,pos,day,unique,required,money,run
def calculate(c):
    """逐笔去重，按受控账户之间和边界外划分，保留退回和待核金额。"""
    controlled={required(x) for x in c["已核控制账户"]}
    if not controlled:raise ValueError("控制范围为空")
    sums={k:D(0) for k in ["外部流入","外部流出","内部划转","待核"]};entries=[]
    for r in unique(c["交易"],"银行交易号"):
        d=day(r["日期"]);val=pos(r["金额"]);frm=required(r["付款账户"]);to=required(r["收款账户"])
        if r["币种"]!=c["币种"]:raise ValueError("须分币种运行")
        a=frm in controlled;b=to in controlled
        if r["归属状态"] not in ("确认","待核"):raise ValueError("未知归属状态")
        kind="待核" if r["归属状态"]=="待核" or not(a or b) else ("内部划转" if a and b else ("外部流出" if a else "外部流入"))
        sums[kind]+=val;entries.append({"交易号":r["银行交易号"],"日期":d,"来源":required(r["凭证"]),"类别":kind,"金额":val})
    return {"逐笔":entries,"分类":sums,"范围内净外部流入":money(sums["外部流入"]-sums["外部流出"]),"说明":"净流入不直接代表违法所得、损失或退赔基数。"}
if __name__=="__main__":run(calculate)
