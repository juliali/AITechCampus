"""将不同船载设备的记录按经核校准偏差换算为 UTC；误差区间保留。"""
from datetime import datetime,timezone,timedelta
from caseio import required,unique,run
def calculate(c):
    rows=[]
    for r in unique(c["事件"],"记录号"):
        t=datetime.fromisoformat(r["设备显示"])
        if t.utcoffset() is None:raise ValueError("须提供原始时区")
        offset=r["设备快于真实秒数"];uncert=r["偏差不确定秒数"]
        if type(offset)!=int or type(uncert)!=int or uncert<0:raise ValueError("偏差须为带符号整数，不确定度须非负")
        t=t.astimezone(timezone.utc)-timedelta(seconds=offset)
        rows.append({"记录号":r["记录号"],"设备显示":r["设备显示"],"校准依据":required(r["校准依据"]),"事件":required(r["事件"]),"最早UTC":t-timedelta(seconds=uncert),"最晚UTC":t+timedelta(seconds=uncert)})
    rows.sort(key=lambda r:r["最早UTC"]);pairs=[]
    for i,r in enumerate(rows):
        for s in rows[i+1:]:
            if s["最早UTC"]>r["最晚UTC"]:break
            pairs.append([r["记录号"],s["记录号"]])
    return {"校准事件":rows,"先后不可区分":pairs}
if __name__=="__main__":run(calculate)
