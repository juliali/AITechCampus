"""将水样浓度按同一单位展示；检出限及未检出保留为界限，不能当零。"""
from caseio import D,day,pos,required,unique,run
def calculate(c):
    scales={"mg/L":D(1),"μg/L":D(".001"),"ug/L":D(".001"),"g/L":D(1000)}
    groups={}
    for r in unique(c["监测"],"样品号"):
        d=day(r["日期"]);unit=r["单位"]
        if unit not in scales:raise ValueError("仅支持水样质量/体积浓度，质量/质量及气体另核")
        qualifier=r["限定"]
        if qualifier not in ("实测","低于检出限"):raise ValueError("未知限定")
        value=pos(r["数值"])*scales[unit];site=required(r["点位"]);substance=required(r["指标"])
        group=groups.setdefault((str(d),substance),[])
        group.append({"点位":site,"原样号":r["样品号"],"结果限定":qualifier,"mg/L":str(value),"来源":required(r["凭证"])})
    return {"按日期与指标":[{"日期":k[0],"指标":k[1],"记录":v} for k,v in sorted(groups.items())],"范围":"未检出记录所列数值是检出限。须再对照采样时刻、水文及其他排放源才可讨论归因。"}
if __name__=="__main__":run(calculate)
