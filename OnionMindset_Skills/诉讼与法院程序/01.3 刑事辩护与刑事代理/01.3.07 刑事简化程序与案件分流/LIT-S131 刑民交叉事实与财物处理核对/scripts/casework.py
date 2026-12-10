"""本地案件底稿核对：来源定位、判断依赖、分支和计算。不会自动认定事实或法律效果。"""
import argparse,json,hashlib,re,sys,unicodedata
from pathlib import Path
from decimal import Decimal,localcontext
VERSION="3.0.0"
def sha(b):return hashlib.sha256(b).hexdigest()
def norm(s):return re.sub(r"\s+","",unicodedata.normalize("NFKC",str(s)))
def strict(pairs):
 d={}
 for k,v in pairs:
  if k in d:raise ValueError("JSON键重复："+k)
  d[k]=v
 return d
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"),object_pairs_hook=strict,parse_float=Decimal)
def text(v):
 if not isinstance(v,str) or not v.strip():raise ValueError("需非空文字")
 return v.strip()
def decimal(v):
 if isinstance(v,bool) or not isinstance(v,(str,int,Decimal)):raise ValueError("金额须为十进制文字")
 d=Decimal(v)
 if not d.is_finite():raise ValueError("金额不能为无穷或NaN")
 return d
def unique(rows,label):
 if not isinstance(rows,list):raise ValueError(label+"须为数组")
 out={}
 for x in rows:
  k=text(x.get("id"))
  if k in out:raise ValueError(label+"编号重复："+k)
  out[k]=x
 return out
def document(d,base):
 p=(base/text(d.get("path"))).resolve();raw=p.read_bytes()
 actual=sha(raw)
 if d.get("sha256") and d["sha256"]!=actual:raise ValueError("原件哈希不匹配")
 ext=p.suffix.lower()
 if ext in [".txt",".md",".csv",".json"]:pages=raw.decode("utf-8-sig").split("\f")
 elif ext==".pdf":
  from pypdf import PdfReader
  from io import BytesIO
  pages=[p.extract_text() or "" for p in PdfReader(BytesIO(raw)).pages]
 else:raise ValueError("请使用TXT/MD/CSV/JSON/PDF；图片须附原图核读记录，不能仅传图片名")
 return {**d,"path":str(p),"sha256":actual,"pages":pages,"type":ext}
def citation(q,docs):
 sid=q.get("source_id");out={**q,"problems":[]}
 if sid not in docs:out["problems"].append("来源不存在");return out
 d=docs[sid];out["sha256"]=d.get("sha256")
 if d.get("error"):out["problems"].append(d["error"]);return out
 page=q.get("page")
 if type(page)!=int or not 1<=page<=len(d["pages"]):out["problems"].append("页码不存在");return out
 original=d["pages"][page-1];quote=q.get("quote","")
 if not quote or norm(quote) not in norm(original):out["problems"].append("引文未定位")
 out["located"]=not out["problems"]
 # PDF text extraction and rendered original review remain separate.
 if d["type"]==".pdf":
  review=next((x for x in d.get("page_reviews",[]) if x.get("page")==page),None)
  if not review or review.get("source_sha256")!=d["sha256"] or not review.get("reviewer") or not review.get("reason") or review.get("status") not in ["text_confirmed","corrected"]:
   out["problems"].append("原件页尚未经核读或核读已过期")
  elif review["status"]=="corrected":
   corrected=review.get("text","")
   if norm(quote) not in norm(corrected):out["problems"].append("引文未在核定文字中定位")
   else:
    out["problems"]=[x for x in out["problems"] if x!="引文未定位"];out["located"]=True
   out["original_review"]=review
 return out
def run(data,base,profile):
 ctx=data.get("context",{});warnings=[]
 for field in ["case_id","scope","as_of","role"]:
  if not isinstance(ctx.get(field),str) or not ctx[field].strip():warnings.append("案件范围缺少："+field)
 sources=unique(data.get("sources",[]),"来源");docs={}
 for sid,s in sources.items():
  try:docs[sid]=document(s,base)
  except Exception as e:docs[sid]={**s,"error":str(e)}
 records=unique(data.get("records",[]),"判断")
 rr={}
 for rid,r in records.items():
  problems=[]
  if not str(r.get("claim","")).strip():problems.append("缺少具体命题")
  support=[citation(q,docs) for q in r.get("support",[])]
  counter=[citation(q,docs) for q in r.get("counter",[])]
  if not support:problems.append("缺少支持位置")
  if any(q["problems"] for q in support+counter):problems.append("来源或原件定位待核")
  if not r.get("reason"):problems.append("缺少材料到命题的判断连接")
  if counter and not r.get("counter_response"):problems.append("反向材料未处理")
  decision=r.get("decision","unresolved")
  if decision not in ["supported","conditional","unresolved","rejected"]:raise ValueError("未知判断状态："+rid)
  if decision in ["supported","rejected"] and not r.get("reviewer"):problems.append("未记核定人")
  if decision=="conditional" and not r.get("conditions"):problems.append("条件判断未写前提")
  rr[rid]={**r,"support":support,"counter":counter,"problems":problems,"mechanical_ready":not problems and decision in ["supported","rejected"]}
 # Check dependency cycles and propagate unresolved inputs; a rejected premise cannot support a conclusion.
 def visit(rid,stack):
  if rid in stack:
   rr[rid]["problems"].append("判断依赖成环");rr[rid]["mechanical_ready"]=False;return False
  row=rr[rid];ready=row["mechanical_ready"]
  for dep in row.get("depends_on",[]):
   if dep not in rr:row["problems"].append("依赖判断不存在："+dep);ready=False
   elif not visit(dep,stack+[rid]) or rr[dep].get("decision")!="supported":
    row["problems"].append("前提未成立："+dep);ready=False
  row["problems"]=list(dict.fromkeys(row["problems"]));row["mechanical_ready"]=ready
  return ready
 for rid in rr:visit(rid,[])
 rules=unique(data.get("rules",[]),"法源");rule_reports={}
 for k,r in rules.items():
  ps=[]
  for field in ["title","url","article","version","effective_scope","checked_at","application"]:
   if not r.get(field):ps.append("法源缺少："+field)
  evidence=[citation(q,docs) for q in r.get("citations",[])]
  if not evidence or any(x["problems"] for x in evidence):ps.append("未核实法源原文定位")
  rule_reports[k]={**r,"citations":evidence,"problems":ps}
 criteria=unique(data.get("criteria",[]),"任务检查")
 cr=[]
 for req in profile["criteria"]:
  r=criteria.get(req["id"],{});ps=[]
  state=r.get("state","unresolved")
  if state not in ["supported","conditional","unresolved","not_applicable"]:raise ValueError("未知检查状态")
  if not r.get("reason"):ps.append("尚未说明检查结论")
  ids=r.get("record_ids",[])
  if state=="supported" and (not ids or any(k not in rr or not rr[k]["mechanical_ready"] or rr[k].get("decision")!="supported" for k in ids)):ps.append("判断依据不足或上游待核")
  if state=="not_applicable" and not r.get("scope_basis"):ps.append("不适用缺少本案范围依据")
  if state=="conditional" and not r.get("conditions"):ps.append("缺少成立条件")
  if req.get("legal") and state in ["supported","conditional"]:
   rids=r.get("rule_ids",[])
   if not rids or any(k not in rule_reports or rule_reports[k]["problems"] for k in rids):ps.append("专业规则尚未核实")
  cr.append({**req,**r,"state":state,"problems":ps,"mechanical_ready":not ps and state in ["supported","not_applicable"]})
 unknown=set(criteria)-{x["id"] for x in profile["criteria"]}
 for k in sorted(unknown):warnings.append("额外检查未丢弃但不抵销必需项："+k)
 calculations=[]
 for calc in data.get("calculations",[]):
  ps=[];terms=calc.get("terms",[]);seen=set();total=Decimal(0)
  digits=sum(len(str(x.get("amount","")))+len(str(x.get("factor","1"))) for x in terms)+28
  with localcontext() as ctx2:
   ctx2.prec=digits
   for term in terms:
    tid=text(term.get("id"))
    if tid in seen:ps.append("重复计入："+tid)
    seen.add(tid)
    refs=term.get("record_ids",[])
    if not refs or any(k not in rr or not rr[k]["mechanical_ready"] or rr[k].get("decision")!="supported" for k in refs):ps.append("计算输入尚未经核定："+tid)
    a=decimal(term.get("amount"));factor=decimal(term.get("factor","1"));sign=term.get("sign",1)
    if type(sign)!=int or sign not in [-1,1]:raise ValueError("sign只能为1或-1")
    total+=a*factor*sign
   if calc.get("expected") is not None and decimal(calc["expected"])!=total:ps.append("独立复算不一致")
  calculations.append({**calc,"computed":str(total),"problems":ps,"status":"candidate" if ps else "arithmetic_checked"})
 scenarios=[]
 for x in data.get("scenarios",[]):
  refs=x.get("record_ids",[]);ps=[]
  if not x.get("conditions"):ps.append("缺少方案前提")
  if not refs or any(k not in rr for k in refs):ps.append("方案引用不存在或为空")
  scenarios.append({**x,"problems":ps})
 unresolved=[{"id":r["id"],"issues":r["problems"] or ["状态为"+r["state"]]} for r in cr if not r["mechanical_ready"]]
 return {"version":VERSION,"task":profile["name"],"context":ctx,"sources":{k:{a:b for a,b in d.items() if a!="pages"} for k,d in docs.items()},"records":list(rr.values()),"rules":list(rule_reports.values()),"criteria":cr,"extra_criteria":[criteria[k] for k in sorted(unknown)],"calculations":calculations,"scenarios":scenarios,"unresolved":unresolved,"warnings":warnings,"state":"needs_review" if unresolved or warnings or any(x["problems"] for x in calculations) else "mechanically_checked","limitations":["只核材料定位、结构、依赖与运算，不自动认定真实性、证明力和法律效果。","原件核读与专业适用由承办者实际完成；核定人和理由是追溯记录，不是数字签名认证。","互斥方案分别保留，不能相加；工具不能发现未登记的证据或未建立的法律要件。"]}
def render(r):
 lines=["# "+r["task"]+"工作底稿","","> "+("仍有待核事项" if r["state"]=="needs_review" else "机械检查完成，专业判断按所列范围复核"),""]
 lines+=["## 案件范围","",json.dumps(r["context"],ensure_ascii=False,indent=2),"","## 分项结论",""]
 for c in r["criteria"]:lines+=["### "+c["id"]+" "+c["label"],"",c["state"]+"："+c.get("reason","未核"),"依据："+", ".join(c.get("record_ids",[])),"法源："+", ".join(c.get("rule_ids",[])),"条件："+str(c.get("conditions",[])),"待处理："+str(c["problems"]),""]
 lines+=["## 来源与法源索引",""]
 for sid,d in r["sources"].items():
  lines += ["- "+sid+"："+str(d.get("path",""))+"；SHA256："+str(d.get("sha256","未读出"))+"；读取问题："+str(d.get("error","无"))]
 for rule in r["rules"]:
  lines += ["","### 法源 "+rule["id"],"",str(rule.get("title",""))+" "+str(rule.get("article","")),str(rule.get("url","")),"版本及适用范围："+str(rule.get("version",""))+"；"+str(rule.get("effective_scope","")),"核验日期："+str(rule.get("checked_at","")),"本案适用："+str(rule.get("application","")),"原文定位："+json.dumps(rule.get("citations",[]),ensure_ascii=False),"待处理："+str(rule["problems"])]
 lines+=["","## 判断与原件位置",""]
 for x in r["records"]:
  lines += ["### "+x["id"],"",str(x.get("claim","")),str(x.get("decision",""))+"："+str(x.get("reason","")),""]
  for side in ["support","counter"]:
   for q in x[side]:lines.append(f"- {'支持' if side=='support' else '反向'}：{q.get('source_id')} 第{q.get('page')}页；{q.get('quote')}；核查：{q['problems']}")
  lines += ["反向材料处理："+str(x.get("counter_response","未登记")),"前提："+str(x.get("depends_on",[])),"待处理："+str(x["problems"]),""]
 lines+=["## 分别计算与方案","",json.dumps({"calculations":r["calculations"],"scenarios":r["scenarios"]},ensure_ascii=False,indent=2,default=str),"","## 未决事项与交接","",json.dumps(r["unresolved"],ensure_ascii=False,indent=2),"","承办者须补充每项的所需材料、责任人和下一次触发条件；未实际取得答复不得记为已确认。","","## 范围限制",""]+r["limitations"]
 return "\n".join(lines)+"\n"
def template(profile):
 return {"context":{"case_id":"","scope":"","as_of":"","role":""},"sources":[],"records":[],"rules":[],"criteria":[{"id":x["id"],"state":"unresolved","reason":"","record_ids":[],"rule_ids":[],"conditions":[]} for x in profile["criteria"]],"calculations":[],"scenarios":[]}
def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
 i=sub.add_parser("init");i.add_argument("output",type=Path)
 r=sub.add_parser("run");r.add_argument("input",type=Path);r.add_argument("--out",required=True,type=Path)
 d=sub.add_parser("diff");d.add_argument("old",type=Path);d.add_argument("new",type=Path)
 a=p.parse_args();profile=read(Path(__file__).parents[1]/"assets/task-profile.json")
 try:
  if a.command=="init":
   with a.output.open("x",encoding="utf-8") as f:json.dump(template(profile),f,ensure_ascii=False,indent=2)
  elif a.command=="run":
   data=read(a.input);r=run(data,a.input.resolve().parent,profile);r["input_sha256"]=sha(a.input.read_bytes());r["profile_sha256"]=sha((Path(__file__).parents[1]/"assets/task-profile.json").read_bytes())
   a.out.mkdir(parents=True,exist_ok=False)
   (a.out/"核查结果.json").write_text(json.dumps(r,ensure_ascii=False,indent=2,default=str)+"\n",encoding="utf-8")
   (a.out/"交付底稿.md").write_text(render(r),encoding="utf-8")
   print(json.dumps({"state":r["state"],"unresolved":len(r["unresolved"]),"output":str(a.out)},ensure_ascii=False))
  else:
   old,new=read(a.old),read(a.new);changes=[]
   for key in ["sources","records","rules","criteria"]:
    left=old.get(key,[]);right=new.get(key,[])
    if isinstance(left,dict):left=[{"id":k,**v} for k,v in left.items()]
    if isinstance(right,dict):right=[{"id":k,**v} for k,v in right.items()]
    l={x["id"]:x for x in left};r={x["id"]:x for x in right}
    changes += [{"kind":key,"id":k,"change":"added" if k not in l else "removed" if k not in r else "changed"} for k in l.keys()|r.keys() if l.get(k)!=r.get(k)]
   print(json.dumps({"changes":changes,"instruction":"按变化项回查依赖判断、计算和已交付结论，不把未变化文字当作无需复核。"},ensure_ascii=False,indent=2))
  return 0
 except Exception as e:p.exit(2,str(e)+"\n")
if __name__=="__main__":
 sys.stdout.reconfigure(encoding="utf-8");raise SystemExit(main())
