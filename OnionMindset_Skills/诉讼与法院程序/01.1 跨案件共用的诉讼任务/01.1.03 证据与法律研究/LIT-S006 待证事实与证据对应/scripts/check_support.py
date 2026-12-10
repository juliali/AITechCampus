
"""Check quoted PDF/TXT pages against explicit claim fields. No legal entailment."""
import argparse,hashlib,json,re,sys,unicodedata
from pathlib import Path
from decimal import Decimal
from datetime import date
from source_text import amounts
VERSION="3.0.0"
NUM=re.compile(r"(?<![A-Za-z0-9_.,])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_.]|,\d)")
DATE=re.compile(r"(?<!\d)(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?(?!\d)")
QUAL=re.compile(r"尚未|并非|未(?:能|曾|予|经|获|完成|支付|付款|交付|收到|签署|确认)?|不(?:予|能|得|属于|承担|确认|认可|存在|支付|成立)|无(?:法|效|权|依据|签章)|否认|(?<!模)拟|待|仅|复印|草稿|申请|如果|若|除非|\b(?:not|never|unpaid|draft|proposed|pending|unless|if|copy)\b",re.I)
def norm(v):
    v=unicodedata.normalize("NFKC",v).replace("\u00ad","").replace("\u200b","")
    v=re.sub(r"\s+"," ",v).strip()
    return re.sub(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])","",v)
def locate(text,needle):
    text,needle=norm(text),norm(needle)
    if not needle:return []
    left=r"(?<![A-Za-z0-9_])" if re.match(r"[A-Za-z0-9_]",needle) else ""
    right=r"(?![A-Za-z0-9_])" if re.search(r"[A-Za-z0-9_]$",needle) else ""
    return [m.span() for m in re.finditer(left+re.escape(needle)+right,text)]
def number(v):
    v=norm(v)
    if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?",v):raise ValueError("Finite decimal string required, without unit/exponent")
    return Decimal(v.replace(",",""))
def day(v):
    m=DATE.fullmatch(norm(v))
    if not m:raise ValueError("Full YYYY-MM-DD date required")
    return date(*map(int,m.groups()))
def matches(text,r):
    t=norm(text);kind=r["kind"];v=r["value"]
    if kind in ("identity","literal"):return locate(t,v)
    expected=number(v) if kind=="number" else day(v);out=[]
    for m in (NUM if kind=="number" else DATE).finditer(t):
        try:
            actual=number(m[0]) if kind=="number" else day(m[0])
            if actual==expected:out.append(m.span())
        except ValueError:pass
    return out
def validate(data):
    if not isinstance(data,dict) or not isinstance(data.get("documents"),dict) or not data["documents"]:raise ValueError("documents must map IDs to paths")
    if any(not isinstance(k,str) or not isinstance(v,str) or not k or not v for k,v in data["documents"].items()):raise ValueError("Invalid document mapping")
    claims=data.get("claims")
    if not isinstance(claims,list) or not claims:raise ValueError("claims must be nonempty")
    seen=set()
    for c in claims:
        if not isinstance(c,dict) or not isinstance(c.get("id"),str) or not c["id"] or c["id"] in seen or not isinstance(c.get("text"),str) or not c["text"].strip():raise ValueError("Unique IDs and nonempty claim text required")
        seen.add(c["id"])
        if not isinstance(c.get("requirements"),list) or not c["requirements"] or not isinstance(c.get("citations"),list):raise ValueError("requirements and citations arrays required")
        for r in c["requirements"]:
            if not isinstance(r,dict) or r.get("kind") not in ["literal","identity","number","date"] or not all(isinstance(r.get(k),str) and r[k].strip() for k in ["label","value"]):raise ValueError("Invalid requirement")
            if r["kind"]=="number":number(r["value"])
            if r["kind"]=="date":day(r["value"])
        for q in c["citations"]:
            if not isinstance(q,dict) or q.get("document") not in data["documents"] or type(q.get("page")) is not int or q["page"]<1 or not isinstance(q.get("quote"),str) or not q["quote"].strip():raise ValueError("Invalid citation")
    return data
def sha(b):return hashlib.sha256(b).hexdigest()
def load_doc(p):
    raw=p.read_bytes();d={"path":str(p),"sha256":sha(raw),"type":p.suffix.lower(),"cache":{}}
    if d["type"]==".txt":d["texts"]=raw.decode("utf-8-sig").split("\f");d["total_pages"]=len(d["texts"])
    elif d["type"]==".pdf":
        from pypdf import PdfReader
        from io import BytesIO
        d["reader"]=PdfReader(BytesIO(raw));d["total_pages"]=len(d["reader"].pages)
    else:raise ValueError("Only PDF and UTF-8 TXT")
    return d
def page_text(d,p):
    if not 1<=p<=d["total_pages"]:raise IndexError("Page missing")
    if p not in d["cache"]:d["cache"][p]=d["texts"][p-1] if d["type"]==".txt" else d["reader"].pages[p-1].extract_text() or ""
    return d["cache"][p]
def check_audit(a,d,p,text):
    if not isinstance(a,dict) or not isinstance(a.get("documents"),list):return "audit_missing",None
    dd=[x for x in a["documents"] if isinstance(x,dict) and x.get("sha256")==d["sha256"]]
    if len(dd)!=1:return "audit_hash_unmatched_or_ambiguous",None
    x=dd[0];selected=x.get("selected_pages",[])
    if x.get("total_pages")!=d["total_pages"] or not isinstance(selected,list) or any(type(n) is not int for n in selected) or len(selected)!=len(set(selected)) or p not in selected:return "audit_coverage_invalid",None
    pp=[v for v in x.get("pages",[]) if isinstance(v,dict) and v.get("page")==p]
    if len(pp)!=1:return "audit_page_missing_or_ambiguous",None
    v=pp[0]
    if v.get("status")=="reviewed":
        r=v.get("review",{})
        if r.get("source_sha256")!=d["sha256"] or not v.get("render_sha256") or r.get("render_sha256")!=v["render_sha256"] or not r.get("reviewer") or not r.get("reason"):return "review_invalid",None
        if r.get("decision") not in ["text_confirmed","corrected"]:return "review_unresolved",None
        canonical=r.get("text","") if r["decision"]=="corrected" else "\n".join(v.get("text_lines",[]))
        return ("reviewed_source",canonical) if canonical.strip() else ("review_empty",None)
    if v.get("status")!="aligned":return "audit_"+str(v.get("status")),None
    if v.get("findings")!=[] or v.get("errors"):return "audit_unresolved_findings",None
    left,right=v.get("text_lines"),v.get("ocr_lines")
    if not isinstance(left,list) or not isinstance(right,list) or not all(isinstance(s,str) for s in left+right):return "audit_text_invalid",None
    compact=lambda s:re.sub(r"\s+","",norm(s))
    if compact("\n".join(left))!=compact(text) or not compact("\n".join(right)):return "audit_text_mismatch",None
    return "aligned_report_checked","\n".join(right)
def evaluate(c,documents,audit=None):
    result={"id":c["id"],"text":c["text"],"citations":[],"findings":[]}
    texts=[];review=False
    for index,q in enumerate(c["citations"]):
        d=documents[q["document"]];item={**q,"index":index,"source_sha256":d.get("sha256"),"findings":[]}
        result["citations"].append(item)
        try:
            if "error" in d:raise ValueError(d["error"])
            original=page_text(d,q["page"])
            if d["type"]==".pdf":
                state,canonical=check_audit(audit,d,q["page"],original);item["layer_check"]=state
                if state=="reviewed_source":original=canonical
                elif state!="aligned_report_checked":review=True;item["findings"].append("original_page_review_required")
            else:item["layer_check"]="text_only_authenticity_not_checked"
            item["quote_found"]=bool(locate(original,q["quote"]))
            if not item["quote_found"]:item["findings"].append("quote_not_located");review=True
            else:texts.append((index,q["quote"]))
            qualifiers=sorted({m[0] for m in QUAL.finditer(q["quote"])})
            if qualifiers:
                item["qualifiers"]=qualifiers
                if any(v not in c["text"] for v in qualifiers):item["findings"].append("limiting_language_requires_semantic_review");review=True
        except Exception as e:item["findings"].append("source_unverifiable:"+str(e));review=True
    derivations={}
    for d in c.get("derivations",[]):
        try:
            operands=d["operands"];values=[]
            for op in operands:
                idx=op["citation_index"];q=next(t for i,t in texts if i==idx)
                if d["operation"]=="days":
                    val=day(op["value"])
                    if not matches(q,{"kind":"date","value":op["value"]}):raise ValueError("date_operand_not_in_quote")
                else:
                    val=number(op["value"])
                    if val not in amounts(q):raise ValueError("number_operand_not_in_quote")
                values.append(val)
            if d["operation"]=="sum":actual=sum(values,Decimal(0))
            elif d["operation"]=="difference" and len(values)==2:actual=values[0]-values[1]
            elif d["operation"]=="days" and len(values)==2:actual=Decimal((values[1]-values[0]).days)
            else:raise ValueError("unsupported_derivation")
            derivations[d["label"]]={"value":str(actual),"checked":actual==number(d["value"]),"operands":operands}
        except Exception as e:derivations[d.get("label","")]={"checked":False,"error":str(e)}
    req=[]
    for r in c["requirements"]:
        selected=[q for i,q in texts if not r.get("citation_indices") or i in r["citation_indices"]]
        found=any(bool(matches(q,r)) or (r["kind"]=="number" and number(r["value"]) in amounts(q)) for q in selected)
        derived=derivations.get(r["label"])
        if derived and derived.get("checked") and r["kind"]=="number":found=number(derived["value"])==number(r["value"])
        req.append({**r,"found":found,"derived":derived})
    if len(texts)>1 and not c.get("bridge"):review=True;result["findings"].append("cross_page_binding_reason_required")
    consistent=bool(texts) and all(x["found"] for x in req)
    result.update(requirements=req,derivations=derivations,bridge=c.get("bridge"),mechanical_status="mechanically_consistent" if consistent else "missing",status="needs_review" if review else "mechanically_consistent" if consistent else "missing")
    if not consistent:result["findings"].append("required_fact_or_checked_derivation_missing")
    return result

def run(path,audit_path=None):
    raw=path.read_bytes();data=validate(json.loads(raw.decode("utf-8-sig")));docs={}
    for k,v in data["documents"].items():
        p=(path.parent/v).resolve()
        try:docs[k]=load_doc(p)
        except Exception as e:docs[k]={"path":str(p),"error":str(e)}
    a=None;metadata=None;ap=audit_path or data.get("layer_audit")
    if ap:
        ap=(path.parent/ap).resolve()
        try:ar=ap.read_bytes();a=json.loads(ar.decode("utf-8-sig"));metadata={"path":str(ap),"sha256":sha(ar)}
        except Exception as e:metadata={"error":str(e)}
    rows=[evaluate(c,docs,a) for c in data["claims"]]
    report={"version":VERSION,"input_sha256":sha(raw),"layer_audit":metadata,"claims":rows,"documents":{k:{f:d[f] for f in ["path","sha256","type","total_pages","error"] if f in d} for k,d in docs.items()},"summary":{s:sum(c["status"]==s for c in rows) for s in ["mechanically_consistent","contradicted","missing","needs_review"]},"limitations":["Mechanical field/quote checks only, not legal entailment or authenticity.","A quotation not located is needs_review, not proof that the claim is false.","Only supplied requirements checked; omitted elements and same-page unrelated facts may escape.","Qualifier detection is heuristic; matched negative claims remain review, not automatically wrong.","Layer report hash and coverage verified, but report is not cryptographically authenticated."]}
    protected={path.resolve(),*(Path(v["path"]) for v in docs.values())}
    if ap:protected.add(ap)
    return report,protected
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("input",type=Path);p.add_argument("--output",type=Path);p.add_argument("--layer-audit",type=Path);a=p.parse_args()
    try:
        r,protected=run(a.input.resolve(),a.layer_audit);out=json.dumps(r,ensure_ascii=False,indent=2)+"\n"
        if a.output:
            if a.output.resolve() in protected:raise ValueError("Cannot overwrite source")
            with a.output.open("x",encoding="utf-8") as f:f.write(out)
        else:sys.stdout.reconfigure(encoding="utf-8");print(out)
        return 0
    except Exception as e:p.exit(2,str(e)+"\n")
if __name__=="__main__":sys.exit(main())
