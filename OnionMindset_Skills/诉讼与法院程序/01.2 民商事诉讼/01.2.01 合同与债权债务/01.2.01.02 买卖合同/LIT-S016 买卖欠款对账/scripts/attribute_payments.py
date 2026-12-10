
"""Audit bank receipts and proposed attribution using independent source pages."""
import argparse,hashlib,json,re,sys,unicodedata
from collections import Counter,defaultdict
from datetime import date
from decimal import Decimal,InvalidOperation,localcontext
from pathlib import Path
from source_text import read_page, amounts
VERSION="3.0.0"
ZERO=Decimal(0)
def amount(v):
    if isinstance(v,bool) or not isinstance(v,(str,int,Decimal)):raise ValueError("Amount must be a decimal string")
    d=Decimal(v)
    if not d.is_finite():raise ValueError("Invalid finite amount")
    return d
def text(v):
    if not isinstance(v,str) or not v.strip():raise ValueError("Nonempty string required")
    return v.strip()
def positive(v):
    d=amount(v)
    if d<=0:raise ValueError("Positive amount required")
    return d
def norm(v):return re.sub(r"\s+","",unicodedata.normalize("NFKC",v))
def contains(t,v):
    return bool(re.search(r"(?<![A-Za-z0-9_])"+re.escape(v)+r"(?![A-Za-z0-9_])",unicodedata.normalize("NFKC",t)))
def has_amount(t,v):
    return v in amounts(t)

def code(g,c):
    if c not in g["reason_codes"]:g["reason_codes"].append(c)
def hold(g,c):g["_hold"]=True;code(g,c)
def source_check(a,base,cache,transaction=None):
    s=a["source"];citations=s.get("citations") or [s]
    if len(citations)>1 and not s.get("bridge"):raise ValueError("CROSS_PAGE_BINDING_REASON_REQUIRED")
    combined=[];locations=[]
    for q in citations:
        p=(base/text(q.get("file"))).resolve();page=q.get("page");quote=text(q.get("quote"))
        rf=q.get("review_file") or s.get("review_file")
        original,meta=read_page(p,page,(base/rf).resolve() if rf else None)
        if p.suffix.lower()==".pdf" and meta["state"]!="reviewed":raise ValueError("SOURCE_ORIGINAL_REVIEW_REQUIRED")
        if norm(quote) not in norm(original):raise ValueError("SOURCE_QUOTE_NOT_LOCATED")
        combined.append(quote);locations.append({"file":str(p),"page":page,"quote":quote,**meta})
    quote="\n".join(combined)
    if not contains(quote,a["bank_ref"]) or not contains(quote,a["order_id"]):raise ValueError("SOURCE_QUOTE_MISSING_ATTRIBUTION_FIELDS")
    derivation=None
    if s.get("derivation"):
        d=s["derivation"];ops=d.get("operands",[])
        if d.get("operation")!="difference" or len(ops)!=2 or a["kind"]!="allocation":raise ValueError("INVALID_NET_DERIVATION")
        vals=[]
        for op in ops:
            idx=op.get("citation_index")
            if type(idx)!=int or not 0<=idx<len(combined):raise ValueError("DERIVATION_CITATION_MISSING")
            val=positive(op["value"])
            if not has_amount(combined[idx],val):raise ValueError("DERIVATION_OPERAND_NOT_IN_QUOTE")
            vals.append(val)
        if vals[0]-vals[1]!=a["amount"]:raise ValueError("DERIVATION_RESULT_MISMATCH")
        if not transaction or vals[0]!=transaction["gross_received"] or vals[1]!=transaction["refund_amount"]:raise ValueError("DERIVATION_NOT_BOUND_TO_RECEIPT_REFUND")
        refund_refs=transaction.get("_refund_refs",[])
        refund_quote=combined[ops[1]["citation_index"]]
        if len(refund_refs)!=1 or not contains(refund_quote,refund_refs[0]) or not contains(refund_quote,a["bank_ref"]):raise ValueError("DERIVATION_REFUND_LINK_NOT_IN_QUOTE")
        gross_quote=combined[ops[0]["citation_index"]]
        if not contains(gross_quote,a["bank_ref"]) or not contains(gross_quote,a["order_id"]):raise ValueError("DERIVATION_GROSS_ORDER_NOT_IN_QUOTE")
        derivation={"operation":"difference","operands":ops,"computed":str(a["amount"]),"refund_refs":refund_refs,"scope":"仅核引用与退款链的算术一致性；不认证流水真实性"}
    elif not has_amount(quote,a["amount"]):raise ValueError("SOURCE_QUOTE_MISSING_ATTRIBUTION_FIELDS")
    if s.get("issuer_id")!=a["authorized_by"] or not contains(quote,a["authorized_by"]):raise ValueError("SOURCE_ISSUER_NOT_CORROBORATED")
    if a["kind"]=="agency" and not contains(quote,str(a.get("payer_party_id",""))):raise ValueError("AGENCY_PAYER_NOT_IN_QUOTE")
    if re.search(r"草稿|拟分配|待确认|未确认|未授权|不得抵充|draft|proposed",quote,re.I):raise ValueError("SOURCE_LIMITING_LANGUAGE")
    first=locations[0]
    return {"file":first["file"],"page":first["page"],"sha256":first["source_sha256"],"quote":quote,"issuer_id":s["issuer_id"],"item_id":s.get("item_id",""),"quote_location":norm(read_page(Path(first["file"]),first["page"],(base/citations[0].get("review_file",s.get("review_file"))).resolve() if citations[0].get("review_file",s.get("review_file")) else None)[0]).find(norm(citations[0]["quote"])),"locations":locations,"bridge":s.get("bridge"),"derivation":derivation,"scope":"原件核定或文本定位的一致性检查；授权、真实性和清偿效力另行判断"}

def audit(data,base=Path(".")):
    case=data["case"]
    for k in ["case_id","creditor_id","debtor_id","currency"]:text(case.get(k))
    if case["creditor_id"]==case["debtor_id"]:raise ValueError("Same creditor and debtor")
    cutoff=date.fromisoformat(case["cutoff"]) if case.get("cutoff") else None
    for k in ["parties","orders","transactions","allocations"]:
        if not isinstance(data.get(k),list):raise ValueError(k+" must be array")
    issues=[];parties={};owners=defaultdict(set);orders={}
    for p in data["parties"]:
        pid=text(p["id"])
        if pid in parties:raise ValueError("Duplicate party ID")
        if p.get("kind") not in ["company","person"] or not isinstance(p.get("accounts"),list):raise ValueError("Invalid party")
        parties[pid]=p
        for acc in p["accounts"]:owners[text(acc)].add(pid)
    def owner(acc):return next(iter(owners[acc])) if len(owners[acc])==1 else None
    for oid in [case["creditor_id"],case["debtor_id"]]:
        if oid not in parties:raise ValueError("Case party absent")
    for o in data["orders"]:
        oid=text(o["id"])
        if oid in orders:raise ValueError("Duplicate order ID")
        orders[oid]={**o,"amount":positive(o["amount"])}
    def order_errors(oid):
        o=orders.get(oid)
        if not o:return ["UNKNOWN_ORDER"]
        return [key for key,field in [("WRONG_CASE","case_id"),("WRONG_DEBTOR","debtor_id"),("WRONG_ORDER_CURRENCY","currency")] if o.get(field)!=case[field]]
    groups={};rows=Counter(str(r.get("row_id")) for r in data["transactions"]);byref={}
    for idx,r in enumerate(data["transactions"]):
        ref=r.get("bank_ref");key=ref if isinstance(ref,str) and ref.strip() else f"__missing_{idx}"
        if key not in groups:
            groups[key]={"bank_ref":ref,"raw_row_ids":[],"net_received":ZERO,"gross_received":ZERO,"refund_amount":ZERO,"confirmed_amount":ZERO,"unallocated_amount":ZERO,"status":"hold","reason_codes":[],"allocations":[],"candidates":[],"_hold":False,"_excluded":False,"_tx":None,"_incoming":False,"_memos":[],"_links":[]}
            if ref:byref[ref]=groups[key]
        g=groups[key];g["raw_row_ids"].append(r.get("row_id"))
        status=r.get("provenance_status")
        g.setdefault("source_declarations",[]).append({"row_id":r.get("row_id"),"declared_status":status,"source":r.get("source"),"automatic_original_verification":"not_performed"})
        if status not in [None,"confirmed","verified"]:g["_source_pending"]=True
        if isinstance(r.get("related_bank_ref"),str):g["_links"].append(r["related_bank_ref"])
        try:
            if not ref:hold(g,"MISSING_BANK_REF")
            if rows[str(r.get("row_id"))]!=1:hold(g,"DUPLICATE_ROW_ID")
            text(r.get("row_id"))
            tx={k:text(r.get(k)) for k in ["date","payer_account","payee_account","currency"]}
            tx["date"]=date.fromisoformat(tx["date"]).isoformat();tx["amount"]=abs(amount(r["amount"]));tx["related_bank_ref"]=r.get("related_bank_ref") or None
            if g["_tx"] is not None and g["_tx"]!=tx:hold(g,"BANK_REF_CONFLICT")
            elif g["_tx"] is not None:code(g,"DUPLICATE_EXPORT_COLLAPSED")
            else:g["_tx"]=tx
            g["_memos"].append(str(r.get("memo","")))
        except (ValueError,KeyError,InvalidOperation) as e:hold(g,"INVALID_TRANSACTION");issues.append({"row":idx,"error":str(e)})
    for g in groups.values():
        t=g["_tx"]
        if not t:continue
        g["payer_party_id"]=owner(t["payer_account"]);g["payee_party_id"]=owner(t["payee_account"]);g["currency"]=t["currency"];g["date"]=t["date"]
        payer,payee=g["payer_party_id"],g["payee_party_id"]
        if any(len(owners[t[k]])>1 for k in ["payer_account","payee_account"]):hold(g,"AMBIGUOUS_ACCOUNT_OWNER")
        if cutoff and date.fromisoformat(t["date"])>cutoff:g["_excluded"]=True;code(g,"AFTER_CUTOFF")
        if payer==payee==case["creditor_id"]:g["_excluded"]=True;code(g,"INTERNAL_TRANSFER")
        elif payee==case["creditor_id"]:
            g["_incoming"]=True;g["net_received"]=g["gross_received"]=t["amount"]
            if t["currency"]!=case["currency"]:g["_excluded"]=True;code(g,"WRONG_CURRENCY")
            if payer is None:hold(g,"UNKNOWN_PAYER")
            if t["related_bank_ref"]:hold(g,"INCOMING_WITH_REFUND_LINK")
        elif payer==case["debtor_id"] and (payee is None or parties[payee]["kind"]=="person"):hold(g,"PERSONAL_OR_UNKNOWN_PAYEE_NOT_CREDITED")
        elif payer!=case["creditor_id"]:g["_excluded"]=True;code(g,"NOT_CASE_CREDITOR_RECEIPT")
    for g in groups.values():
        if g["_hold"]:
            for link in g["_links"]:
                if link in byref:hold(byref[link],"UNRESOLVED_LINKED_REFUND")
    for g in groups.values():
        t=g["_tx"]
        if not t or not t["related_bank_ref"]:continue
        target=byref.get(t["related_bank_ref"])
        if not target or not target["_tx"] or not target["_incoming"]:hold(g,"REFUND_TARGET_UNKNOWN");continue
        orig=target["_tx"]
        valid=(g["payer_party_id"]==case["creditor_id"] and t["payer_account"]==orig["payee_account"] and t["payee_account"]==orig["payer_account"] and t["currency"]==orig["currency"] and t["date"]>=orig["date"] and not g["_hold"] and not target["_hold"] and (not cutoff or date.fromisoformat(t["date"])<=cutoff))
        if not valid:hold(g,"INVALID_REFUND_LINK");hold(target,"UNRESOLVED_REFUND")
        else:
            target["refund_amount"]+=t["amount"];target.setdefault("_refund_refs",[]).append(g["bank_ref"]);g["_excluded"]=True;code(g,"REFUND_NETTED")
            if g.get("_source_pending"):target["_source_pending"]=True
    for g in groups.values():
        if g["_incoming"]:
            if g["refund_amount"]>g["gross_received"]:hold(g,"REFUNDS_EXCEED_RECEIPT")
            g["net_received"]=max(ZERO,g["gross_received"]-g["refund_amount"])
            if not g["net_received"]:g["_excluded"]=True;code(g,"FULLY_REFUNDED_OR_ZERO")
        elif g["_tx"] and g.get("payer_party_id")==case["creditor_id"] and not g["_tx"]["related_bank_ref"]:
            g["_excluded"]=True;code(g,"UNLINKED_OUTFLOW_NOT_NETTED")
            if re.search(r"退|返|撤回|refund|reversal"," ".join(g["_memos"]),re.I):
                hold(g,"POSSIBLE_REFUND_MISSING_LINK")
                for target in groups.values():
                    t=target["_tx"]
                    if target["_incoming"] and t and t["payer_account"]==g["_tx"]["payee_account"] and t["currency"]==g["_tx"]["currency"] and t["date"]<=g["_tx"]["date"]:hold(target,"POSSIBLE_UNLINKED_REFUND")
    evidence=[];pairs=defaultdict(list);source_items=defaultdict(list);cache={}
    ids=Counter(str(a.get("id")) for a in data["allocations"])
    for raw in data["allocations"]:
        a=dict(raw);e={"id":a.get("id"),"bank_ref":a.get("bank_ref"),"order_id":a.get("order_id"),"status":"hold","reason_codes":[]};evidence.append(e);g=byref.get(a.get("bank_ref"))
        try:
            if ids[str(a.get("id"))]!=1:raise ValueError("DUPLICATE_EVIDENCE_ID")
            text(a.get("id"));a["amount"]=positive(a["amount"])
            if not g or not g["_incoming"] or g["_excluded"]:raise ValueError("NOT_ELIGIBLE_RECEIPT")
            err=order_errors(a.get("order_id"))
            if err:raise ValueError("|".join(err))
            if a.get("kind") not in ["allocation","agency"]:raise ValueError("INVALID_EVIDENCE_KIND")
            if a.get("authorized_by") not in [case["creditor_id"],case["debtor_id"]]:raise ValueError("INVALID_AUTHORIZER")
            if a["kind"]=="agency" and (a["authorized_by"]!=case["debtor_id"] or a.get("payer_party_id")!=g.get("payer_party_id")):raise ValueError("AGENCY_PAYER_OR_AUTHORIZER_MISMATCH")
            if a.get("effective_date"):
                effective=date.fromisoformat(a["effective_date"])
                if cutoff and effective>cutoff:raise ValueError("EVIDENCE_AFTER_CUTOFF")
                if a["kind"]=="agency" and effective>date.fromisoformat(g["date"]):raise ValueError("AGENCY_POST_PAYMENT_REVIEW")
            source=source_check(a,base,cache,g)
            e.update(amount=a["amount"],source=source,kind=a["kind"],status="validated",_a=a,_g=g)
            key=(a["bank_ref"],a["order_id"],a["kind"]);pairs[key].append(e)
            source_items[(source["sha256"],source["page"],source["quote_location"],a["kind"])].append(e)
        except (ValueError,KeyError,OSError,InvalidOperation) as ex:
            code(e,str(ex))
            if g:hold(g,"INVALID_EVIDENCE_ATTACHED")
    for es in source_items.values():
        uses={(e["bank_ref"],e["order_id"],e["kind"],e["amount"]) for e in es}
        if len(uses)>1:
            for e in es:e["status"]="hold";code(e,"SOURCE_ITEM_CONFLICT");hold(e["_g"],"SOURCE_ITEM_CONFLICT")
    totals={}
    for key,es in pairs.items():
        valid=[e for e in es if e["status"]=="validated"]
        if not valid:continue
        if len({e["amount"] for e in valid})!=1:
            for e in valid:e["status"]="hold";code(e,"CONFLICTING_ALLOCATION_TOTAL");hold(e["_g"],"CONFLICTING_ALLOCATION_TOTAL")
        else:
            totals[key]=(valid[0]["amount"],[e["id"] for e in valid])
            for e in valid[1:]:e["status"]="corroborating_duplicate";code(e,"REPEATED_TOTAL_NOT_ADDED")
    for (ref,oid,kind),(val,eids) in totals.items():
        if kind!="allocation":continue
        g=byref[ref];entry={"order_id":oid,"amount":val,"evidence_ids":eids,"status":"pending"};g["allocations"].append(entry)
        if g.get("payer_party_id")!=case["debtor_id"] and totals.get((ref,oid,"agency"),(ZERO,[]))[0]<val:hold(g,"THIRD_PARTY_WITHOUT_AGENCY")
    byorder=defaultdict(list)
    for g in groups.values():
        requested=sum((x["amount"] for x in g["allocations"]),ZERO)
        if requested>g["net_received"]:hold(g,"ALLOCATIONS_EXCEED_NET")
        if g["_incoming"] and g.get("payer_party_id")!=case["debtor_id"] and not g["_excluded"] and not g["allocations"]:hold(g,"THIRD_PARTY_WITHOUT_ATTRIBUTION")
        if not g["_hold"] and not g["_excluded"]:
            for a in g["allocations"]:byorder[a["order_id"]].append((g,a))
    for oid,es in byorder.items():
        if sum((a["amount"] for g,a in es),ZERO)>orders[oid]["amount"]:
            for g,a in es:hold(g,"ORDER_CAP_EXCEEDED")
    for g in groups.values():
        if g.get("_source_pending"):hold(g,"DECLARED_SOURCE_NOT_VERIFIED")
    confirmed=defaultdict(lambda:ZERO)
    for g in groups.values():
        for a in g["allocations"]:
            a["status"]="hold" if g["_hold"] or g["_excluded"] else "confirmed"
            if a["status"]=="confirmed":g["confirmed_amount"]+=a["amount"];confirmed[a["order_id"]]+=a["amount"]
        g["unallocated_amount"]=max(ZERO,g["net_received"]-g["confirmed_amount"])
        g["status"]="hold" if g["_hold"] else "excluded" if g["_excluded"] or not g["_incoming"] else "confirmed" if g["confirmed_amount"] else "unallocated"
        if g["status"]=="unallocated" and g.get("payer_party_id")==case["debtor_id"]:
            hits=[oid for oid in orders if any(contains(m,oid) for m in g["_memos"])]
            eligible=[oid for oid in hits if not order_errors(oid)]
            if hits and not eligible:g["status"]="hold";code(g,"MEMO_ONLY_OTHER_CASE_ORDER")
            elif len(hits)==len(eligible)==1:g["status"]="candidate";g["candidates"]=[{"order_id":eligible[0],"amount":g["net_received"],"basis":"memo_only_not_confirmed"}]
            else:code(g,"NO_UNAMBIGUOUS_ALLOCATION")
    proposed=[];pr=defaultdict(list);po=defaultdict(list);pp=defaultdict(list)
    for i,a in enumerate(data.get("proposed",[])):
        p={"index":i,**a,"reason_codes":[]};proposed.append(p)
        try:
            ref=text(a.get("bank_ref"));oid=text(a.get("order_id"));v=positive(a["amount"]);p["amount"]=v;g=byref.get(ref)
            for er in order_errors(oid):code(p,er)
            if not g:code(p,"UNKNOWN_BANK_REF")
            else:
                if g["status"] in ["hold","excluded"]:code(p,"PAYMENT_NOT_CONFIRMABLE")
                supported=sum((x["amount"] for x in g["allocations"] if x["order_id"]==oid and x["status"]=="confirmed"),ZERO)
                if v>supported:code(p,"PROPOSAL_EXCEEDS_CONFIRMED")
            scenario=text(a.get("scenario","base"));p["scenario"]=scenario
            pr[(ref,scenario)].append(p);po[(oid,scenario)].append(p);pp[(ref,oid,scenario)].append(p)
        except (ValueError,KeyError,InvalidOperation) as e:code(p,"INVALID_PROPOSAL:"+str(e))
    for key,es in pp.items():
        if len(es)>1:
            for p in es:code(p,"REPEATED_PROPOSED_PAYMENT_ORDER")
    for (ref,scenario),es in pr.items():
        if ref in byref and sum((p["amount"] for p in es),ZERO)>byref[ref]["net_received"]:
            for p in es:code(p,"PROPOSED_EXCEEDS_NET")
    for (oid,scenario),es in po.items():
        if oid in orders and sum((p["amount"] for p in es),ZERO)>orders[oid]["amount"]:
            for p in es:code(p,"PROPOSED_EXCEEDS_ORDER")
    for p in proposed:p["status"]="hold" if p["reason_codes"] else "pass"
    order_reports=[]
    for oid,o in orders.items():
        pending=bool(order_errors(oid)) or any(g["_incoming"] and (g["_hold"] or (not g["_excluded"] and g["unallocated_amount"]>0)) for g in groups.values())
        difference=o["amount"]-confirmed[oid]
        order_reports.append({"order_id":oid,"confirmed_amount":confirmed[oid],"remaining_contract_amount":None if pending else difference,"unconfirmed_arithmetic_difference":difference,"balance_status":"pending_attribution" if pending else "allocation_arithmetic_only","reason_codes":order_errors(oid)+(["UNRESOLVED_PAYMENT_POOL"] if pending else []),"scope":"算术口径，不是到期欠款；原件真实性、合同条件及法律效果另行核查"})
    def public(g):return {k:v for k,v in g.items() if not k.startswith("_")}
    return {"version":VERSION,"case":case,"payments":[public(g) for g in groups.values()],"evidence_audit":[public(e) for e in evidence],"proposed_audit":proposed,"order_totals":order_reports,"input_issues":issues,"statistics":{"raw_rows":len(data["transactions"]),"groups":len(groups),"status_counts":dict(Counter(g["status"] for g in groups.values()))},"limitations":["Confirmed means consistency with supplied account ownership, bank rows and quoted text, not authenticity/legal effect.","PDF attribution requires a source-hash-bound rendered-page review; cross-page references retain the explicit bridge.","Accounts, orders and evidence must be extracted with original references; omitted facts cannot be discovered.","Memo matches remain candidates; unknown allocation priority is not inferred.","Unknown unlinked outflows are not automatically deducted; potential refund wording causes review."]}
def strict(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError("Duplicate JSON key: "+k)
        out[k]=v
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("input",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    try:
        raw=a.input.read_bytes();data=json.loads(raw.decode("utf-8-sig"),parse_float=Decimal,object_pairs_hook=strict)
        with localcontext() as ctx:ctx.prec=len(raw)+28;r=audit(data,a.input.resolve().parent)
        r["input_sha256"]=hashlib.sha256(raw).hexdigest();out=json.dumps(r,ensure_ascii=False,indent=2,default=str)+"\n"
        if a.output:
            protected={a.input.resolve(),*[(a.input.resolve().parent/x["source"]["file"]).resolve() for x in data["allocations"] if isinstance(x.get("source"),dict) and isinstance(x["source"].get("file"),str)]}
            if a.output.resolve() in protected:raise ValueError("Cannot overwrite source")
            with a.output.open("x",encoding="utf-8") as f:f.write(out)
        else:sys.stdout.reconfigure(encoding="utf-8");print(out)
        return 0
    except (ValueError,KeyError,OSError,TypeError,InvalidOperation) as e:p.exit(2,str(e)+"\n")
if __name__=="__main__":sys.exit(main())
