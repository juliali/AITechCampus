# 案件底稿工具

## 输入与工作方式
Python 3运行；PDF另需pypdf，环境缺失时说明能力边界，改用已核原页的文本，不静默安装。开始时init生成本项空检查单；读完原件并完成判断后填入底稿，再run。不能把模板生成当作完成办理。

- context：case_id、scope、as_of、role，分别为案件编号、本次范围、分析截止时点、委托立场。
- sources：每份原材料的id、相对path，可选sha256；TXT用换页符分页。PDF可附page_reviews：page、source_sha256、reviewer、reason、status（text_confirmed或corrected），修正时另附完整text。必须实际核读，不能批量填通过。
- records：id、claim、support、counter、reason、decision、reviewer、depends_on。每条引文有source_id、从1开始的page、quote。decision为supported、conditional、unresolved、rejected；条件结论写conditions，反向材料另写counter_response。依赖必须是真实前提，不以自己作证。
- rules：id、title、url、article、version、effective_scope、checked_at、application和citations。原文保存为sources后定位，仅有网址不算核实。
- criteria：保留init生成的编号，填state（supported、conditional、unresolved、not_applicable）、reason、record_ids、rule_ids。不适用另写scope_basis，条件判断写conditions。额外检查不会抵销必需项。
- calculations：每个模型单独列id、说明与terms；term含唯一id、amount十进制文字、factor、sign（1或-1）、record_ids；expected可填独立复算。程序只复算带符号乘积之和，不自动选择专业模型。不同币种及互斥模型不能混算。
- scenarios：各方案单列id、conditions、record_ids和后果；不把互斥方案相加。

## 命令
在技能目录运行；输入、输出保存到案件工作目录：
~~~console
python scripts/casework.py init 案件工作目录/底稿.json
python scripts/casework.py run 案件工作目录/底稿.json --out 案件工作目录/核查输出
python scripts/casework.py diff 案件工作目录/旧结果.json 案件工作目录/新结果.json
~~~
输出目录必须是新目录以防覆盖原件。输出核查结果.json及交付底稿.md，包含上游待核对下游的影响。工具不联系任何外部主体。

## 如何使用结果
读取criteria、unresolved及来源问题，按实际材料修订判断。机械一致不等于真实性、证明力或法律效果。以同一份核定records进入计算、文书和最终意见，不另填没有出处的数字。新证据改变前提时沿depends_on修改下游并保留旧版。未取得的回答、授权、鉴定或回执保持未决，写明需补资料、承接人和触发条件。
