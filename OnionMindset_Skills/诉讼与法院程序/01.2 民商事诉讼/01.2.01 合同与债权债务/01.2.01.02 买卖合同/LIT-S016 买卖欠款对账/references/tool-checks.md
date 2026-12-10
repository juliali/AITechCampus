# 原件、跨页引证与款项检查

## 页面核读
audit_layers.py实际提取PDF文字层并OCR渲染页；--images-dir保存核读图像。数字、否定词和文字差异须回原页判断，文字层与OCR都不是事实真值。
~~~console
python scripts/audit_layers.py 卷宗.pdf --images-dir 案件图像 --output 层核对.json
python scripts/resolve_layers.py 层核对.json 核读决定.json --output 已核定页.json
~~~
核读决定为数组，每项写source_sha256、page、render_sha256、reviewer、reason、decision（text_confirmed或corrected）；corrected另附完整text。工具只核指纹和记录完整性，核读必须实际完成。原件变动后旧核定失效。

## 跨页引证
check_support.py输入documents（编号到路径）和claims；每条有id、text、requirements（kind为identity/literal/number/date、label、value）和citations（document、page、quote）。跨页写bridge说明连接；requirement可用citation_indices限定引文索引（从0开始）。
派生数值另写derivations：label、operation（sum、difference、days）、value及operands；operand为citation_index、原文value。days是第二日期减第一日期，不替代法律计日规则。
~~~console
python scripts/check_support.py 主张.json --layer-audit 已核定页.json --output 引证核对.json
~~~
引文未找到是待核，不是实体反证。字段齐全或运算一致不自动证明推断成立。

## 款项归属
attribute_payments.py沿用case、parties、orders、transactions、allocations、proposed输入。分配source可带多条citations（file、page、quote、review_file），source另写issuer_id和bridge；PDF必须有匹配的核读报告。
proposed的scenario区分互斥方案，同一方案才累计检查，未填属于同一个base。中文大写金额可以定位；外币须单独核币种、折算依据和时点。有效版本、授权和清偿规则不能由词面命中决定。
~~~console
python scripts/attribute_payments.py 归属输入.json --output 归属核对.json
~~~
confirmed仅表示所列账户、流水和引文一致。承办者核真实性、授权和归属后，将实际原页及结果登记到案件records，再进入计算和交付。reconcile.py只对已核定的同主体、同币种和同口径CSV求算术余额。
具体脚本按本技能配备，没有对应文件时不运行该命令。

## 退款净额分配与未决余额
分配金额由原收款减一笔对应退款形成时，source可增derivation：operation为difference，operands为两项{citation_index,value}；首项是原收款，次项是退款。每个数值必须在指定引文中，复算须等于allocation.amount，且须同时匹配实际抽取的原收款、对应退款流水号、金额、账户和订单。源页没有直接写净额时，不要求伪造该数值引文。多笔退款先分别建可核分录或在案件底稿中列独立计算，不能将合计擅当单笔凭证。
transactions是承办者抽取的银行行；附加source会保留，但本工具不认证其原件。provenance_status是承办者的声明，不是机器验证；非confirmed/verified的显式状态会保留待核，并影响相关退款和收款的确认。省略或声明confirmed也不能声称工具已核银行原件，输出automatic_original_verification仍为not_performed。
尚有未归属或待核收款时，remaining_contract_amount为空；unconfirmed_arithmetic_difference仅展示合同额减机械确认分配额，不能称为欠款。balance_status为pending_attribution时先处理未决款项；即便allocation_arithmetic_only也不证明付款条件成就或金额已到期。
