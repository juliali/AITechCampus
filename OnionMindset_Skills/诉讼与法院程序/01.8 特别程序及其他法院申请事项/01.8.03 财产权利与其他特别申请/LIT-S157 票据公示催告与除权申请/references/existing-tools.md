# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 期间复算

输入经核定的起算事件、期间及顺延选项。支持日、工作日、月和年。内置2026年中国大陆调休日历；涉及其他年份的工作日或末日顺延，按 JSON 中「补充日历」提供年份、放假及上班日期数组和官方出处。其他法域须核当地日历，不能套用内置中国日历。时效中止中断、法院特殊通知、刑事羁押须先选规则。按小时可传「时刻」含时区且末日顺延为 false，以已核定的零点起算；涉及顺延需另核。外地日历通过「日历地区」及「补充日历」明确传入。[民诉法第八十五条](https://ipc.court.gov.cn/zh-cn/news/view-6231.html) · [2026年日历](https://www.beijing.gov.cn/cs/gncs/zcwj/202603/t20260327_4568275.html)

```console
python scripts/deadline.py "examples/工具核验/期间示例.json"
```

### 两份业务清单逐项比对

先从原材料提取两份有原件定位的 UTF-8 CSV，按「票号、程序节点」联结，只比较「票面信息、处置记录」。一对多保留候选，不强配；所引同名主体和业务键须人工核实。

```console
python scripts/align.py "examples/工具核验/左表.csv" "examples/工具核验/右表.csv"
```

### 多来源事件时间线

以有证据的最早日、最晚日和原话录入；无日期的事件留空。输出重叠区间与未知日期，排序次序不证明因果。

```console
python scripts/chronology.py "examples/工具核验/事件.json"
```

### 可编辑工作稿导出

模型按前述专业步骤起草，经核事实与意见分项，以材料号连接出处。可用 python-docx 导出 DOCX，签章、提交和法院指定样式另核。输出文件需要使用新文件名。

```console
python scripts/statement.py "examples/工具核验/工作稿.json" 工作稿.docx
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
