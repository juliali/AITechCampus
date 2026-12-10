# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 逐项金额底稿

适用算式「拟保全财产估值 −已知在先负担 −已排除部分」。仅供估算可覆盖范围；申请上限和超额部分另与请求比较。 独立方案、主体与币种分别汇总；缺证行不计入。示例列名是输入字段，输出保留输入、算项和原件位置。

```console
python scripts/worksheet.py "examples/工具核验/分项.json"
```

### 两份业务清单逐项比对

先从原材料提取两份有原件定位的 UTF-8 CSV，按「资产标识」联结，只比较「估值、已担保额」。一对多保留候选，不强配；所引同名主体和业务键须人工核实。

```console
python scripts/align.py "examples/工具核验/左表.csv" "examples/工具核验/右表.csv"
```

### 可编辑工作稿导出

模型按前述专业步骤起草，经核事实与意见分项，以材料号连接出处。可用 python-docx 导出 DOCX，签章、提交和法院指定样式另核。输出文件需要使用新文件名。

```console
python scripts/statement.py "examples/工具核验/工作稿.json" 工作稿.docx
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
