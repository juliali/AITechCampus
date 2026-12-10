# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 两份业务清单逐项比对

先从原材料提取两份有原件定位的 UTF-8 CSV，按「担保物、债项」联结，只比较「登记顺位、担保范围」。一对多保留候选，不强配；所引同名主体和业务键须人工核实。

```console
python scripts/align.py "examples/工具核验/左表.csv" "examples/工具核验/右表.csv"
```

### 授权数据离线检索

先取得有权使用的导出或官方原文，把编号、名称、别名、摘录及出处导为示例 CSV。只能在这些记录中找候选；不能自动访问法院、客户库、登记簿、付费数据库或判断冲突及法律效力。

```console
python scripts/lookup.py "examples/工具核验/授权摘录.csv" "实现"
```

### 可编辑工作稿导出

模型按前述专业步骤起草，经核事实与意见分项，以材料号连接出处。可用 python-docx 导出 DOCX，签章、提交和法院指定样式另核。输出文件需要使用新文件名。

```console
python scripts/statement.py "examples/工具核验/工作稿.json" 工作稿.docx
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
