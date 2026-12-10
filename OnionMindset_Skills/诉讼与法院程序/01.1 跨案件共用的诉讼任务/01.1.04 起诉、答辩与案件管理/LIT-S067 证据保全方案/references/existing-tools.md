# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 原件目录与指纹核对

扫描指定材料目录，保留重复路径、PDF页数、来源、原件和证明目的。需要 pypdf 读取 PDF 页数。核验元数据采用示例 CSV 表头；将输出保存到案卷目录之外；哈希相同只证明内容相同。

```console
python scripts/evidence.py "examples/工具核验/案卷" --meta "examples/工具核验/metadata.csv"
```

### 两份业务清单逐项比对

先从原材料提取两份有原件定位的 UTF-8 CSV，按「证据对象」联结，只比较「实际保管人、保存期限」。一对多保留候选，不强配；所引同名主体和业务键须人工核实。

```console
python scripts/align.py "examples/工具核验/左表.csv" "examples/工具核验/右表.csv"
```

### 可编辑工作稿导出

模型按前述专业步骤起草，经核事实与意见分项，以材料号连接出处。可用 python-docx 导出 DOCX，签章、提交和法院指定样式另核。输出文件需要使用新文件名。

```console
python scripts/statement.py "examples/工具核验/工作稿.json" 工作稿.docx
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
