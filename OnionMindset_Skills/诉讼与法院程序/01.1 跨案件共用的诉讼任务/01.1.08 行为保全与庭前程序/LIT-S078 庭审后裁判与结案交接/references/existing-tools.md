# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 原件目录与指纹核对

扫描指定材料目录，保留重复路径、PDF页数、来源、原件和证明目的。需要 pypdf 读取 PDF 页数。核验元数据采用示例 CSV 表头；将输出保存到案卷目录之外；哈希相同只证明内容相同。

```console
python scripts/evidence.py "examples/工具核验/案卷" --meta "examples/工具核验/metadata.csv"
```

### 两份业务清单逐项比对

先从原材料提取两份有原件定位的 UTF-8 CSV，按「案号、移交项」联结，只比较「应接收人、状态」。一对多保留候选，不强配；所引同名主体和业务键须人工核实。

```console
python scripts/align.py "examples/工具核验/左表.csv" "examples/工具核验/右表.csv"
```

### 已核节点日历导出

生成本地全天 ICS，可由本人导入日历；待核日期跳过。输入应仅含适合进入个人日历的案号或代号。不会联网、发送通知或创建后台提醒。

```console
python scripts/tasks.py "examples/工具核验/待办.json" 案件待办.ics
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
