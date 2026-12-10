# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 原件目录与指纹核对

扫描指定材料目录，保留重复路径、PDF页数、来源、原件和证明目的。需要 pypdf 读取 PDF 页数。核验元数据采用示例 CSV 表头；将输出保存到案卷目录之外；哈希相同只证明内容相同。

```console
python scripts/evidence.py "examples/工具核验/案卷" --meta "examples/工具核验/metadata.csv"
```

### 逐项金额底稿

适用算式「执行依据未偿基准额 −后续到账 −另行确认抵扣」。冻结金额并非已清偿；利息需要按执行期限分段时另启用执行金额核算。 独立方案、主体与币种分别汇总；缺证行不计入。示例列名是输入字段，输出保留输入、算项和原件位置。

```console
python scripts/worksheet.py "examples/工具核验/分项.json"
```

### 授权数据离线检索

先取得有权使用的导出或官方原文，把编号、名称、别名、摘录及出处导为示例 CSV。只能在这些记录中找候选；不能自动访问法院、客户库、登记簿、付费数据库或判断冲突及法律效力。

```console
python scripts/lookup.py "examples/工具核验/授权摘录.csv" "终本"
```

### 可编辑工作稿导出

模型按前述专业步骤起草，经核事实与意见分项，以材料号连接出处。可用 python-docx 导出 DOCX，签章、提交和法院指定样式另核。输出文件需要使用新文件名。

```console
python scripts/statement.py "examples/工具核验/工作稿.json" 工作稿.docx
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
