# 辅助工具

以下工具按实际材料调用；示例不代表本案已核定。命令在技能根目录运行。

示例文件可以复制后替换为本案数据；对输入的事实、程序选择和法律口径仍按上文核验。

### 分月工资与加班差额

按员工分别输入合同、本月应发与同口径实发、核定加班基数、已确认和待核班次。标准工时仅计算已证加班与未补休部分；分类须核当地适用制度，调休放假不一律算法定节假日。多段打卡先对齐，避免交叠时间重复。默认采用法定最低倍率，约定更高可在输入的「倍率」字典按延时、休息日、法定假日覆盖。综合工时、不定时另核批准文件和当地规则。[劳动法第四十四条](https://www.samr.gov.cn/zw/zfxxgk/fdzdgknr/bgt/art/2023/art_d9aa750028b14b99a776cb93726a360d.html) · [月计薪天数](https://www.mohrss.gov.cn/SYrlzyhshbzb/laodongguanxi_/zcwj/202501/t20250101_533693.html)

```console
python scripts/wages.py "examples/工具核验/case.json"
```

### 考勤与工资单 CSV 对账

每人分别导出已核加班时段、休息分钟与工资单；含普通工时的整日打卡应先按排班拆出加班段。跨日按自然日和假日类型拆分，交叠时段会报错。

```console
python scripts/attendance.py "examples/工具核验/考勤.csv" "examples/工具核验/工资单.csv"
```

### 离线分页识别与卷间比对

可输入一份或多份原件。先提取 PDF 文字层，纯扫描页本机 OCR。混合页、错误文字层用 --force-ocr 重识别。输出原文、页行、主题上下文和文字差异。需要 Python 的 pypdf、pypdfium2、Pillow，Windows 另需系统中文 OCR 语言包；其他系统需本地 Tesseract 及 chi_sim。手写、旋转或低清材料需核原页；不把字面未命中当作反证。

```console
python scripts/scan.py "examples/工具核验/第1卷.pdf" "examples/工具核验/第2卷.pdf" --topic 离开 --topic 衣服
```

### 重合期间合并

按主体与事项分组并明确是否计末日；同一期间多份材料不重复累计。不同人员、损害、工序或责任口径须分别建组。

```console
python scripts/intervals.py "examples/工具核验/区间.json"
```

可选依赖及所列依赖见 [requirements.txt](../requirements.txt)。用执行脚本的同一 Python 环境安装。
