# 从 Jira 工单到训练文件

这里的脚本把已解决的工单做成训练文件：一行一张单，提示词是提单当时能看到的内容，答案是修好它的团队。全部内部信息（站点地址、团队、代码仓库归属、扣下的单）都在一份配置里，代码里没有。

## 先用编造的样例跑一遍

不需要 Jira，也不需要任何内部数据。依赖：`pyyaml`、`pyarrow`、`numpy`、`scipy`。

```bash
cd atomrl/examples/DSv41RL/fde_triage/data
python3 example/fake_jira.py --port 8089 &
export JIRA_USER=me JIRA_TOKEN=anything
python3 fetch.py --config example/config.yaml --out /tmp/tickets
python3 build.py --config example/config.yaml --tickets /tmp/tickets --out /tmp/out
```

`build.py` 最后打印张数：14 张里留下 10 张，去掉的是重复单、功能需求、没关的单、留作评测的单各 1 张。单元测试：`pytest tests`。

## 用自己的数据

| 文件 | 内容 |
|---|---|
| `config.yaml` | 站点地址、候选团队、仓库归属规则、筛选条件、遮盖规则，每一项在 `example/config.yaml` 里有注释 |
| `records.jsonl` | 要用的单：单号、问题所属领域、修复记录（仓库、提交、改了哪些文件；没有就不写） |
| `teams.txt` | 每个候选团队一句职责说明，进提示词 |
| `holdout.tsv` | 扣下的单和处理方式：`skip` 不读，`reserved` 留作评测，`test` 留作评测并写进测试文件，`unquoted` 只计词频，`blank` 占位；写错会停下报行号 |
| `logs.jsonl` | 可选：从附件日志里摘出的报错行。怎么摘不在这里；只能摘提单时就有的附件，代码查不出附件是什么时候加的，摘了后来的会泄露答案 |

```bash
export JIRA_USER=<账号邮箱> JIRA_TOKEN=<口令>     # 只读权限就够
python3 fetch.py --config config.yaml --out tickets/
python3 build.py --config config.yaml --tickets tickets/ --out out/
```

`fetch.py` 用于 Jira Cloud，只发 GET 请求，不下载附件，不打印口令；中断后重跑会跳过已有的单，变更历史没取全的单算失败。

`build.py --no-mask` 不遮盖姓名、地址和单号，用来在存放工单的机器上和以前的结果逐字比对，这样的文件不要外传。

## 每一步做什么

1. **还原到提单时**（`filed_view.py`）：标题、描述、环境按变更历史退回原样；评论和附件名只留提单人 24 小时内加的，而且早于第一个修复迹象（代码链接、状态变成已修复等）；代码链接抹掉。
2. **定答案**（`owners.py`）：修复改了哪些文件，就归这些文件的团队；查不到归属或没有修复记录，按问题所属领域定。
3. **筛单**（`build.py`）：没有修复记录的单，去掉没关的、被拒的、不是缺陷的、正文太短的，也不带评论。答案不在候选团队里的单，不管有没有修复记录都去掉。
4. **去重和分组**（`build.py`、`prompts.py`）：没有修复记录的单，和评测单共有一半以上文字、或标成重复的，去掉；有修复记录的单（包括和评测单由同一个提交修好的）不自动去掉，单号列在 `summary.json` 里，由人决定要不要标 `blank`。训练单之间相近的、同一个提交修好的，归一组。
5. **相似旧单**（`prompts.py`）：每张单配最多 5 张最相似的旧单，只从提单前已解决、不同组的单里选，写明当时是哪个团队修的。旧单很短时，引用的那行后面会带上一段答题格式，原来训练的模型就是这样训的，所以没改。
6. **遮盖**（`mask.py`）：口令、姓名、邮箱、账号、内网地址、机器名、序列号、单号换成 `[NAME]` 这样的占位。

## 输出

- `train.parquet`：`prompt`（一条 user 消息）、`reward_model.ground_truth`（JSON 字符串，`owners` 是正确团队，`candidates` 是候选）、`extra_info`（行号和组号）。
- `test.parquet`：测试文件，列和训练文件一样，见下一节。
- `train_keys.tsv`、`test_keys.tsv`：行号对单号，不要外传。
- `summary.json`：各步去掉多少张、为什么，要人看一眼的是哪些单。里面有单号，`build.py` 也会把它打印到屏幕上，同样不要外传。

训练文件按行号抽单，所以事后要去掉某张单时用 `holdout.tsv` 的 `blank`：那一行留着，内容换成一句占位，`owners` 为空，其余行的位置不变。

## 测试文件怎么来

在 `holdout.tsv` 里把留作评测的单标成 `test`，再跑一次 `build.py`，就会同时得到 `test.parquet`：

```text
DEMO-9	test	evaluation
```

- 测试单用同一套步骤处理：还原到提单时、定答案、遮盖、拼提示词。
- 它引用的相似旧单只从训练单里选；测试单本身和重复它的单不进训练文件（有修复记录的例外，见上面第 4 步）。
- 没有修复记录的测试单也要过筛选（已关、是缺陷、正文够长），过不了的不会写进去，单号列在 `summary.json` 里。
- 哪些单留作评测由使用者定。建议按团队和难度分层随机抽，抽之前先去掉有相近单的，抽完不再改。

`eval/evaluate.py` 直接读这个文件；它的 `--weights`、`--keep` 里的编号就是这里的行号。

## 要知道的限制

- **遮盖会漏。** 姓名来自 Jira 账号，机器名和特殊写法靠配置里的规则；文件交给没有工单权限的人之前要抽查，并把漏掉的加进配置。
- 现在重新下载，工单内容可能已经变过，结果不会和以前逐字相同。要严格复现，用保存下来的训练文件。
- 没有修复记录的单，答案来自领域归属，比有修复记录的弱。
- 换 `numpy` 版本可能让相似度并列的旧单换位置。
