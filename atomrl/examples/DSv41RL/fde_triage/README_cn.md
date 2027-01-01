# 用 DeepSeek-V4.1-Flash 给缺陷工单分派团队

[English](README.md)

一张新工单进来，模型读标题、描述和几张相似的旧工单，回答该由哪个团队处理。

这个目录是一套完整的复现方案：从工单系统取数据、做成训练文件、训练、起服务、评测，每步都有命令。不需要用过 AtomRL。

训法有两种，用同一份数据：

| | LoRA | 全参数 |
|---|---|---|
| 训什么 | 第 20–39 层上秩 32 的适配器，含路由专家 | 语言模型的全部参数；路由器、索引器、Engram 表、视觉部分和草稿层不训 |
| 机器 | 1 台，8 张 MI355X | 2 台，每台 8 张 MI355X |
| 训练数据 | 2,708 张已解决的工单，参加训练的 2,693 张 | 同一份 |
| 学习率 | 3e-5 | 1e-6 |
| 随机种子 | 10086 | 20086 |
| 产物 | 一个 3.5 GB 的文件 | 1.34 TB 的模型目录 |
| 每步用时（中位数） | 24 秒 | 60 秒 |

**第一次用，建议先跑 LoRA**：一台机器就够，产物小，步骤也少。

## 结果

首选准确率：每张工单只答一次，第一个答案就对的比例，按各类工单的实际占比加权。

| | 去掉信息不够的工单后，591 张（主要口径） | 全部 677 张 |
|---|---|---|
| 未训练 | 87.9% | 78.5% |
| LoRA | 88.9% | 79.6% |
| 全参数 | **90.7%** | **81.6%** |
| Claude Opus 5.6，参照 | 93.6% | 83.4% |

四个模型用同一套提示词。Opus 每张工单答 4 次，其余三个各答 16 次，都按单次作答取平均。在 591 张上，全参数比未训练高 2.8 个百分点（95% 误差范围 +1.3 到 +4.4），比 Opus 低 2.9 个百分点（−5.5 到 −0.4）。

**测试集去掉了信息不够的工单。** 我们从 677 张没参加过训练的工单开始，去掉了 86 张：只看提单时已有的内容，我们试过的五个模型没有一个能答对。

**从头再训一遍的结果**：用这个目录里的代码和现成的训练文件，两种训法各从头训了一遍。591 张上和上表的差都在事先定好的 1 个百分点以内：

| | 591 张，从头训 | 上表 | 677 张，从头训 | 上表 |
|---|---|---|---|---|
| LoRA | 89.1% | 88.9% | 79.7% | 79.6% |
| 全参数 | 91.2% | 90.7% | 82.0% | 81.6% |

每种训法都是一个种子训一次，每张工单答 8 次、答两遍取平均。条件和原来很接近，但不完全一样：训练和测试的文字都遮盖了个人信息，参加训练的是 2,671 张，原来是 2,693 张。这个范围只用来看代码能不能得出差不多的数，不说明这次比原来训得好，也不衡量比未训练高多少；未训练的模型这次没有重测。两列读回答的程序略有不同，对从头训的数影响不超过 0.4 个百分点。

**从重新下载开始的结果**：下面这条路也用 LoRA 走过一遍：用 Jira 账号下载工单，清洗，训练，再用整理好的测试集评测。591 张上是 89.4%，在同一个范围里（87.9% 到 89.9%）。这只说明水平接近：只训了一次、一个种子，而且和上面两次一样，不衡量比未训练高多少。读回答的程序和上面从头训的一样，对这个数的影响也是约 0.4 个百分点。少数账号看不到的工单被跳过。和现成的训练文件比，逐字相同的提示词约四成，其余大多是因为遮盖用的清单不同；取工单的顺序也不同。底座和 Megatron 用的是机器上已有的；全参数没有用新下载的数据训过。

> 第一张表和下面的分派表，用的都是原来两次训练出的模型。分派表在更新的分派流程上重新测过，模型没有变。

## 放进分派流程，工单能不能到对的团队

首选准确率只看第一个答案。实际分派时，流程会把工单发给一个或几个团队，由各团队的自动检查来认领。我们用历史工单回放了这个流程：模型的回答和原有规则一起决定发给谁，再看正确团队有没有收到。

| 正确团队收到工单的比例 | 641 张 |
|---|---|
| 只用原有规则 | 56.1% |
| 规则 + 未训练的模型 | 89.1% |
| 规则 + LoRA | 90.3% |
| 规则 + 全参数 | **91.3%** |
| 规则 + Claude Opus 5.6，参照 | 92.0% |

- 加上全参数模型，比只用规则高 35.2 个百分点（95% 误差范围 +31.2 到 +39.2），比加未训练的模型高 2.1（+1.3 到 +3.1）；和加 Opus 分不出高低（−0.7，−1.9 到 +0.5）。
- **测的是 2027 年 1 月 1 日版本的分派流程。** 新的只是规则：供流程判断用的每张工单的材料，是 2026 年 12 月 21 日记下的，没有重新收集。这份 README 以前写的是 90.9%，用的是 12 月 21 日的版本、469 张工单。两个数不能直接比：现在能派到的团队多了，规则改了，模型和规则的接法也改了。
- **去掉了不能自动调度的团队。** 677 张里有 36 张，在我们测试的那个版本里，负责它们的团队没有自动检查，流程没法把工单派过去，所以没有计入。按实际占比，它们是 5.0%。如果不去掉，只用规则是 54.2%，加全参数模型是 87.9%，加 Opus 是 88.5%。
- 这里只按团队去掉。所有模型都答不对的工单仍然计入，这一点和上面的 591 张不同。
- “收到”不等于第一个就派对：加上全参数模型后，平均每张工单会发给 2.06 个团队；只用规则是 1.05 个。
- **用整理好的训练文件从头再训的两个模型**，同样回放是全参数 91.4%、LoRA 90.0%，和上表的差都在事先定好的 1 个百分点以内。各只有一个种子；用的是评测时存好的回答，没有重新问模型。这不说明比原来的好。
- 这是历史工单的回放，不是线上结果。分派流程的代码不在这个目录里。
- **有两个团队不在模型的范围内。** 它们的工单没有用于训练，模型也不会给出这两个团队。规则对它们的检查始终保留；规则把它们排在第一时，也会再问模型，加上模型给的团队。这样的工单有 43 张，按实际占比是 7.9%，都属于别的团队；如果这些单不问模型，91.3% 会是 84.6%。测试工单里没有真正属于这两个团队的单，所以这类单的效果没有测过。

## 怎么用

全流程是四步：从 Jira 下载工单，清洗成训练文件，训练，评测。

| | AMD 内部，能登录我们的集群 | 其他人 |
|---|---|---|
| 下载和清洗 | 用自己的 Jira 账号，清洗配置是现成的 | 连自己的工单系统，自己写配置 |
| 测试集 | 用现成的 677 张，能和上面的表直接比 | 用自己留出的工单 |
| 能得到什么 | 目标是和上表相差不超过 1 个百分点 | 同样的训法，数不能和上表比 |

**内部同事**：清洗配置、测试集、整理好的训练文件和两台机器的站点文件都准备好了，在集群共享盘上，路径见 [issue 5788](https://github.amd.com/PFO/codegen-infra/issues/5788)。它在内部仓库里，要有权限才能看；打不开就问本 PR 的作者。里面的说明把路径都填好了。

```bash
export TRIAGE=<issue 5788 里的路径>
(cd $TRIAGE && sha256sum -c SHA256SUMS)
```

先做下面“LoRA，从数据到评测”的第 0 步，再按顺序做：

```bash
# 1. 下载：用自己的 Jira 账号，只读，约 2.5 小时。中断了重跑同一条命令，已有的会跳过。账号看不到的工单会报 HTTPError 404，
#    退出码是 1，属正常，接着做第 2 步，清洗会跳过它们
export JIRA_USER=<账号邮箱> JIRA_TOKEN=<口令>
python3 $EX/data/fetch.py --config $TRIAGE/data_config/config.yaml --out $DATA_ROOT/data/triage/tickets
# 2. 清洗：得到 $DATA_ROOT/data/triage/train.parquet
python3 $EX/data/build.py --config $TRIAGE/data_config/config.yaml --tickets $DATA_ROOT/data/triage/tickets \
  --out $DATA_ROOT/data/triage
```

3. **训练、起服务**：照下面 LoRA 的第 2 到 4 步，或者全参数的第 1 到 5 步，命令不变。全参数要把训练文件拷到两台机器的同一路径。
4. **评测**：用现成的测试集，和上表同一口径：

```bash
# 591 张
python3 $EX/eval/evaluate.py $TRIAGE/test.parquet --url http://127.0.0.1:30000/v1 --out answers.jsonl \
  --weights $TRIAGE/weights.json --keep $TRIAGE/keep591.txt
# 677 张：同一份回答重新算分，不用再问模型
python3 $EX/eval/evaluate.py $TRIAGE/test.parquet --score answers.jsonl --weights $TRIAGE/weights.json
```

**已经整理好的数据可以直接用。** 不想下载和清洗，就跳过前两步，把 `$TRIAGE/train.parquet` 拷成 `$DATA_ROOT/data/triage/train.parquet`。工单内容会改，重新下载得到的文件和它不会逐字相同；要尽量接近上表，用这一份。

算复现成功：591 张上，LoRA 在 87.9%–89.9%，全参数在 89.7%–91.7%。

**只想用模型、不训练**：训好的全参数模型也在共享盘上，里面的说明有启动命令。

## 复现到了什么程度

- **已经核对过**：数据和种子相同时，这里的代码和原来的训练代码每一步都一致，包括取哪 32 张工单、输入的 token、在哪些位置算损失。两种训法都逐步比过，各 88 步。这是把两份代码都放在 CPU 上跑出来比的；和当时训练日志里每步的计数也对得上。
- **在 GPU 上跑过的**：两种训法都能训、能保存，全参数的两半权重能导出成一个模型。用原来的数据和种子，头 3 步的损失和原训练日志里的四位小数完全相同。转 BF16 得到的权重和原来用的那份相同。未训练的模型、LoRA、导出的全参数模型都能起服务。
- **从头训过的**：LoRA 和全参数，都训满 88 步并评测，见“结果”。
- 本页的用时和显存来自原来那两次训练。那时代码版本更早，训练途中还带验证。从头训的这两次途中不验证：LoRA 每步 10 秒（中位数），连加载和保存一共 20 分钟；全参数每步 60 秒，一共 96 分钟。

## 它学的是什么

提示词要求模型用 JSON 回答，最合适的团队排第一。训练时，在提示词后面接上回答的固定开头，再接正确团队的名字：

```text
<提示词> </think>{"ranking":["<正确团队>
                             ^^^^^^^^^^ 只在这几个 token 上算损失
```

- 每步取 32 张工单，更新一次参数，共 88 步，约等于把数据过一遍。
- 训练不教思考过程。训好的模型仍然先思考，再给答案。
- 只有“正确团队恰好一个”的工单参加训练。

模型加载、多机并行、优化器和专家参数的更新，都直接用 AtomRL 原来的。每步的梯度会裁剪到范数 1.0：全参数训练每一步都会裁到，LoRA 很少。

## 要准备什么

**代码和镜像**

- 本分支的完整检出。里面的 ATOM 会盖住镜像自带的那份。
- 用两台机器时，检出放在两台的本地盘，路径一样，不要放网络盘的家目录：容器用 root 读它，网络盘常常不让 root 读。要从第三台机器起 `run.sh`，那台也放一份检出，并加 `--atom-src <节点上的检出>` 和 `--atomrl-src <节点上的检出>/atomrl`。
- 训练镜像：`rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b`。
- 服务镜像：`rocm/atom-dev:nightly_202612281448`，在 GPU 上验证过：未训练的模型、LoRA、导出的全参数模型都起得来。训练镜像起不了服务，见“常见问题”第 1 条。

- 宿主机上要有 docker 和 Python 3；Python 要装 `pyyaml`、`pyarrow`、`numpy`、`scipy`。

**模型**

- DeepSeek-V4.1-Flash 的 1214 版，511 GB。在 Hugging Face 上公开，不用申请：

  ```bash
  pip install -U huggingface_hub
  hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
    --local-dir $DATA_ROOT/models/DeepSeek-V4.1-Flash
  ```

- 核对版本：`model.safetensors.index.json` 的 sha256 应为 `defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e`。版本不同，结果不能和这里比。

**每台机器**

| | LoRA | 全参数 |
|---|---|---|
| 显存（PyTorch 占用的峰值） | 每张卡 201 GB | 每张卡 240 GB |
| 主机内存 | 约 140 GB | 实测用掉约 1.3 TB；启动检查要求可用 2 TB |
| 本地盘 | 适配器 3.5 GB | 另要 1.33 TB 放转换后的模型；训练时 1.1 TB 放优化器状态，0.55 TB 放训练后的权重 |
| 网卡 | 不需要 | 两台之间要 RDMA |

全参数训练后还要导出，盘的用量见 [`REPRODUCE.md`](REPRODUCE.md)。

## LoRA，从数据到评测

除非另外说明，命令都在检出的根目录执行。`$DATA_ROOT` 用来放模型、数据和日志。

**第 0 步：准备环境（只做一次）**

```bash
export DATA_ROOT=/data/atomrl
export EX=atomrl/examples/DSv41RL/fde_triage
export IMAGE=rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261209b

# 打过补丁的 Megatron-Core。脚本会自己起一个容器
bash atomrl/examples/DAPO/dsv41/megatron/build_megatron_dsv4.sh $DATA_ROOT/megatron_dsv4
```

再把模型放到 `$DATA_ROOT/models/DeepSeek-V4.1-Flash`。

**第 1 步：下载和清洗数据**

先写好配置，说明站点地址、团队和代码仓库的归属，以及要用哪些工单。写法见 [`data/README_cn.md`](data/README_cn.md)，那里也有不连工单系统就能跑的样例。

```bash
export JIRA_USER=<账号邮箱> JIRA_TOKEN=<口令>     # 只读权限就够
python3 $EX/data/fetch.py --config config.yaml --out $DATA_ROOT/data/triage/tickets
python3 $EX/data/build.py --config config.yaml --tickets $DATA_ROOT/data/triage/tickets \
  --out $DATA_ROOT/data/triage
```

得到 `$DATA_ROOT/data/triage/train.parquet`。数据来自别处也可以，只要做成同样的格式：[`data/FORMAT.md`](data/FORMAT.md)。

现在重新下载，工单内容可能已经变过，不会和当时逐字相同。原来的训练文件是真实工单，不公开；内部同事用的配置和整理好的训练文件，见上面“怎么用”。

**第 2 步：用编造的样例走通训练**

只训 3 步，不保存任何东西。目的是确认镜像、模型和显卡都没问题。

```bash
bash atomrl/examples/run.sh prepare dsv41-flash-triage-lora-1node --atom-src "$PWD"
bash atomrl/examples/run.sh dsv41-flash-triage-lora-1node --atom-src "$PWD"
```

**第 3 步：训练**

```bash
bash atomrl/examples/run.sh dsv41-flash-triage-lora-1node --atom-src "$PWD" --full \
  --env TRAIN_FILE=$DATA_ROOT/data/triage/train.parquet
```

结束时，日志里有 `label SFT: step 88 saved in …`，后面就是保存的目录，里面是 `adapter.safetensors`。日志在 `$DATA_ROOT/logs/`。

**第 4 步：起服务**

```bash
export SERVE_IMAGE=rocm/atom-dev:nightly_202612281448
export ADAPTER=<第 3 步保存的目录>/adapter.safetensors
docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -v "$PWD":/opt/atomrl/ATOM -v $DATA_ROOT:$DATA_ROOT -e RL_ROOT=/opt/atomrl \
  -e MODEL=$DATA_ROOT/models/DeepSeek-V4.1-Flash -e ADAPTER \
  --entrypoint bash $SERVE_IMAGE /opt/atomrl/ATOM/$EX/eval/serve.sh
```

出现 `adapter …: 15720 tensors written` 就是适配器装好了。服务地址是 `http://127.0.0.1:30000/v1`，接口和 OpenAI 的一样。

**第 5 步：评测**

另开一个终端。测试文件的格式和训练文件一样，里面的工单不能参加过训练。

```bash
python3 $EX/eval/evaluate.py test.parquet --url http://127.0.0.1:30000/v1 --out answers.jsonl
```

每张工单问 8 次，输出“单次作答时，第一个答案就对”的比例。

要和“结果”那张表比，得再加两个参数：`--weights` 给出每张工单的权重（按实际占比加权），`--keep` 给出保留的 591 张名单。两个都不加，得到的是测试文件里全部工单的简单平均，不能和表里的数比。

想看训练带来多少提升，去掉第 4 步的 `-e ADAPTER` 再起一次服务，同样评一遍，就是未训练模型的数。

测试文件也由第 1 步的 `build.py` 生成：在配置的留出名单里把工单标成 `test`，就会多写一份 `test.parquet`，做法见 [`data/README_cn.md`](data/README_cn.md)。

## 全参数，从转换到评测

两台机器，每台 8 张卡。先做完上面的第 0 步和第 1 步（环境、模型、训练数据）；环境、模型和训练文件要在两台机器的同一路径都有。

**第 1 步：把模型的专家权重转成 BF16（两台都要有）**

发布的模型里，路由专家是 FP4；训练要用 BF16。用一张卡转一次，得到 1.33 TB，再拷到另一台的同一路径：

```bash
docker run --rm --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -v "$PWD":/opt/atomrl/ATOM -v $DATA_ROOT:$DATA_ROOT -e PYTHONPATH=/opt/atomrl/ATOM:/app/aiter-test \
  --entrypoint python3 $IMAGE /opt/atomrl/ATOM/atomrl/examples/DSv41RL/tools/convert_bf16_experts.py \
  $DATA_ROOT/models/DeepSeek-V4.1-Flash $DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts
docker run --rm -v "$PWD":/opt/atomrl/ATOM:ro -v $DATA_ROOT:$DATA_ROOT --entrypoint python3 $IMAGE \
  /opt/atomrl/ATOM/$EX/eval/export_fullparam.py bundle $DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts > /dev/null
```

怎样算对：转换以 `done` 结尾；第二条命令核对每个文件的大小，什么都不打印。

**第 2 步：写站点文件，先用样例跑 3 步**

照 [`../site.2node.example.yaml`](../site.2node.example.yaml) 写一份 `site.yaml`：两台机器的地址、网卡、RDMA 设备，还有 `OPTSTATE_DIR`。`OPTSTATE_DIR` 要在每台的本地 NVMe 上，路径相同，并且写进 `mounts`。

```bash
bash atomrl/examples/run.sh prepare dsv41-flash-triage-fullparam-2node --site site.yaml --atom-src "$PWD"
# 两台不共享 DATA_ROOT 时，把 $DATA_ROOT/data/triage/sample.parquet 拷到另一台的同一路径
bash atomrl/examples/run.sh dsv41-flash-triage-fullparam-2node --site site.yaml --atom-src "$PWD"
```

怎样算对：每台的启动检查都通过，日志里有 3 行 `label SFT: rows=32 …`。这一步不保存权重。

**第 3 步：正式训练，88 步**

```bash
bash atomrl/examples/run.sh dsv41-flash-triage-fullparam-2node --site site.yaml --atom-src "$PWD" --full \
  --env TRAIN_FILE=$DATA_ROOT/data/triage/train.parquet
```

怎样算对：日志最后有 `label SFT: step 88 saved in …`。权重一台存一半，在各自的 `OPTSTATE_DIR/trained-<日志名>` 里：一台是 `rank00` 到 `rank07`，另一台是 `rank08` 到 `rank15`，每台约 0.55 TB。

**第 4 步：拷到一台，检查，导出**

容器用 root 存的权重，所以拷的时候要 `sudo`。把两台的目录放到同一台，例如 `$DATA_ROOT/trained/node0` 和 `node1`。导出在训练镜像里做，只用 CPU：

```bash
run_export() { docker run --rm -v "$PWD":/opt/atomrl/ATOM:ro -v $DATA_ROOT:$DATA_ROOT --entrypoint python3 $IMAGE \
  /opt/atomrl/ATOM/$EX/eval/export_fullparam.py "$@"; }
BASE="--base $DATA_ROOT/models/DeepSeek-V4.1-Flash-bf16experts"
RANKS="--ranks $DATA_ROOT/trained/node0 --ranks $DATA_ROOT/trained/node1"
run_export check $BASE $RANKS
run_export export $BASE $RANKS --out $DATA_ROOT/models/triage-fullparam
```

怎样算对：`check` 说两半能拼成一个模型；`export` 以 `EXPORT DONE` 结尾，得到 1.34 TB 的模型目录。输出和转换后的模型要在同一个盘上；不在同一个盘，就给 `export` 加 `--link copy`。导出约 6 分钟。

**第 5 步：起服务**

和 LoRA 的第 4 步一样，只换模型，去掉适配器。要用 8 张卡。

```bash
docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -v "$PWD":/opt/atomrl/ATOM -v $DATA_ROOT:$DATA_ROOT -e RL_ROOT=/opt/atomrl \
  -e MODEL=$DATA_ROOT/models/triage-fullparam \
  --entrypoint bash $SERVE_IMAGE /opt/atomrl/ATOM/$EX/eval/serve.sh
```

怎样算对：日志里有 `bf16_dense: … tensors into … BF16 linears`，`curl http://127.0.0.1:30000/v1/models` 有回答。

**第 6 步：评测**

和 LoRA 的第 5 步是同一条命令：

```bash
python3 $EX/eval/evaluate.py test.parquet --url http://127.0.0.1:30000/v1 --out answers-fullparam.jsonl
```

中断了怎么接、怎么换种子，见 [`REPRODUCE.md`](REPRODUCE.md)。

## 怎么知道训练正常

日志里每步有一行：

```text
label SFT: rows=32 nll=… p=… tokens=…
```

- `nll` 是每张工单的平均损失，越低越好。
- `p` 是模型给正确团队的平均概率，越高越好。

原来的两次训练里，开头 5 步和最后 5 步的平均 `nll`，LoRA 从 1.10 降到 0.58，全参数从 1.00 降到 0.46。每步只有 32 张工单，单步的数上下跳动是正常的。

第 1 步要编译内核，会慢很多：LoRA 约 3 分钟，全参数 5 到 7 分钟。全参数接下来的两步里，有一步约 2 分钟。

## 常见问题

1. **起服务时报 `cannot import name 'mla_sparse_prefill_v41_fused'`。** 训练镜像里的 AITER 太旧，配不上本分支的 ATOM。请用“要准备什么”里的服务镜像。训练不受影响，因为训练不启动 ATOM。
2. **报 `prompts are longer than policy.max_prompt_length`。** 有提示词超过 8,192 个 token。请缩短，或者把那几行改成占位行（做法见 [`data/FORMAT.md`](data/FORMAT.md)）。程序不会自动截断，因为那会切掉提示词的结尾。
3. **训练中断了。** 不能接着跑，要从头来。
4. **全参数训练的第 1 步卡很久。** 这一步要锁定 1.1 TB 主机内存。如果系统缓存里全是刚读过的大文件，就要等它们慢慢腾出来。启动脚本会清掉模型文件的缓存；刚拷过别的大文件，请先清掉。启动检查会打印每个插槽真正空闲的内存。
5. **两台机器连不上，或者很慢。** 网卡名和 RDMA 设备名写在站点文件里，两台要一致；网卡厂商的用户态驱动要挂进容器。样例是 [`../site.2node.example.yaml`](../site.2node.example.yaml)。
6. **转换 BF16 模型时中断了。** 重跑前要先检查有没有写了一半的文件，见 `REPRODUCE.md` 第 2 步。

## 目录里有什么

| 路径 | 内容 |
|---|---|
| [`REPRODUCE.md`](REPRODUCE.md) | 复现方案：两种训法的逐步命令，每步怎样算对（英文） |
| [`data/`](data/README_cn.md) | 从工单系统到训练文件的脚本、文件格式、编造的样例 |
| `configs/` | 两种训法的配置 |
| `train/` | 启动脚本、启动前检查、训练代码 |
| `eval/` | 导出模型、起服务、评测打分 |
| `examples.yaml` | 让 `examples/run.sh` 认识这两个例子 |
| `tests/` | 不需要显卡的测试：`cd atomrl && python3 -m pytest examples/DSv41RL/fde_triage/tests` |

目录里的样例都是编造的，和真实工单无关。
