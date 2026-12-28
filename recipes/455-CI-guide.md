# 455-CI 测试指南

455（gfx1250）CI 的执行手册：测哪些模型、用哪个镜像、怎么跑、记录哪些数字、怎么出报告。各模型的命令放在同目录的 [`455-CI-recipe.md`](455-CI-recipe.md)，本文件只规定流程和口径。

**目的**：暴露热点模型在 ATOM main + aiter main 上的支持度和覆盖度，也就是能不能跑起来、精度对不对、性能是多少。所以只用 main，依赖也跟着 main 走。跑挂本身就是结果，要如实记录。

**每周两场测试，两场都测全部 8 个模型**：周六测 GSM8K 精度和性能，周三只测 GSM8K 精度。每场开测前都用当时的 ATOM main 和 aiter main 构建自己的镜像，每场出一份报告：

| 场次 | 时间 | 机器 | 测什么 | 镜像 |
|---|---|---|---|---|
| 周末验证 | 每周六 10:30–22:30，12 小时 | 2 个节点：e15-06、e15-07 | 8 个模型的 GSM8K 精度和性能 | 开测前按 §2 构建本场镜像：在上一场的 CI 镜像上装好当时的 ATOM main 和 aiter main，推成 `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-<场次日期>` |
| 周中验证 | 每周三 17:30–22:30，5 小时 | 2 个节点：e15-06、e15-07 | 8 个模型的 GSM8K 精度，不测性能 | 同上：开测前按 §2 构建本场镜像 |

- 每场按 §3 逐个模型测，每个模型先测 GSM8K 精度、再测性能。跑挂了就记下核心 error log，接着测下一个模型。机器挂了不算跑挂：告诉 user，等 user 重启恢复机器后接着测没测完的（§3.6）。
- **跑挂或大幅回退不能只报问题，每个都要给出说法**（§3.7）：按顺序找已经在修的公开 PR；没有就自己修好、验证、开 PR；修不了就写好复现文档。
- **每测完一个模型，就把它的精度和性能数据推到 `455-CI` 分支**（§3.5），不攒到最后。数据按 §4 记录，历史数据都留在 `recipes/455-CI/` 里。
- **每场的结果记在 `recipes/result/<YYYYMMDD>-result.md`**（§5）：镜像和环境、跑出来的结果、发现、说法、跑挂的 error log 都在里面。测完一个模型就更新一次（§3.5），全部测完再补上图和说法、生成最终版，最后给出这个 md 文件的路径（§5.6）。格式见 [`result/example.md`](result/example.md)。
- **每场开测前都构建镜像**（§2），装上当时的 ATOM main 和 aiter main。可以在上一场的 CI 镜像上构建，但不能直接拿上一场的镜像来测。构建失败时，这一场都记 N/A（§2.1）。

**前置条件**：

- docker 已登录，且对 `rocm/fw-bringup-mlperf` 有 push 权限。账号和 token 找负责人要。token 不要出现在命令行上（会留在 shell history 和进程列表里），也不要写进脚本或这个仓库（455-CI 分支是公开的）：

  ```bash
  read -rs DOCKERHUB_TOKEN && echo "$DOCKERHUB_TOKEN" | docker login -u <账号> --password-stdin
  ```

- 测试机能访问 GitHub 和 PyPI。
- 对 `ROCm/ATOM` 的 `455-CI` 分支有 push 权限。开测前在每个测试节点上 clone 这个分支，镜像信息（§2.4）、每个模型的数据（§3.5）和报告（§5.6）都提交到这里：

  ```bash
  git clone --branch 455-CI --single-branch git@github.com:ROCm/ATOM.git atom-455-ci
  CI_DIR=$PWD/atom-455-ci/recipes/455-CI
  ```

## 1. 测试矩阵

| 场景 | 模型 | slug | 规模 | GPU 数 | 并发 | 时长 |
|---|---|---|---|---|---|---|
| MLPerf Endpoint | DeepSeek R1 | `deepseek-r1` | 1 tray x 1P4G | 4 | 64、4 | 10 min |
| MLPerf Endpoint | DeepSeek-V4.1-Flash | `deepseek-v4.1-flash` | 1 tray x 1P4G | 4 | 64、4 | 10 min |
| MLPerf Endpoint | Kimi-K3 (2.8T) | `kimi-k3` | 2 node, 2 tray x 1P4G | 8 | 64、4 | 10 min |
| MLPerf Endpoint | Qwen3.6-35B-A3B | `qwen3.6-35b-a3b` | 1 tray x 1P4G | 4 | 64、4 | 10 min |
| 8K/1K | DeepSeek-V4-Pro | `deepseek-v4-pro` | 1 tray x 1P4G | 4 | 64、4 | — |
| 8K/1K | GLM-5.2 | `glm-5.2` | 1 tray x 1P4G | 4 | 64、4 | — |
| 8K/1K | MiniMax-M3 (428B) | `minimax-m3` | 1 tray x 1P4G | 4 | 64、4 | — |
| 8K/1K | Qwen-3.8 Flash | `qwen-3.8-flash` | 1 card | 1 | 64、4 | — |

- **DeepSeek R1 的权重固定用 [`amd/Deepseek-S3_sq_a05_v2_mlperf6_1`](https://huggingface.co/amd/Deepseek-S3_sq_a05_v2_mlperf6_1)**，即 MLPerf v6.1 closed division 的 Quark MXFP4 权重。不要换成其他 DeepSeek R1 checkpoint，换了数字就和历史对不上。
- **GPU 数**是每卡吞吐的分母：1 tray x 1P4G 为 4 张，2 tray 为 8 张，1 card 为 1 张。
- **slug** 用作目录名，以及 `perf.csv`、`accuracy.csv` 的 `model` 列。定下来就不要改，否则新旧数据对不上。
- **Qwen 从 2026-12-04 起测 Qwen3.6-35B-A3B**（MLPerf Endpoints 官方支持的模型，4 卡），slug 是 `qwen3.6-35b-a3b`。之前测的 Qwen3.5-35B-A3B（1 张卡 TP1）的数据留在 `qwen-35b-a3b` 下，两者不比。报告工具在 Qwen3.6 有结果之前的场次仍列 Qwen3.5（`tools/ci455_data.py` 的 `REPLACES`），重建旧报告不会少这一行。
- **两场都测全部 8 个模型**：周六每个模型先测 GSM8K 精度（§3.3），再按它的场景测表里的性能；周三每个模型只测 GSM8K，不测性能。场景只决定性能怎么测（MLPerf Endpoint 或 8K/1K）。
- 8K/1K 的输入输出长度、请求数等参数以 recipe 为准。

## 2. 准备本场镜像（每场开测前一次）

### 2.1 规则

- **每场都建**：周六、周三开测前都用当时的 ATOM main 和 aiter main 建一个新镜像，不直接拿上一场的镜像来测，这样每场测的都是当时的 main。
- **base 默认用上一场的 CI 镜像**（`gfx1250-atom-ci455-<上一场日期>`）：在它上面重装当时的 ATOM main 和 aiter main。ROCm、torch、triton、mori 等底层和上一场相同，两场之间的差异只来自 ATOM 和 aiter。没有上一场的镜像、它 pull 不下来或明显有问题，或者底层需要更新时，改用 `gfx1250-atom-<YYYYMMDD>` 系列里最新的纯日期 bring-up 镜像（例如 `gfx1250-atom-20261111`），并在 Findings 里写明换了 base。用的哪个 base 都记进 `image.json` 的 `base_image`。
- **只重装 ATOM 和 aiter，且只用 `ROCm/ATOM` 和 `ROCm/aiter` 的 `main`。** 不 checkout 私有分支或 PR，不 cherry-pick，不打 patch。base 里自带的补丁（如 `/app/endpoints-recipe-*/patches`）也不用。
- **其他组件保持 base 原样**（torch、triton、mori 等），只有 ATOM / aiter main 自己锁定版本的依赖跟着 main 走。例如 aiter main 锁定 `flydsl==0.5.0`，base 里的版本不同时，安装会把它换掉。这正是本 CI 要暴露的状态：不要手动换回，把变化记进 `image.json` 的 `dependency_changes`（§2.4）。
- **构建失败**（clone、安装或 import 不通过）时，这一场的所有模型都记 N/A，error 写构建的核心报错。要重建先和负责人确认。不要改用私有分支凑合，也不要拿上一场的镜像凑合。
- **构建时机器挂了不算构建失败**：按 §3.6 告诉 user。恢复后先 `docker rm -f ci455-build-${DATE}`，再从 §2.2 重新来；§2.2 的同名检查会说明本场镜像是不是已经推上去了。

### 2.2 选 base、命名和同名检查

先定义查远端 tag 的函数，后面选 base 和查同名都用它：

```bash
# 输出 present 或 absent；查询本身失败（未登录、网络问题）时返回非 0
remote_tag_state() {
  local out
  if out=$(docker manifest inspect "$1" 2>&1); then echo present; return 0; fi
  if grep -q "no such manifest" <<<"$out"; then echo absent; return 0; fi
  echo "查询失败：$out" >&2; return 1
}
```

只有输出 `absent` 才算远端没有。`unauthorized` 之类的查询失败不能当成"不存在"，否则可能覆盖别人的镜像。

**选 base**：从今天往前找 7 天，取第一个存在的上一场 CI 镜像 `gfx1250-atom-ci455-<日期>`。要换新的 bring-up base（§2.1）时，把 `KIND=ci455-` 改成 `KIND=`，找的就是纯日期 tag。

```bash
KIND=ci455-                              # 换新的 bring-up base 时改成 KIND=
BASE_IMAGE=""
for i in $(seq 0 7); do
  d=$(TZ=Asia/Shanghai date -d "-$i day" +%Y%m%d)
  state=$(remote_tag_state "rocm/fw-bringup-mlperf:gfx1250-atom-$KIND$d") || break    # 查询失败：先解决登录或网络
  if [ "$state" = present ]; then BASE_IMAGE=rocm/fw-bringup-mlperf:gfx1250-atom-$KIND$d; break; fi
done
echo "BASE_IMAGE=${BASE_IMAGE:-没找到，停下来通知负责人}"
```

**命名**：新镜像叫 `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-<YYYYMMDD>`，日期取构建当天（北京时间，也就是场次日期），例如周六 `gfx1250-atom-ci455-20261114`、周三 `gfx1250-atom-ci455-20261118`。

- **不用 `gfx1250-atom-<YYYYMMDD>`**：那是大家每天出镜像的格式（还有 `-dsv41`、`-dsv4pro` 等后缀），周六很容易撞名。`ci455` 只给本 CI 用，现有的 tag 里都没有。
- **同一场重建**要先经负责人同意，tag 末尾加 `-r2`、`-r3`。
- **不另开新仓库**：往 org 里推一个不存在的仓库会自动创建它，可见性取决于 org 的默认设置，可能是公开的。

**同名检查**：开始构建前查一次，push 前再查一次。

```bash
DATE=$(TZ=Asia/Shanghai date +%Y%m%d)
NEW_IMAGE=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-${DATE}
remote_tag_state "$NEW_IMAGE"
```

| 结果 | 处理 |
|---|---|
| `absent` | 继续 |
| `present`，带 `com.amd.ci455.date` label | 455-CI 当天已经推过：不重建、不重推，直接用它测；commit 以它的 label 为准 |
| `present`，不带这个 label | 别人的镜像：停下来通知负责人，不覆盖，也不自行改名 |
| 查询失败 | 先解决登录或网络问题，再查 |

查远端镜像的 label：

```bash
docker buildx imagetools inspect "$NEW_IMAGE" --format '{{json .Image.Config.Labels}}'
```

### 2.3 重装 ATOM 和 aiter

在 455 测试机上起构建容器（镜像入口是 `sleep infinity`）：

```bash
docker pull "$BASE_IMAGE"
docker run -d --name ci455-build-${DATE} --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined "$BASE_IMAGE"
docker exec -it ci455-build-${DATE} bash
```

在容器里逐步执行。任何一步报错就停下，按 2.1 的"构建失败"处理：

```bash
# 镜像用的是 Ubuntu 24.04 的系统 Python（PEP 668），不设这个变量 pip 会拒绝安装和卸载。
# 要用环境变量而不是 --break-system-packages 参数：aiter 安装时内部还会再调一次 pip。
export PIP_BREAK_SYSTEM_PACKAGES=1
PKGS='^(atom|amd-aiter|flydsl|triton|torch|transformers) '
python3 -m pip list 2>/dev/null | grep -E "$PKGS" > /tmp/pkgs.before

# base 里的 /app/ATOM 和 /app/aiter 在私有分支上（例如 jiaolyu/duty1111-main-rebase），
# 可能还有未提交的改动：整个删掉，重新 clone
python3 -m pip uninstall -y atom amd-aiter
rm -rf /app/ATOM /app/aiter
git clone -b main https://github.com/ROCm/ATOM.git /app/ATOM
git clone -b main --recursive https://github.com/ROCm/aiter.git /app/aiter

# aiter 按它的 README 安装：沿用镜像里的 Triton；GPU_ARCHS=gfx1250、ENABLE_CK=0 来自镜像 ENV
cd /app/aiter && AITER_USE_SYSTEM_TRITON=1 python3 -m pip install -e .
cd /app/ATOM && python3 -m pip install -e .

# 核对：两个仓库都在 main，没有本地改动，import 正常
for d in /app/ATOM /app/aiter; do
  git -C $d log -1 --date=short --format="$d %H %cd %s"
  git -C $d status --porcelain --untracked-files=no | wc -l    # 必须是 0
done
python3 -m pip show atom amd-aiter | grep -E '^(Name|Version|Editable project location):'
python3 -c 'import atom, aiter; print("import ok")'

python3 -m pip list 2>/dev/null | grep -E "$PKGS" > /tmp/pkgs.after
diff /tmp/pkgs.before /tmp/pkgs.after    # 依赖变化，记进 image.json（§2.4）
rm -rf /root/.cache/atom/* /root/.cache/pip
exit
```

### 2.4 commit 镜像并 push

```bash
ATOM_SHA=$(docker exec ci455-build-${DATE} git -C /app/ATOM rev-parse HEAD)
AITER_SHA=$(docker exec ci455-build-${DATE} git -C /app/aiter rev-parse HEAD)
docker commit \
  --change "LABEL com.amd.ci455.date=${DATE} com.amd.ci455.base_image=${BASE_IMAGE}" \
  --change "LABEL com.amd.ci455.atom=main@${ATOM_SHA} com.amd.ci455.aiter=main@${AITER_SHA}" \
  --change "LABEL com.amd.atom.commit=${ATOM_SHA} com.amd.aiter.commit=${AITER_SHA} image.atom_branch=main image.aiter_branch=main org.opencontainers.image.version=gfx1250-atom-ci455-${DATE}" \
  ci455-build-${DATE} "$NEW_IMAGE"

remote_tag_state "$NEW_IMAGE"          # push 前再查一次，必须是 absent
docker push "$NEW_IMAGE"
docker buildx imagetools inspect "$NEW_IMAGE" | grep -m1 Digest    # 记下 digest，写进报告

# 记下本场镜像的信息，报告的 Environment 从这里读。CI_DIR 见前置条件
mkdir -p "$CI_DIR/runs/$DATE"
NEW_IMAGE="$NEW_IMAGE" BASE_IMAGE="$BASE_IMAGE" ATOM_SHA="$ATOM_SHA" AITER_SHA="$AITER_SHA" \
DIGEST=$(docker buildx imagetools inspect "$NEW_IMAGE" | awk '/^Digest:/ {print $2; exit}') \
ATOM_LOG=$(docker exec ci455-build-${DATE} git -C /app/ATOM log -1 --date=short --format='%cd%x09%s') \
AITER_LOG=$(docker exec ci455-build-${DATE} git -C /app/aiter log -1 --date=short --format='%cd%x09%s') \
DEPS="<2.3 里 diff 出的依赖变化，逗号分隔；没有就留空>" \
python3 - "$CI_DIR/runs/$DATE/image.json" <<'EOF'
import json, os, sys
e = os.environ
def repo(sha, log):
    date, title = (e[log].split("\t", 1) + [""])[:2]
    return {"commit": e[sha], "date": date, "title": title}
json.dump({"image": e["NEW_IMAGE"], "digest": e["DIGEST"], "base_image": e["BASE_IMAGE"],
           "atom": repo("ATOM_SHA", "ATOM_LOG"), "aiter": repo("AITER_SHA", "AITER_LOG"),
           "dependency_changes": [d.strip() for d in e["DEPS"].split(",") if d.strip()]},
          open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
EOF
docker rm -f ci455-build-${DATE}
```

- 第三条 LABEL 覆盖从 base 继承来的同名 label。base 的这些 label 记的是私有分支，不覆盖会误导后来的人。其他继承来的 label（如 `dsv41.atom`）描述的是 base，不是本镜像，以 `com.amd.ci455.*` 为准。
- push 只上传新增的那一层，base 的层远端已经有了。
- `image.json` 不用单独提交，随第一个模型的数据一起推到 `455-CI`（§3.5）。

### 2.5 测试机使用本场镜像

本场的两个节点（周六、周三都是 e15-06、e15-07；Kimi-K3 两个都用）都 pull 同一个本场镜像，开测前先核对：

```bash
NEW_IMAGE=rocm/fw-bringup-mlperf:gfx1250-atom-ci455-<场次日期>    # 本场开测前推的镜像
docker buildx imagetools inspect "$NEW_IMAGE" --format '{{json .Image.Config.Labels}}' | tr ',' '\n' | grep ci455
docker pull "$NEW_IMAGE"
```

能看到 `com.amd.ci455.*` 这几个 label，而且 commit 和 §2.4 记下的一致，才开测。

再在 e15-07 上核对两个节点的开机、驱动加载、驱动模式和 GPU 电压。这一步只读，需要能从这台 ssh 到另一台。输出存进本场目录：

```bash
"$CI_DIR/tools/bootbatch.sh" $(hostname) <e15-06 的主机名> | tee "$CI_DIR/runs/$DATE/nodes.txt"
```

- 结果是 FAIL 也照常测，但要把两台的驱动模式和电压 offset 写进 Findings。两场之间电压或驱动模式变了，性能就不能直接比。
- 如果是开机或驱动加载时间相差太远（FAIL 的前两项），先告诉 user，再测 Kimi-K3。K3 recipe（`455-k3-recipe.md` 的 Host preparation）记录过：开机批次不同的 tray，遇到跨 tray 流量时会一起宕机。
- 阈值：开机相差 30 min（还是占位值），驱动加载相差 60 min（12-02 e15-06+07 相差 31 min 跑得正常，12-04 e15-07+09 相差 1,011 min 两台都挂了），可以用 `BOOT_SPREAD_S`、`LOAD_SPREAD_S` 改。电压不一致只提示（NOTE），不判 FAIL；perf setup 报告写 SKIPPED 或者没有报告，都算原生电压。

### 2.6 调优表检查

镜像推上去之后、开测之前，在任一节点上对比上一场和本场 aiter commit 之间各模型调优行的变化。不用 GPU，只读 CSV，不到 1 分钟。输出存进本场目录，随第一个模型的数据一起推上去（§3.5）：

```bash
cd "$CI_DIR/tools"
[ -d /tmp/aiter-tables ] || git clone -q --filter=blob:none --no-checkout https://github.com/ROCm/aiter.git /tmp/aiter-tables
git -C /tmp/aiter-tables fetch -q origin main
PREV=$(ls -d ../runs/2*/ | grep -v "/$DATE/" | tail -1)      # 上一场的目录
aiter_of() { python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["aiter"]["commit"])' "$1"; }
python3 tuned_table_diff.py /tmp/aiter-tables "$(aiter_of "$PREV/image.json")" "$(aiter_of "../runs/$DATE/image.json")" \
  | tee "../runs/$DATE/tuned_tables.txt"
```

- **`tuned_table_diff.py` 报了变化**：不一定有问题，main 一直在加调优行。它按 aiter 合并和查表的规则重建两边的表，按文件列出每个模型调优行的新增、删除和改动。有下面三种情况时要写进 Findings：
  - **duplicate keys**：两个文件给了同一个形状。aiter 启动时会报错，留下 `us` 最小的那一行并改写源 CSV，所以一个模型的行可能被另一个模型的行顶掉。
  - **某个模型的文件有 removed 或 changed**：这个模型本场性能回退时，这是第一条线索（§3.7）。
  - **grouped-MoE picks 里有 from another file**：一个模型的 MoE 形状选中了别的文件的行。查表时空单元格是通配符，`us` 最小的胜出。
- **只看一个模型**：加 `--model <正则>`，按文件名匹配，例如 `--model kimik3`、`--model dsv41`。

## 3. 跑测试

### 3.1 命令从哪来

- server 和 bench 命令一律取自 `455-CI-recipe.md`。GSM8K 用 §3.3 的统一命令；某个模型需要不同参数时，写进 recipe，以 recipe 为准。
- 只替换和机器相关的部分（模型路径、端口、节点地址、结果目录），不改参数。要调参数，先改 recipe 再测，并在报告里注明。
- **同一个场景的性能命令，所有模型都一样**，只有模型不同，这样不同模型、不同场次之间才能比。例外：DeepSeek-V4.1-Flash 从 2026-12-27 起按它的官方 DSV4 client 配置采样（recipe 它那一节），它的数从这天起是新序列。两个场景的命令都写在 recipe 的"通用约定"里：MLPerf Endpoint 的四个模型都跑 MLPerf Endpoints 的 agentic 测试，client 固定在同一个 commit，各模型只给模型名、tokenizer 目录和 server 地址；8K/1K 各模型只给 `MODEL_PATH` 和端口。精度命令可以按模型不同。
- 实际执行的命令（变量展开后）存成 `server_cmd.sh`、`gsm8k_cmd.sh`、`bench_cmd.sh`，跟结果一起提交。提交前把内网地址和 token 换成占位符：455-CI 分支在公开仓库里。
- recipe 里没有某个模型时，该模型记 N/A，error 写"recipe 缺失"。

recipe 建议每个模型一节，方便按模型名找到命令：

````markdown
## Kimi-K3 (2.8T)            ← 和 §1 表格里的模型名一致
- 场景：MLPerf Endpoint；GPU：8（2 node, 2 tray x 1P4G）
- 并行：TP8 + DCP8（`perf.csv` 里记作 `tp8dcp8`）
- MODEL_PATH：<模型路径>；PORT：<端口>

### server
```bash
# 两个节点各写一段
```

### gsm8k（可选，只在和 §3.3 不同时写）
```bash
# 例如需要不同的 few-shot 数
```

### bench
```bash
# 用 ${CONC} 表示并发（4 / 64），${RESULT_DIR} 表示结果目录
```
````

### 3.2 每个模型的流程

`MODEL` 是 §1 的 slug。`RUN_DIR` 是测试机上本次的结果目录（挂进容器），每测完一个模型就按 §3.5 拷进 455-CI 分支并推送。`MODEL_PATH`、`PORT` 取自 recipe。

**周三只测 GSM8K**：下面只做第 1、2、4、5 步（起 server、测 GSM8K、停 server、上传），跳过第 3 步的性能。recipe 里 GSM8K 和性能用不同 server 的模型（例如 Qwen-3.8 Flash），周三只起测 GSM8K 的那个。

```bash
export AITER_LOG_LEVEL=WARNING                      # 压住 aiter 的刷屏日志
test "$(ls /sys/class/kfd/kfd/proc | wc -l)" = 0    # GPU 必须空闲
rm -rf /root/.cache/atom/*                          # 清编译缓存：旧缓存会导致静默错误

# 1) 起 server（recipe 的 server 命令），最多等 60 分钟：首次启动要 JIT 编译
mkdir -p "$RUN_DIR/$MODEL"
<server 命令> > "$RUN_DIR/$MODEL/server.log" 2>&1 &
SERVER_PID=$!
ready=0
for i in $(seq 180); do
  curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null && { ready=1; break; }
  kill -0 $SERVER_PID 2>/dev/null || break         # server 已经退出
  sleep 20
done
[ $ready = 1 ] || echo "server 没起来，按 3.4 处理"
rocm-smi --showmemuse        # 显存必须已被占用：/health 正常不代表模型加载好了

# 2) 先按 §3.3 测 GSM8K 精度

# 3) 按 recipe 做 warmup（不计入结果），然后依次跑并发 4 和 64
for CONC in 4 64; do
  RESULT_DIR="$RUN_DIR/$MODEL/c${CONC}"; mkdir -p "$RESULT_DIR"
  <bench 命令> > "$RESULT_DIR/bench.log" 2>&1
  # DeepSeek R1：数全部生成 token（§4.1）。要 transformers，在测试镜像里跑；events.jsonl 不提交，要趁现在数
  [ "$MODEL" = deepseek-r1 ] && python3 "$CI_DIR/tools/every_token.py" <R1 tokenizer 目录> "$RESULT_DIR/report" 4 > "$RESULT_DIR/every_token.txt"
done

# 4) 停 server：ATOM 不理 SIGTERM，要 kill -9 主进程和 EngineCore 进程
kill -9 $(pgrep -f "[o]penai_server"); sleep 2; pkill -9 -f "ATOM[:][:]"
test "$(ls /sys/class/kfd/kfd/proc | wc -l)" = 0

# 5) 按 §3.5 把这个模型的数据推到 455-CI，再测下一个模型
```

- 精度和两个并发的性能用同一个 server，中间不重启。recipe 另有规定的除外：例如 Qwen-3.8 Flash 的性能命令强制了 MTP 接受长度，server 返回的文本没有意义，GSM8K 要单独起一个 server。
- GSM8K 分数低但 server 还活着时，照常测性能，在报告里标出精度回退。
- MLPerf Endpoint 的 client 不要中途打断。ATOM 不会取消已断开连接的请求，打断之后必须重启 server、重新 warmup 再测。
- Kimi-K3 跨两个节点：镜像 ENV 里 `NCCL_SOCKET_IFNAME=lo`、`GLOO_SOCKET_IFNAME=lo` 只适合单机，要按 recipe 换成节点之间的真实网卡。
- 1 card 的模型：镜像 ENV 默认 `HIP_VISIBLE_DEVICES=0,1,2,3`，要按 recipe 限制成 1 张卡。

### 3.3 GSM8K 精度

口径和 ATOM CI（`.github/scripts/atom_test.sh accuracy`）一致：`lm_eval` 的 `local-completions`，3-shot，看 `exact_match,flexible-extract`。用 ATOM 自带的 `scripts/wait_infer_drain.sh` 盯着 server：engine 卡住或出 GPU 故障时尽快停下，不让 lm_eval 对着挂掉的 server 一直重试。

```bash
command -v lm_eval >/dev/null || PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install "lm-eval[api]"
ACC_DIR="$RUN_DIR/$MODEL/gsm8k"; mkdir -p "$ACC_DIR"
set -m                                   # lm_eval 放进单独的进程组，出问题时整组停掉
( lm_eval --model local-completions \
    --model_args "model=${MODEL_PATH},base_url=http://127.0.0.1:${PORT}/v1/completions,num_concurrent=65,max_retries=3,tokenized_requests=False,trust_remote_code=True" \
    --tasks gsm8k --num_fewshot 3 --output_path "$ACC_DIR" > "$ACC_DIR/lm_eval.log" 2>&1 ) &
LM_PID=$!
set +m
bash /app/ATOM/scripts/wait_infer_drain.sh "$PORT" 30 10 "$ACC_DIR/lm_eval.log" 18
DRAIN_RC=$?                              # 0 跑完；1 卡住；2 GPU 故障；4 超过 30 分钟
if [ $DRAIN_RC != 0 ]; then
  kill -TERM -- -"$LM_PID" 2>/dev/null; echo "GSM8K 没跑完（rc=$DRAIN_RC），按 3.4 处理"
fi
wait "$LM_PID"

# 读分数：flexible-extract 是报告的分数，strict-match 也记下（精度图上画成虚线）
python3 - "$ACC_DIR" <<'EOF'
import json, pathlib, sys
f = max(pathlib.Path(sys.argv[1]).rglob("results*.json"), key=lambda p: p.stat().st_mtime)
r = json.load(open(f))["results"]["gsm8k"]
print("flexible-extract:", r["exact_match,flexible-extract"], " strict-match:", r["exact_match,strict-match"])
EOF
```

- `MODEL_PATH` 要和 server 的 `--model` 一致：它也是请求里的模型名。
- 一个模型的 GSM8K 一般要 5 到 15 分钟。
- 3-shot 和本地常用的 5-shot 不能直接比，历史数据只和 3-shot 比。

### 3.4 跑挂了

下面任一情况都算失败：server 没起来或中途退出；GSM8K 或 bench 报错退出、卡住；结果文件缺失或不完整。机器挂了不算，按 §3.6 处理。

1. **不盲目重试。** 纯环境问题（GPU 没释放、端口被占、下载失败）修好后可以重跑一次，并在报告里注明"重跑"。
2. **摘核心 error log**，存到 `$RUN_DIR/$MODEL/error.log`，不超过 100 行。报告 Details 里的 Failures 一节会贴出它的前 60 行：

   ```bash
   LOG="$RUN_DIR/$MODEL/server.log"      # client 侧失败就换成对应的 lm_eval.log 或 bench.log
   n=$(grep -n -m1 -E "Traceback|Memory access fault|HIP error|hipError|out of memory|Segmentation fault|core dumped|AssertionError|RuntimeError|Error:" "$LOG" | cut -d: -f1)
   { [ -n "$n" ] && sed -n "$(( n > 15 ? n - 15 : 1 )),$(( n + 40 ))p" "$LOG"
     echo "----- last 30 lines -----"; tail -n 30 "$LOG"; } | head -n 100 > "$RUN_DIR/$MODEL/error.log"
   ```

3. **一句话报错**：取最后那行异常（例如 `RuntimeError: ...`），截到 150 个字符以内，写进 `accuracy.csv` 或 `perf.csv` 的 `error` 列和报告。
4. server 挂了的话，这个模型还没测的项（精度或性能）都记 N/A，原因相同。按 3.2 第 4 步把 GPU 清干净，按 §3.5 上传（跑挂的结果也要上传），再测下一个模型。

CI 只负责记录。要查根因就另开任务，从 ATOM 的 `/debug-guide` 开始。

### 3.5 每测完一个模型就上传

一个模型测完（包括跑挂）后，马上把它的精度和性能数据推到 `455-CI`，再测下一个模型。这样中途出问题也不会丢掉已经测完的数据，大家随时能在分支上看到进度。

1. 按 §4.4 挑出要提交的结果文件，从 `$RUN_DIR/$MODEL` 拷到 `$CI_DIR/runs/<YYYYMMDD>/$MODEL/`。跑挂的话要包括 `error.log`。
2. 往 `$CI_DIR/perf.csv` 追加这个模型的 c4、c64 两行（周三不测性能，不写），往 `accuracy.csv` 追加一行（§4.2、§4.3）。跑挂的也写，数字留空。
3. 有发现就记到 `$CI_DIR/runs/<YYYYMMDD>/findings.md`（§5）：跑挂或回退的线索、绕过的办法、异常的耗时、和 recipe 对不上的地方等。
4. 更新本场的 result，和数据一起提交并推送：

   ```bash
   DAY=<YYYY-MM-DD>; D=${DAY//-/}          # 场次日期
   cd "$CI_DIR"
   (cd tools && python3 make_report.py --date $DAY > /dev/null)    # 更新 ../result/$D-result.md
   git add perf.csv accuracy.csv "runs/$D" "../result/$D-result.md"
   git commit -q -m "[455-CI] $D $MODEL"
   for i in 1 2 3; do                      # 另一个节点可能刚推过：先 rebase 到远端最新，再推
     git pull -q --rebase --autostash origin 455-CI && git push -q origin 455-CI && break
     sleep 10
   done
   git status -sb | head -1                # 出现 [ahead N] 就是还没推上去
   ```

- 每场第一个模型的这次提交会把本场的 `runs/<YYYYMMDD>/image.json`（§2.4），以及 `nodes.txt`（§2.5）、`tuned_tables.txt`（§2.6）一起带上去。
- 两个节点同时追加 CSV 不会冲突：`recipes/455-CI/.gitattributes` 给 `perf.csv`、`accuracy.csv` 设了 `merge=union`，rebase 时两边新加的行都保留。其他结果文件按模型分目录，互不影响。
- 推不上去（例如网络问题）时本地 commit 还在，可以先接着测，下一个模型上传时会一起推。不要 force push。
- commit message 不加 `Co-Authored-By` trailer，这是 ROCm/ATOM 维护者的要求。§5.6 的提交也一样。

### 3.6 机器挂了

测的过程中机器本身挂了，不是模型或软件的问题，**不记成错误**：不写 `perf.csv`、`accuracy.csv` 的行，也不写 `error.log`。停下来告诉 user，请 user 重启、恢复机器，恢复后接着测没测完的模型。机器由 user 来重启和修复，agent 不要自己重启。

**先分清是机器挂了还是跑挂了。** 测试停下来后，在这个模型用到的每个节点上查（Kimi-K3 是两个）：

```bash
uptime -s                                                         # 开机时间晚于开测时间：中途重启过
rocm-smi --showid | grep -o '^GPU\[[0-9]*\]' | sort -u | wc -l    # GPU 数，应该和开测前一样（1P4G 是 4）
# 按 3.2 第 4 步清掉进程，等 2 分钟再看
ls /sys/class/kfd/kfd/proc | wc -l                                # 应该是 0
```

| 现象 | 算什么 |
|---|---|
| 节点登不上（ssh 连不上、命令一直不返回）；中途重启过；GPU 少了或 `rocm-smi` 报错；进程杀不掉、GPU 一直释放不了；docker 没响应 | 机器挂了，按本节处理 |
| 机器正常，只是 server、lm_eval 或 bench 报错退出或卡住；清掉进程后 GPU 都在、都空闲 | 跑挂了，按 §3.4 记录 |

拿不准就先不记，问 user。周六只挂了一个节点时，另一个节点上的测试照常进行。

**告诉 user**：哪个节点、什么时候、什么现象，当时在测什么，哪些已经测完上传、哪些还没测。例如：

> e15-07 在 14:20 挂了：ssh 连不上。当时在测 Kimi-K3 的 c64 性能。已经测完并上传的：DeepSeek R1、DeepSeek-V4.1-Flash；还没测完的：Kimi-K3、Qwen-35B-A3B。请重启恢复 e15-07，好了告诉我，我从 Kimi-K3 接着测。

agent 自己就跑在挂掉的机器上、会话也断了时，user 恢复机器后新开一个会话，从下面的"恢复后接着测"开始。

**恢复后接着测**：

```bash
# 1) 机器好了：GPU 都在、都空闲，本场镜像还在（NEW_IMAGE 见 §2.5）
rocm-smi --showid | grep -o '^GPU\[[0-9]*\]' | sort -u | wc -l    # 和开测前一样
test "$(ls /sys/class/kfd/kfd/proc | wc -l)" = 0
docker image inspect "$NEW_IMAGE" >/dev/null 2>&1 || docker pull "$NEW_IMAGE"

# 2) 本场哪些模型已经上传了，以 455-CI 分支为准（checkout 不在了就按前置条件重新 clone）
cd "$CI_DIR"
git status -sb | head -1        # 有 [ahead N]：挂之前 commit 了还没推，先按 §3.5 的循环推上去
git pull -q --rebase --autostash origin 455-CI
awk -F, -v d=<YYYY-MM-DD> '$2 == d {print $4}' perf.csv accuracy.csv | sort -u
```

- 本场的模型里，列表上没有的都要测。挂掉时正在测的那个从头重测：重起 server，GSM8K 和两个并发都重来，不用挂之前的半截结果。测完照常按 §3.5 上传，`note` 注明是机器恢复后重测的。
- 同一个模型重测时机器又挂了，可能是这个模型把机器弄挂的：停下来把两次的现象告诉 user，由 user 决定怎么记。不要自己记成跑挂，也不要测第三次。
- 到场次结束时间还没恢复或没测完，问 user 是延后接着测，还是这场到此为止。没测成的模型不写任何行：报告里显示 —（没有结果），Lowlights 里也不会出现，不算跑挂。

### 3.7 跑挂和大幅回退都要给出说法（重点）

我们做的虽然是 validation，但不能只报一个错误或回退。老板不想只看到问题，要看到下一步怎么办，或者我们已经修好了。所以 Lowlights 表里的每一行（§5.1）都要带一个说法。全部模型测完后，先按 §5.5 跑一遍 `make_report.py` 看 Lowlights 草稿，再对每个问题按下面的顺序找说法：

1. **先查有没有人在修**：先看 `pending_fixes.csv` 里有没有登记这个模型在等的 PR（见本节末尾），例如 Qwen-3.8 Flash 在等 ROCm/ATOM#3225 + ROCm/aiter#7847。登记的 PR 还开着、这次的问题正是它们修的，就用它们。没有登记或对不上，再到 `ROCm/ATOM` 和 `ROCm/aiter` 的公开 PR 里找正在解决这个问题的。开着的 PR 算；镜像构建之后才合进 main 的也算，说明 main 上已经修了。用报错里的关键字、kernel 名、模型名搜，点开确认修的就是这个问题：

   ```bash
   for repo in ROCm/ATOM ROCm/aiter; do
     gh pr list --repo $repo --state open --search "<关键词>" --limit 20
     gh pr list --repo $repo --state merged --search "<关键词> merged:>=<镜像里这个仓库 commit 的日期>" --limit 20
   done
   ```

   找到了，说法就是 `open_pr`（PR 还开着）或 `merged_pr`（镜像构建之后已经合进 main），链接写这个 PR；要一起合入的一组 PR 都写上，空格隔开。

2. **没人在修，就评估好不好修**：根因清楚、改动小、能在 455 机器上验证，就算好修。回退先看上一场和这一场之间 ATOM、aiter 的 commit（两场的 sha 在报告的 Environment 和 `perf.csv` 里），能定位到具体 commit 的通常好修。

   性能回退先确认是真的，下面两种情况容易误判：
   - **MLPerf Endpoint**：client 按 temperature 1.0 采样、不固定 seed，每次生成的长度都不一样。prompt 的计算量不变，输出短了，每卡吞吐就低、按 token 算的 TPOT 就高；同一个镜像重跑也能差 6%（2026-12-13 Kimi-K3）。先对比两场 `report.txt` 的 OSL per-turn mean，吞吐和输出长度一起降，就做固定负载 A/B：两个镜像在同一对机器上各起 server，用同样的随机 prompt、固定输出长度（`--ignore-eos`），比 ITL P50 和 TTFT，差别在重复测量的范围内就不是回退。做法见 `runs/20261212/kimi-k3/repro.md`。用 8K/1K 的 bench 做这个 A/B 时，每个 server 先换一个 seed（`--seed`）跑一遍同样负载的 bench，不计入比较：新 server 第一遍 bench 里有首次编译的卡顿，两个镜像都有，但会把 TTFT 和吞吐的差别放大（2026-12-19 Qwen3.6 c4：第一遍有 3–4 个请求各卡约 15 s，吞吐 4,245 tok/s；同一个 server 换新 prompt 的第二、三遍 6,482 / 7,489 tok/s，ITL P50 都是 13.1 ms；两个镜像第一遍的 c4 TTFT 因此差了 20.7%，单个 8K prefill 实际只差约 6%）。重复跑时每遍也换 seed：同一组 prompt 再跑会命中 prefix cache。做法见 `runs/20261219/qwen3.6-35b-a3b/repro.md`。
   - **DeepSeek R1**：client 的 `tps` 不数 reasoning，content 的数法也随输出变，`tps` 跟着输出变（§4.1）。先看 §4.1 记在 `note` 里的全部生成 token 的速度：它和上一场持平，吞吐的变化就不是回退，涨了也不是提升（2026-12-19：c4 `tps` −26.2%，全部 token +1.7%；2026-12-12：c64 `tps` +5.6%，全部 token +1.5%；2026-12-05 同一个镜像重跑，c4 在 7.83–12.47 tok/s/GPU 之间）。
   - **投机解码的接受率**（例如 MiniMax-M3 的 EAGLE3）：看 c64 或 GSM8K 阶段的，`server.log` 的 `[MTP Stats Interval]` 行里就有，不要只看 8K/1K 的 c4。c4 原来只有 40 条合成 prompt（MiniMax-M3 的 c4 现在用 160 条，见 recipe），又是 greedy，一点数值变化就能让整批输出换一条路径，接受率能差十几个点（2026-12-13 MiniMax-M3：去掉 ROCm/ATOM#3619 的一处 FP32 改动，seed 0 从 56% 变成 74%，seed 0–7 合并只是 65.5% 对 66.0%）。c64 或 GSM8K 的接受率也降了才排查，排查时 c4 用 seed 0–7 合并计算。做法见 `runs/20261212/minimax-m3/repro.md`。

   确认是真回退，再做两项检查，看回退是不是出在 GEMM 上：
   - 看 §2.6 的 `tuned_tables.txt`：这个模型的文件有没有 removed、changed，grouped-MoE 的 pick 有没有被别的文件拿走。
   - 在一张空闲的卡上做 kernel 级对比，约 10 min：

     ```bash
     GPU=0 "$CI_DIR/tools/kernel_ab.sh" <上一场镜像> <本场镜像> <模型文件名的正则，例如 dsv41> "$RUN_DIR/$MODEL/kernel_ab"
     ```

     它做这些事：
     - 从本场镜像的调优表里取出这个模型的 GEMM 形状，目前支持 a8w8 blockscale e8m0 和 BF16 两类；
     - 两个镜像各在同一张卡上用生产算子跑一遍，再把上一场镜像跑一遍当噪声；
     - 每类写一份 `summary_<类>.txt`：新/旧的几何平均、噪声范围、每种 N × K 的变化、变化最大的形状。

     怎么读结果：
     - 超出噪声的变慢，说明回退在 GEMM 上，就从变化最大的形状去找对应的调优行或 kernel 改动；
     - 两类都没有变化，只说明这两类 GEMM 没变。`shapes` 会列出这个模型不在覆盖范围里的调优文件（其他 GEMM 类和 grouped MoE），先在 `tuned_tables.txt` 里看它们有没有变化；也都没变，再往 GEMM 以外找。

     `summary_*.txt` 拷进 `runs/<YYYYMMDD>/<slug>/`。

   好修就自己修：
   - 从对应仓库的 main 拉分支，改动尽量小，按那个仓库的规矩跑测试和 lint（ATOM 见 `/ci-pr-guide`，commit 不加 `Co-Authored-By`）。
   - 在 455 机器上验证：用本场镜像另起一个容器，装上这个修复，重跑出问题的那一项（跑挂的那个并发或 GSM8K、回退的那个指标），确认好了。不要把修复装进 CI 镜像，也不要推镜像。
   - 开 PR，描述里写清楚问题、根因和 455 上的验证结果。说法是 `our_pr`，链接写这个 PR，`note` 写验证结果。
   - 验证的数字只写进 PR 和 `followups.csv`，不写进 `perf.csv`、`accuracy.csv`：那两个文件只记 main 的结果。
   - 当场验证不完（例如场次时间到了），先按第 3 步处理，验证好以后把说法改成 `our_pr`，重新生成报告。

3. **不好修、暂时没思路**：写一份复现文档，说法是 `repro`，链接写它的路径。复现文档放在 `runs/<YYYYMMDD>/<slug>/repro.md`，用英文写，别人照着就能复现：

   ```markdown
   # <model>: <one-line problem> (455-CI <YYYY-MM-DD>)

   ## Environment
   - Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-<YYYYMMDD>` (digest `<sha256:…>`)
   - ATOM `main@<sha>`, aiter `main@<sha>`; last good session: <date>, ATOM `<sha>`, aiter `<sha>`
   - Machine: <node>, <n> x MI455X; weights: <HF repo> @ <revision>

   ## Steps
   1. Start the test container: <docker run command>
   2. Start the server: <server command, variables expanded>
   3. Run the client: <gsm8k or bench command>

   ## Expected vs actual
   - Expected: <the last good session's result>
   - Actual: <this session's result or error>; reproduced <n> of <m> runs

   ## Logs
   <core error log, or a link to error.log>

   ## What we checked
   - PRs searched: <keywords>; none about this
   - <what was tried or ruled out>
   ```

说法写进 `recipes/455-CI/followups.csv`，一个问题模型一场一行；同一场改说法就再追加一行，以最后一行为准：

| 列 | 内容 |
|---|---|
| `test_date` | 场次日期，`YYYY-MM-DD` |
| `model` | §1 的 slug |
| `action` | `open_pr`、`merged_pr`、`our_pr` 或 `repro`，对应上面三步。我们的修复还要配合别人开着的 PR 才能跑通时，记 `our_pr`，`link` 把那些 PR 也写上 |
| `link` | PR 的链接，多个用空格隔开；`repro` 写复现文档的路径，相对 `recipes/455-CI/`，例如 `runs/20261114/qwen-35b-a3b/repro.md` |
| `problem` | 英文短语，说清是什么问题，例如 `no cross-node TP on main`。它就是 Lowlights 表的 Cause 列；不填时，跑挂的模型用一句话报错 |
| `note` | 英文一句话：验证结果、怀疑的方向等 |

`make_report.py` 把说法写进 Lowlights 表那一行的 Fix 列，Details 里还有一张 Follow-ups 表。还有问题没写说法时它会打 WARNING：**每个问题都有了说法，报告才能提交**（§5.6）。

**已知还没合入的修复**登记在 `recipes/455-CI/pending_fixes.csv`。知道某个模型在 main 上要等一组 PR 合入才能跑通（或才有正常性能），就登记一行；PR 合入 main 后删掉这一行。这个模型出了问题又还没写说法时，`make_report.py` 会在 WARNING 下面列出这些 PR，并给出一行可以直接贴进 `followups.csv` 的说法。贴之前先用 `gh pr view` 确认 PR 还开着，并对一下这次的报错是不是它们修的。

| 列 | 内容 |
|---|---|
| `model` | §1 的 slug |
| `prs` | 这组 PR 的链接，空格隔开 |
| `note` | 英文：每个 PR 修什么，方便和报错对上 |
| `since` | 登记日期，`YYYY-MM-DD` |

## 4. 记录

### 4.1 指标口径

**GSM8K 精度**：lm_eval 结果 JSON 里的 `results.gsm8k["exact_match,flexible-extract"]`，3-shot，这是报告的分数。`exact_match,strict-match` 也记下，精度图上和 dashboard 一样画成虚线作参考。

**MLPerf Endpoint**：四个模型都跑 MLPerf Endpoints 的 agentic 测试（同一个 client commit、同一份数据集，见 recipe 的"通用约定"），读 client 输出的 `report_dir/performance/result_summary.json`。

| 指标 | 计算 |
|---|---|
| 每卡吞吐 (tok/s/GPU) | `tps ÷ GPU 数`。`tps` 即 `system_tps`：client 数出的输出 token ÷ 测量窗口 |
| E2E average interactivity (tok/s/user) | `e2e_avg_interactivity`。不能用整机 tok/s ÷ 并发代替 |

- 四个模型都用这两个口径，和 MLPerf Endpoints 官网 agentic 图、我们已有的 MI455 图一致。
- `n_samples_failed` 不为 0 时照常记数字，在 `note` 列写明失败数。
- **DeepSeek R1 另记全部生成 token 的速度**：client 按模型的 chat template 渲染每个输出再数 token，R1 的 template 只渲染 assistant 的 content，reasoning 一个都不数；content 的数法也随输出变（同样约 27 万个 content token，2026-12-12 c64 数出 259,578，2026-12-19 数出 228,780）。所以 R1 的 `tps` 跟着输出变，不跟着速度变：2026-12-19 c4 `tps` −26.2%，全部 token +1.7%。§3.2 第 3 步每个并发跑完，用 `tools/every_token.py` 数一遍 R1 生成的全部 token（reasoning 加 content），输出存成 `c<N>/every_token.txt`，最后一行写进 `perf.csv` 这一行的 `note`，例如 `every generated token: 284.31 tok/s/GPU, TPOT p50 40.4 ms, reasoning 66.7% (tools/every_token.py)`。`tok_s_per_gpu` 照旧记 `tps ÷ GPU 数`，和历史数据可比；R1 的吞吐变化，降也好升也好，都看 `note` 里的数判断（§3.7、§5.1）。

**8K/1K**：读 ATOM `benchmark_serving` 的结果 JSON，口径和 ATOM benchmark dashboard 一致。bench 命令要带 `--save-result`；默认的 `--percentile-metrics` 已经包含 itl。

| 指标 | 计算 |
|---|---|
| 每卡吞吐 (tok/s/GPU) | `total_token_throughput ÷ GPU 数`（输入加输出 token），即 dashboard 的 `tput_per_gpu` |
| ITL P50 (ms) | `median_itl_ms` |
| Interactive (tok/s/user)，只用于性能图 | `1000 ÷ mean_tpot_ms`，即 dashboard 上 Throughput vs Latency 图的横轴 |

- `completed` 应该等于发出的请求数。`errors` 里有非空项时，把个数写进 `note`。

### 4.2 perf.csv

每个模型的每个并发，每次测性能（周六）写一行。失败也写，数字留空。只追加不修改；历史行要更正时单独提一个 commit，并在 message 里写明原因。同一场（同一天）重跑同一个模型时追加新行，`note` 写"重跑"，报告和画图取这一场最后一次的结果。

| 列 | 内容 |
|---|---|
| `image_date` | 所用镜像的构建日期，`YYYY-MM-DD`。每场都构建自己的镜像，所以和 `test_date` 相同；只用来追溯镜像 |
| `test_date` | 场次日期（周六或周三，北京时间），`YYYY-MM-DD`。报告、对比和画图都以场次为单位 |
| `scenario` | `endpoint` 或 `8k1k` |
| `model` | §1 的 slug |
| `gpus` | 每卡吞吐的分母 |
| `parallel` | 并行策略，照 recipe 里该模型"并行"那一行写，小写、不加空格，例如 `tp8dcp8`、`tp4`。报告的 Details 里显示的是这一列 |
| `concurrency` | `4` 或 `64` |
| `status` | `ok` 或 `fail` |
| `tok_s_per_gpu` | 每卡吞吐，按 §4.1 计算，保留两位小数 |
| `interactivity` | tok/s/user，只有 endpoint 填 |
| `itl_p50_ms` | 只有 8k1k 填 |
| `tpot_mean_ms` | 只有 8k1k 填，性能图的横轴由它换算 |
| `image`、`base_image` | 测试镜像 tag、base 镜像 tag |
| `atom_branch`、`atom_commit` | `main`、40 位 sha |
| `aiter_branch`、`aiter_commit` | `main`、40 位 sha |
| `error` | 失败时的一句话核心报错 |
| `note` | 其他说明，如重跑、失败请求数 |

**目标性能**写在 `perf_target.csv`，一个模型的一个场景、一个并发一行，五列：`model`（§1 的 slug）、`scenario`（`endpoint` 或 `8k1k`）、`concurrency`（`4` 或 `64`）、`tok_s_per_gpu`（目标每卡吞吐，口径同 §4.1）、`source`（谁给的、哪天给的）。报告的 Results 和 Details 的性能表里都有一列 `% of target`：本场每卡吞吐 ÷ 目标，后面带上目标值，例如 Kimi-K3 endpoint c64 本场 39.9、目标 250，写 `16.0% of 250`。没设目标的写 —，跑挂的写 N/A。目标变了就改那一行和它的 `source`；每个点只有一个目标，重新生成旧场次的结果也按新目标算。

**还没合入的优化**写在 `pending_optimizations.csv`，一项一行，四列：`model`（§1 的 slug）、`link`（PR 链接；还没开 PR 的写分支链接）、`label`（PR 留空；分支填报告里显示的名字，例如 `aiter-qkv-proj-fusion`）、`note`（做什么、出处）。报告 Results 里 % of target 后面一列按文件里的顺序列出它们：PR 写成 `ATOM-2942`、`aiter-7876` 这样的链接，分支用 `label` 作链接名；没有的写 —。只登记最终会合进 main 的：以 main 为目标的 PR，叠在另一个这样的 PR 上的（目标分支是底下那个 PR 的分支，底下的合入后它会转到 main），以及要向 main 开 PR 的分支。合进别的长期分支的不算，CI 用的 main 拿不到。PR 合入 main 或者关掉了，就删掉那一行；分支开了 PR，就把 `link` 换成 PR 链接、清掉 `label`。每场出报告前查一遍 PR 的状态（分支那几行要自己看有没有开 PR）：

```bash
# 在 recipes/455-CI 下；输出 MERGED 或 CLOSED 的，删掉 pending_optimizations.csv 里那一行
tail -n +2 pending_optimizations.csv | cut -d, -f2 | grep /pull/ | xargs -n1 gh pr view --json state,url -q '.state + " " + .url'
```

### 4.3 accuracy.csv

每个模型每场写一行（周六、周三都测），规则同 `perf.csv`。

| 列 | 内容 |
|---|---|
| `image_date`、`test_date` | 同 `perf.csv` |
| `scenario` | `endpoint` 或 `8k1k` |
| `model` | §1 的 slug |
| `status` | `ok` 或 `fail` |
| `gsm8k` | `exact_match,flexible-extract`，保留四位小数 |
| `gsm8k_strict` | `exact_match,strict-match`，保留四位小数 |
| `num_fewshot` | `3`；recipe 改过就写实际值 |
| `image`、`base_image` | 测试镜像 tag、base 镜像 tag |
| `atom_branch`、`atom_commit` | `main`、40 位 sha |
| `aiter_branch`、`aiter_commit` | `main`、40 位 sha |
| `error` | 失败时的一句话核心报错 |
| `note` | 其他说明，如重跑 |

两个 CSV 都用 UTF-8、逗号分隔，含逗号的字段加双引号，表头按上表顺序。

**已知正确的 GSM8K 精度**写在 `accuracy_baseline.csv`，三列：`model`（slug）、`baseline`（flexible-extract 分数）、`source`（出处和测法，例如 ATOM main 的 `recipes/MiniMax-M3.md`、5-shot chat）。它画成精度图上的参考线，也用来检查精度（§5.1）。**`baseline` 必须是用本 CI 的测法（§3.3，3-shot completions）测出来的值**，别的测法的分数不能直接比：MiniMax-M3 在 recipe 的 5-shot chat 下是 94.7%，在本 CI 的测法下正常就是 87.3%。别的测法测出的值只写进 `source` 作参考。

### 4.4 455-CI 分支的目录结构

`perf.csv`、`accuracy.csv`、`followups.csv` 已经建好，只有表头。每场的结果放在 `recipes/result/`。

```text
recipes/
├── 455-CI-guide.md        本文件
├── 455-CI-recipe.md       各模型的命令
├── result/                每场的结果，英文（§5）
│   ├── README.md          索引，一场一行，最新的在最上面
│   ├── example.md         样例，数字是编的
│   └── <YYYYMMDD>-result.md   一场一份，YYYYMMDD 是场次日期
└── 455-CI/
    ├── perf.csv           全部历史性能
    ├── accuracy.csv       全部历史 GSM8K 精度
    ├── accuracy_baseline.csv   已知正确的 GSM8K 精度：精度图的参考线，也用来检查精度（§4.3）
    ├── perf_target.csv    目标性能：Results 和 Details 性能表里的 % of target（§4.2）
    ├── pending_optimizations.csv  还没合入 main 的优化（PR，或还没开 PR 的分支）：Results 里的 Unmerged optimization PRs（§4.2）
    ├── followups.csv      每个问题的说法：已有 PR、我们的 PR 或复现文档（§3.7）
    ├── pending_fixes.csv  已知还没合入、某个模型在等的 PR（§3.7）
    ├── .gitattributes     三个 CSV 设了 merge=union，两个节点同时提交不冲突（§3.5）
    ├── tools/             生成图和结果的脚本、样例数据（§5.5）；节点核对、调优表检查和回退定位的脚本（§2.5、§2.6、§3.7）
    └── runs/<YYYYMMDD>/   一场一个目录：本场的原始结果和图
        ├── image.json     本场镜像的信息（§2.4）
        ├── nodes.txt      两个节点的开机、驱动和电压（§2.5）
        ├── tuned_tables.txt   调优表检查（§2.6）
        ├── findings.md    本场的发现，放进 result 的 Findings（§5）
        ├── charts/        perf-<scenario>.png、accuracy-<scenario>.png
        └── <slug>/        本场每个模型一个目录
            ├── server_cmd.sh  gsm8k_cmd.sh  bench_cmd.sh
            ├── gsm8k/         lm_eval 的 results_*.json
            ├── c4/  c64/      性能结果文件
            ├── error.log      只在失败时有
            ├── kernel_ab/     summary_*.txt，只在 §3.7 查性能回退时有
            └── repro.md       复现文档，只在 §3.7 第 3 步时有
```

结果文件提交这些：

- **GSM8K**：lm_eval 输出目录里的 `results_*.json`。不加 `--log_samples`，文件很小。
- **endpoint**：`performance/result_summary.json`、`report.txt`、`accuracy/accuracy_results.json`；DeepSeek R1 再加 `c<N>/every_token.txt`（§3.2、§4.1）。不提交 `events.jsonl`（K3 每跑一轮数据集约 6 GB）。
- **8k1k**：结果 JSON 只留标量字段。原文件带每个请求的 itl 和生成文本，一个点就可能有几 MB：

  ```bash
  python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); json.dump({k: v for k, v in d.items() if not isinstance(v, list)}, open(sys.argv[2], "w"), indent=1)' raw.json result.json
  ```

- 不提交完整的 server log 和 lm_eval.log、模型文件、token 或密码。单个文件不超过 1 MB。

## 5. 结果（报告）

**每场的结果记在 `recipes/result/<YYYYMMDD>-result.md`**，文件名统一是"日期-result.md"，日期是场次日期，例如周六 `20261114-result.md`、周三 `20261118-result.md`。测完一个模型就更新一次（§3.5）；全部测完、每个问题都有了说法（§3.7）之后，补上趋势图，生成最终版（§5.6）。

**一天一个结果文件**：周六两个场景的 8 个模型都写进同一个 `<YYYYMMDD>-result.md`。`make_report.py` 不加 `--scenario` 就会把当天跑过的场景都写进去，不要另起 `-8k1k-result.md` 这样的文件。

**周三只测 GSM8K**：结果里的 Results 是一张 GSM8K 表（Model、上一场、本场、变化），不写 Scenario 列：只测精度时性能场景没有意义，写出来容易误解。Details 里没有性能表和吞吐趋势图。Lowlights 和 Highlights 的规则不变，周三只会有 GSM8K 的条目。GSM8K 都和上一次测过精度的那场比：周六和上周三比，周三和上周六比。

**用英文写**，标题是 `<YYYY-MM-DD> MI455 Workload Weekly Status Report`，不写 `## Summary`，标题下面直接是 Lowlights 和 Highlights，依次是：

| 部分 | 给谁看 | 内容 |
|---|---|---|
| `## Lowlights` | 老板 | 问题：跑挂和回退，每行带原因和说法（§5.1）。这一场没有问题就不写这一节 |
| `## Highlights` | 老板 | 好消息：提升和恢复（§5.1）。没有就不写这一节 |
| `## Results` | 老板 | 总表：每个模型和上一场比，吞吐还和目标比，列出还没合入的优化 PR（§5.2） |
| `## Environment` | 所有人 | 全镜像名，ATOM 和 aiter 的 branch、commit 的前 6 位和 commit 日期 |
| `## Findings` | 所有人 | 测试中的发现，取自 `runs/<YYYYMMDD>/findings.md` |
| `## Details` | 要看细节的人 | 全部数字、趋势图、说法、跑挂 case 的核心 error log 和复现命令（§5.3、§5.4） |

这个文件会原样贴到 Teams 发给老板们，所以：Lowlights 和 Highlights 都是短表（§5.1）；Findings 只写最要紧的几条（最多 5 条，每条一两句）；Details 写全，跑挂的 case 要贴复现命令（§5.3）。

结果和图都用 §5.5 的脚本从 CSV 生成，不手填数字。唯一手写的是发现：写进 `runs/<YYYYMMDD>/findings.md`，英文，每条以 `- ` 开头，链接用完整 URL；脚本原样放进 Findings，没有这个文件就显示 `None recorded.`。跑挂或回退的线索、绕过的办法、异常的耗时（例如 server 启动特别慢）、和 recipe 对不上的地方，都算发现。样例见 [`result/example.md`](result/example.md)，那是 EXAMPLE（示例）：数字都是编的，不是真实测试数据。

### 5.1 Lowlights 和 Highlights

大老板只看这两节。**Lowlights 只写问题**：跑挂或回退的模型，每件事一行，五列：

| 列 | 写什么 |
|---|---|
| Model | 标记加模型名，例如 `❌ Kimi-K3`；不写场景 |
| What happened | 什么挂了，或掉了多少（只给一个关键数字），例如 `all runs failed`、`throughput down 4.2%` |
| Cause | 原因，取自 `followups.csv` 的 `problem`（§3.7）；跑挂又没写 `problem` 时，用一句话报错 |
| Fix | 说法（§3.7）：需要什么 PR，验证过没有；只有复现文档时链接写成 `reproducer` |
| Owner | 始终留空，由 user 自己填（例如贴到 Teams 之前）。重新生成会清掉手填的内容 |

**Highlights 只写好消息**：吞吐比上一场高 3% 及以上（🟢），或上一场跑挂、这一场跑通（✅）。两列：Model、What happened。Owner 列只在 Lowlights 里有，Highlights 不要。

哪一节没有内容就整节不写：没有问题就没有 Lowlights，没有好消息就没有 Highlights。持平、变化不大或第一次有数据的模型两边都不提。

Lowlights 每一行的 Fix 列都要写上说法，不能只报问题。下面四行的 Fix 依次对应 `followups.csv` 的 `our_pr`、`merged_pr`、`open_pr`、`repro`：

| Model | What happened | Cause | Fix | Owner |
|---|---|---|---|---|
| ❌ Kimi-K3 | all runs failed | no cross-node TP on main | Fixed by [ROCm/ATOM#2647](…) + [#2760](…) + [ROCm/aiter#7963](…) (verified) |  |
| ❌ Qwen-35B-A3B | all runs failed | gfx1250 fused-MoE layout check | Fixed on main by [ROCm/ATOM#3223](…) (merged after the image was built) |  |
| ⚠️ GLM-5.2 | throughput down 4.2% | MoE sorting default | Needs [ROCm/aiter#…](…) (open) |  |
| 🔴 MiniMax-M3 | GSM8K 87.3%, 7.4 points below the known-good 94.7% | not known yet | No fix yet; [reproducer](…) |  |

同一个仓库的多个 PR 只写一次仓库名：`ROCm/ATOM#2647 + #2760`。结果里不 @ 任何人。

`make_report.py` 按下表比较本次和历史结果，生成草稿；测试 agent 读一遍再提交，可以改措辞，但不能删掉 ❌ 和 🔴 的行，也不能改数字。例外：按 §3.7 确认不是回退的行（🔴 或 ⚠️）从 Lowlights 删掉，免得读的人当成没修的问题；量到的数字和排查结论留在 Findings、`followups.csv` 和复现文档里（例如 2026-12-12 的 MiniMax-M3、Kimi-K3）。同样，按 §3.7 确认不是真提升的行（输出变长、接受率的波动；DeepSeek R1 只在前后两场有一场没记全部 token 的速度时需要手删，§5.1 表后）从 Highlights 删掉，在 Findings 里写明原因（例如 2026-12-19 的 Kimi-K3、MiniMax-M3）。

比较都对该模型最近一次成功的那一场（"上一场"），不和更早的最好成绩比。另外，有已知正确精度的模型（`accuracy_baseline.csv`，§4.3），在上一场没什么可说的时候（例如第一次跑），GSM8K 还要和已知正确的值比。

| 标记 | 什么时候算 | What happened 列 | 放在 |
|---|---|---|---|
| ❌ | 任一并发或 GSM8K 跑挂 | `c64 failed`、`all runs failed`（原因写在 Cause 列） | Lowlights |
| 🔴 | 吞吐比上一场低 10% 及以上，或 GSM8K 掉超过 0.06 | `throughput down 11.0%`、`GSM8K down 7.0 points to 88.0%` | Lowlights |
| ⚠️ | 吞吐比上一场低 3% 及以上，或 GSM8K 掉超过 0.04 | `throughput down 4.2%`、`GSM8K down 4.6 points to 88.1%` | Lowlights |
| 🔴 / ⚠️ | GSM8K 比已知正确的值低超过 0.06 / 0.04 | `GSM8K 87.3%, 7.4 points below the known-good 94.7%` | Lowlights |
| 🟢 | 吞吐比上一场高 3% 及以上 | `throughput up 6.9%` | Highlights |
| ✅ | 上一场跑挂，这一场跑通 | `recovered from the previous failure` | Highlights |

- throughput 指并发 64 的每卡吞吐，和总表一致。并发 4 按同样的门槛判断，但只在 c64 没变化、或并发 4 更严重时才写，例如 `c4 throughput down 5.0%`。
- 前后两场的 `note` 都记了全部生成 token 的速度（DeepSeek R1，§4.1）时，按它判断，措辞是 `speed over every generated token down 4.0%`；这时 Results 和 Details 的 Delta 写成 `+2.8% (every generated token, client +15.5%)`。只有一场记了，照旧按 `tps` 判断。
- GSM8K 看 flexible-extract，差值按点算（0.01 = 1 point）。
- 门槛的来由：吞吐跑到跑之间有 1% 到 2% 的波动；GSM8K 在这套环境上 temp 0 也不完全确定，±0.02 以内通常是噪声。

### 5.2 Lowlights、Highlights、Results 和 Environment

结果开头的格式如下（取自 `result/example.md`：周六那场，数字是编的）：

```markdown
# <YYYY-MM-DD> MI455 Workload Weekly Status Report

## Lowlights

| Model | What happened | Cause | Fix | Owner |
|---|---|---|---|---|
| ❌ Qwen-35B-A3B | c64 failed | out of memory capturing CUDA graphs | No fix yet; [reproducer](…) |  |
| ⚠️ DeepSeek R1 | throughput down 4.6% | a new MoE dispatch default | Fixed by [ROCm/ATOM#…](…) (verified) |  |
| ⚠️ DeepSeek-V4.1-Flash | GSM8K down 5.1 points to 89.1% | MoE scale rounding | Needs [ROCm/aiter#…](…) (open) |  |

## Highlights

| Model | What happened |
|---|---|
| 🟢 DeepSeek-V4.1-Flash | throughput up 6.8% |
| ✅ Kimi-K3 | recovered from the previous failure |

## Results

| Model | Scenario | 2026-11-07 (tok/s/GPU) | 2026-11-14 (tok/s/GPU) | Delta | % of target | Unmerged optimization PRs | GSM8K delta |
|---|---|---|---|---|---|---|---|
| DeepSeek R1 | MLPerf Endpoint | 1,481 | 1,414 | ⚠️ −4.6% | — | — | −0.7 pts |
| DeepSeek-V4.1-Flash | MLPerf Endpoint | 2,658 | 2,838 | 🟢 +6.8% | — | — | ⚠️ −5.1 pts |
| Kimi-K3 (2.8T) | MLPerf Endpoint | 336 (2026-10-31) | 340 | +1.2% | 85.1% of 400 | [ATOM-99911](https://github.com/ROCm/ATOM/pull/99911), [aiter-99912](https://github.com/ROCm/aiter/pull/99912) | 0.0 pts |
| Qwen-35B-A3B | MLPerf Endpoint | 6,332 | N/A | N/A | N/A | — | 0.0 pts |
| DeepSeek-V4-Pro | 8K/1K | 10,063 | 10,090 | +0.3% | — | — | 0.0 pts |
| GLM-5.2 | 8K/1K | 12,765 | 12,833 | +0.5% | 80.2% of 16,000 | [aiter-99913](https://github.com/ROCm/aiter/pull/99913) | +0.5 pts |
| MiniMax-M3 (428B) | 8K/1K | 16,120 | 16,255 | +0.8% | — | — | +0.4 pts |
| Qwen-3.8 Flash | 8K/1K | 26,603 | 26,746 | +0.5% | — | — | 0.0 pts |

## Environment

- Image: `rocm/fw-bringup-mlperf:gfx1250-atom-ci455-<YYYYMMDD>`
- ATOM: `main` @ [`<commit 前 6 位>`](<完整 commit 的链接>) (<commit 日期>)
- aiter: `main` @ [`<commit 前 6 位>`](<完整 commit 的链接>) (<commit 日期>)

## Findings

……（runs/<YYYYMMDD>/findings.md 的内容）

## Details

……（§5.3）
```

- 总表（Results）一个模型一行，依次是 Model、Scenario、上一场、本场、Delta、% of target、Unmerged optimization PRs、GSM8K delta。表格下面不加说明文字。周三只测精度时是 Model、上一场、本场、Delta 四列，不写 Scenario。
- 第三、四列是并发 64 的每卡吞吐（口径见 §4.1：endpoint 是输出 token，8K/1K 是输入加输出 token），表头写上一场和本场的日期。上一场取该模型最近一次成功的那一场：例子里 Kimi-K3 上一场（11-07）跑挂了，就和 10-31 那场比，并在格子里注明日期。
- Delta 只写百分比，例如 `+6.9%`；按全部生成 token 判断的点在括号里写明，并附上 client 的变化（§5.1）。GSM8K delta 也只写变了多少个点，例如 `−4.6 pts`，不写现在的分数和比的日期；它和上一次测过精度的那场比，周六比的是上周三。
- % of target 是并发 64 的每卡吞吐占目标的百分比，后面带目标值，例如 `16.0% of 250`。目标写在 `perf_target.csv`（§4.2），没设目标的写 —。
- Unmerged optimization PRs 列出这个模型还没合入 main 的优化，PR 写成 `ATOM-2942`、`aiter-7876` 这样的链接，还没开 PR 的分支用它的名字，例如 `aiter-qkv-proj-fusion`。取自 `pending_optimizations.csv`（§4.2），没有的写 —。
- N/A 表示跑挂、没有值；— 表示没有结果（例如机器挂了没测成，§3.6）；first 表示第一次有数据，没有可比的。
- Environment 放在 Results 后面、Findings 前面：全镜像名，ATOM 和 aiter 的 branch、commit 的前 6 位和 commit 日期。commit 只显示前 6 位，链接指向完整的 commit；CSV 和 `image.json` 里仍然记完整的 40 位。Details 里的 Environment details 另有 digest 和 commit 标题。

### 5.3 Details

在 Findings 后面，`## Details` 下依次是以下几节，全部英文：

1. **Environment details**：测试 image 的全名和 digest、ATOM 和 aiter 的 branch 与 commit 的前 6 位（链接到完整 commit，带 commit 日期和标题）、测试日期。镜像信息取自本场目录里的 `image.json`（§2.4），缺的项从 CSV 里补。
2. **Performance**：每个模型每个并发一行，列出并行策略（例如 `tp8dcp8`，不写 GPU 数）、tok/s/GPU 和第二指标（endpoint 是 E2E avg interactivity，8K/1K 是 ITL P50），以及各自和上一场比的变化；tok/s/GPU 的变化后面是 % of target，即这个并发的每卡吞吐占目标的百分比（§4.2）。变化列的表头写上一场的日期，例如 `vs 2026-11-07`；某个模型上一场跑挂了，就和它最近一次成功的那场比，并在格子里注明，例如 `+1.0% (vs 2026-10-31)`。
3. **Accuracy**：flexible-extract、strict-match、上一场的分数（表头写日期）和变化，写法同上。
4. **Trends**：两张趋势图，见 §5.4。
5. **Follow-ups**：每个问题模型一行，写问题（`problem`）、说法和 note（§3.7）。验证用的数字写在 note 里。
6. **Failures**：每个跑挂的 case 一小节，写一句话报错、`error.log` 的链接、核心 error log 段落（`error.log` 的前 60 行，§3.4 摘出来的那份），以及复现命令：测试容器的 `docker run`（镜像全名）和实际执行的命令（`runs/<YYYYMMDD>/<slug>/*_cmd*.sh`，§3.1，server、GSM8K、bench 依次排）。MLPerf Endpoint 各模型共用的 client 只在最后贴一次。

### 5.4 趋势图

只跑两个并发，画成帕累托图只是一条线段或一个直角，看不出变化，所以按场次画趋势。每场两张，存在 `runs/<YYYYMMDD>/charts/`：

- **`perf-<scenario>.png`**：每卡吞吐随场次的变化，一个模型一个并发一格，左 c4、右 c64，最近 12 场。每格右上角写最新值和对比上次的百分比；跑挂的那场在 x 轴上画灰色 `×` 并标 N/A。
- **`accuracy-<scenario>.png`**：照 ATOM benchmark dashboard 的精度趋势图，一个模型一格，最近 12 场。flexible-extract 实线，strict-match 虚线；baseline 是灰色虚线，在 `accuracy_baseline.csv` 里设了才画，数值写在格子标题行右侧；最新分数标在最后一个点右边。
- 两张图都用 dashboard 的浅色样式和深红 `#9B1C1C`，字体 Instrument Sans，2 倍分辨率 PNG，2640 px 宽。图里文字用英文，脚注两行写数据来源和口径。

### 5.5 生成图和结果

脚本在 `recipes/455-CI/tools/`，需要 Python 3.10 以上和 matplotlib，说明见那里的 [`README.md`](455-CI/tools/README.md)：

```bash
cd recipes/455-CI/tools
python3 fetch_fonts.py                              # 第一次用时下载 Instrument Sans；不下也能画
python3 make_charts.py --date <YYYY-MM-DD>          # 场次日期（周六或周三），写 runs/<YYYYMMDD>/charts/
python3 make_report.py --date <YYYY-MM-DD>          # 写 recipes/result/<YYYYMMDD>-result.md，打印 Lowlights 和 Highlights 草稿，最后一行是它的路径
```

- 每场测完跑一次，连同历史数据重新生成。
- 生成后按 §5.1 审一遍 Lowlights 和 Highlights，再提交。
- 输出里有 `no follow-up` 的 WARNING，说明还有问题没写说法：按 §3.7 补上，再重新生成。
- 改了脚本先跑测试：`python3 -m pytest -q recipes/455-CI/tools`。

### 5.6 提交最终的结果，给出路径

各模型的数据和中间版的结果已经在 §3.5 推上去了，这里提交本场的说法（`followups.csv` 和复现文档）、图、最终的结果和索引：

```bash
cd "$CI_DIR"
git pull -q --rebase --autostash origin 455-CI    # 先拉下另一个节点推的数据，结果才完整
# 每个问题都按 §3.7 写好说法后，按 §5.5 生成图和结果，审过 Lowlights 和 Highlights，在 ../result/README.md 的索引最上面加一行（见下）
git add followups.csv runs/<YYYYMMDD> ../result/<YYYYMMDD>-result.md ../result/README.md
git commit -q -m "[455-CI] <YYYY-MM-DD> result"
git pull -q --rebase --autostash origin 455-CI && git push -q origin 455-CI
git status -sb | head -1                # 不能有 [ahead N]
```

- **还有问题没有说法时不提交**：`make_report.py` 打了 `no follow-up` 的 WARNING，就先回到 §3.7。
- 不 force push，不改写历史；commit message 不加 `Co-Authored-By` trailer。

`recipes/result/README.md` 的索引表一场一行，最新的在最上面（英文）：

```markdown
| Session | Scenario | Image | ATOM / aiter | Result |
|---|---|---|---|---|
| [<YYYY-MM-DD>](<YYYYMMDD>-result.md) | MLPerf Endpoint + 8K/1K | `gfx1250-atom-ci455-<YYYYMMDD>` | `<sha 前 9 位>` / `<sha 前 9 位>` | e.g. 6/8 passed, ❌ 1, ⚠️ 2 |
```

**最后给出结果 md 文件的路径。** push 成功后，在本场的收尾消息里写出它的仓库路径和 GitHub 链接。`make_report.py` 输出的最后一行就是它的本地路径。例如：

- `recipes/result/20261114-result.md`
- https://github.com/ROCm/ATOM/blob/455-CI/recipes/result/20261114-result.md

## 6. 待补充

- 统一后的 MLPerf Endpoint bench 还没在 455 上实际跑过。第一场要确认四个模型都能跑完，尤其是第一次跑 agentic 的 DeepSeek R1 和 Qwen-35B-A3B。
