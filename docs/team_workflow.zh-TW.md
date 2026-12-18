# 團隊工作流程（phy-ai-11 組）

[English version](team_workflow.md)

這一頁是本組約定的 dataset、訓練和評估做法，目的是讓多人一起更新同一份 dataset 時，實驗不會混在一起。
規範由 `scripts/exp/` 裡的腳本執行：請用這些腳本，不要直接執行 `generate.py`、`teleop.py`、
`lerobot-train` 或 `rollout.py`。違反規範時，腳本會停下來並說明原因。

課程原本的流程請看 [Getting Started](getting_started.md)，這一頁只補充團隊協作的部分。

## 1. 流程

```text
 錄製（任何人）  ──▶  發佈 vN（維護者）  ──▶  訓練（任何人）  ──▶  評估 + compare（任何人）
 貢獻資料集             檢查、合併、人工確認、      使用 tag vN          rollout、涵蓋範圍分析、
 state machine 或 teleop  上傳、打 tag vN          記錄到 W&B           結果寫進 W&B
        ▲                                                                        │
        └──────────── 根據 compare 結果，團隊決定下一輪要補錄什麼 ◀───────────────┘
```

| 步驟 | 腳本 | 誰執行 | 執行環境 |
|---|---|---|---|
| 檢查任務能否開始錄製 | `scripts/exp/check_task.sh --task <t>` | 新增或修改任務的人 | simulator 環境 |
| 錄製 | `scripts/exp/record.sh --task <t> --method sm\|teleop --num N` | 任何人 | simulator 環境（sm：Colab、Brev 或有 RTX 顯卡的 Linux 電腦；teleop：能開 Isaac Sim 視窗的桌面環境） |
| 檢查覆蓋範圍 | `scripts/exp/inspect.sh --task <t> --data vN\|--repo <id>\|--dataset <dir>` | 任何人 | general 環境，任何電腦（不需要 GPU） |
| 發佈新版本 | `scripts/exp/publish.sh --task <t> --version vN --base vM --add <repos>`，確認後加 `--push` | 只有 dataset 維護者 | general 環境 |
| 訓練 | `scripts/exp/train.sh --task <t> --data vN --policy <p>` | 任何人 | general 環境 |
| 評估 | `scripts/exp/eval.sh --task <t> --run <job>` | 任何人 | simulator + general 環境 |

## 2. 規範與執行方式

| 規範 | 原因 | 由誰把關 |
|---|---|---|
| 任何人都不能直接寫入已發佈的 dataset。每次錄製都存成新的貢獻資料集 `phy-ai-11/<task>-contrib-<who>-<method>-<time>`。 | 兩個人同時寫入同一份 dataset 可能把它弄壞，舊的實驗結果也會無法重現。 | `record.sh` 每次都建立新的 repo；HF org 權限設定為只有維護者能寫入正式 dataset。 |
| 正式版本用 tag `v1`、`v2`…，發佈後永遠不再修改。 | 每次訓練都對應到固定的資料。 | `publish.sh` 遇到已存在的 tag 會拒絕執行。 |
| 訓練只能指定 tag，不能用 `main`。 | 實驗跑到一半，資料不會被換掉。 | `train.sh --data` 只接受 `vN`。 |
| 程式碼沒有 commit 或沒有 push 時，不產生任何結果。 | 每份 dataset、checkpoint 和評估都會記錄它對應的 git commit；commit 必須在 GitHub 上，其他人才能重現。 | `record.sh`、`publish.sh`、`train.sh`、`eval.sh` 遇到已追蹤檔案有未 commit 的修改，或 commit 還不在 `origin` 上時，會拒絕執行。W&B 的 run 保留訓練時的 commit，每次評估另外記錄在 `eval/<label>/git_commit`。 |
| 已推送的歷史永遠不改寫（不 force-push，不對已推送的 commit 做 squash 或 rebase）。 | dataset、checkpoint 和 W&B run 都指向某個 commit；改寫歷史會讓這些 commit 消失，結果就無法重現。 | 團隊約定；`main` 另有分支保護。PR 一律用 **Create a merge commit** 合併。 |
| 每個 episode 都記錄它的來源（錄製方法、操作者、seed、commit），以及任務本身的成功條件有沒有通過。 | 報告要寫各錄製方法的比例；teleop 的 episode 是操作者自己按 N 存的，state machine 用的是自己較寬鬆的判斷。 | `record.sh` 寫入 `meta/provenance.jsonl`；`publish.sh` 會剔除沒通過成功條件的 episode。 |
| 新版本發佈前要先有人看過。 | 涵蓋範圍的數字看不出夾取失敗或相機位置錯誤。 | `publish.sh` 先在本機建好資料並產生預覽圖，上傳（`--push`）是另一個獨立步驟。 |
| 所有 run 都記錄到 W&B team `phy-ai-11`，每個任務一個 project，名稱和 tag 用固定格式。 | 不同人、不同資料版本的 run 可以互相比較。 | `train.sh` 自動設定 entity、project、名稱、tag 和備註；`eval.sh` 把評估結果寫回同一個 run。 |
| 評估一律用課程的 eval 檔、固定的 seed 和回合數。 | 所有 checkpoint 都在相同的場景下比較。 | `eval.sh` 從任務登記檔讀取 `EVAL_FILE`、`EVAL_SEED`、`EVAL_ROUNDS`。 |
| token 不能進 repo。 | 課程規定，而且 repo 是共用的。 | token 放在 `~/.config/phy-ai-11/secrets.env`（權限 600），由腳本讀取。 |

## 3. Branch 規則

角色由權限控管（HF org 的角色、GitHub 的 branch protection），而不是靠 branch 區分：
每個角色都需要所有腳本，依角色拆成不同 branch，程式碼很快就會分歧。
Branch 依**改動內容**來開：

| Branch | 用途 |
|---|---|
| `main` | 穩定版：流程腳本、設定、填好的 spec。設有保護，只能透過經過 review 的 PR 修改。平常的錄製、訓練、評估都從這裡進行。 |
| `data/<版本>-<主題>`，例如 `data/v2-left-side` | 修改錄製設定（位置或光照範圍、state machine 常數）。從這個 branch 錄製（dataset card 會記錄 commit），發佈新版本前合併回 `main`。 |
| `task/<slug>` | Advanced 新任務，`check_task.sh` 印出 `TASK_READY` 後再合併。 |
| `fix/...`、`feat/...` | 修改腳本。 |

錄製或訓練前要先 commit **並 push**：commit 不在 `origin` 上時，腳本會拒絕執行。

## 4. 每個人只需做一次的設定

1. 接受 HF organization `phy-ai-11` 和 W&B team `phy-ai-11` 的邀請。
2. 建立存放 token 的檔案（絕對不要 commit）：

   ```bash
   mkdir -p ~/.config/phy-ai-11 && chmod 700 ~/.config/phy-ai-11
   cat > ~/.config/phy-ai-11/secrets.env <<'EOF'
   export HF_TOKEN=<你的 HF token，需要 write 權限>
   export WANDB_API_KEY=<你的 W&B API key>
   EOF
   chmod 600 ~/.config/phy-ai-11/secrets.env
   ```

3. 選一台機器跑模擬器（錄製、評估），並在上面設定一次：

   | 機器 | 錄製（sm） | Teleop | 評估 | 訓練 | 設定方式 |
   |---|---|---|---|---|---|
   | Colab L4 VM（已測試） | 可以 | 不行（沒有視窗） | 可以 | 可以 | 從自己的電腦操作，見下方 |
   | Brev VM，RTX 等級的 GPU（L4、L40S、A10、A6000） | 可以 | 可以（noVNC 桌面） | 可以 | 可以 | 在 VM 的 SSH shell 執行 `GIT_NAME=<名字> scripts/exp/setup.sh` |
   | 自己的 Linux 電腦（Ubuntu 22.04 以上、8 GB 以上的 RTX 顯卡） | 可以 | 可以 | 可以 | 可以 | `GIT_NAME=<名字> scripts/exp/setup.sh` |
   | Windows / WSL，或顯卡記憶體不到 8 GB | 不行 | 不行 | 不行 | 不行 | 只裝 `make install-gen`：發佈、verify、看資料、操作 VM |

   Isaac Sim 用光線追蹤算圖，所以沒有 RT core 的 A100、H100 跑不動，WSL 裡也跑不起來。
   `scripts/exp/setup.sh` 會檢查這些條件，不符合就停下並說明原因。它可以重複執行（失敗後修好再跑一次即可），
   成功時最後印出 `SETUP_OK`；加上 `--smoke` 會再錄 2 次嘗試，並把相機畫面存到 `outputs/smoke/` 供檢查。

   Colab VM：在自己的電腦上用 `colab` CLI 操作，不需要在 VM 上打字：

   ```bash
   colab new -s <session> --gpu L4
   colab upload -s <session> ~/.config/phy-ai-11/secrets.env /content/secrets.env
   scripts/colab/vm_run.sh -s <session> -e GIT_NAME=<名字> -e REPO_BRANCH=<分支> \
       -e SECRETS_SRC=/content/secrets.env scripts/colab/setup_vm.sh
   scripts/colab/vm_run.sh -s <session> --log setup_vm      # 等到出現 SETUP_VM_OK（約 25 分鐘）
   ```

   VM 上較久的工作一樣透過 `vm_run.sh` 執行（寫成腳本檔，用 nohup 在背景跑，log 在 `/content/logs/`），
   因為 `colab exec` 超過 30 秒沒有輸出就會斷線。VM 開著就會計算 compute unit，閒置也一樣：
   當天用完請執行 `colab stop -s <session>`。

## 5. 錄製

State machine（headless；Colab、Brev 或 Linux 電腦都可以）：

```bash
scripts/exp/record.sh --task cutlery_arrangement --method sm --num 200 \
    --note "v2：涵蓋評估範圍"
```

`--num_envs` 預設是 `auto`：依這台機器的顯卡記憶體和可用記憶體決定平行環境數（最多 4，開始時會印出來）。
State machine 不受即時速度限制，相機畫面留在記憶體裡，影片也平行編碼，所以不需要再調其他參數。
在 Colab L4 上，4 個環境大約 3～4 分鐘錄完 4 個 episode。可用記憶體不夠時，畫面會改寫到硬碟，只是變慢，結果不變。

用新設定長時間錄製之前，先在本地錄幾個 episode 檢查。這樣範圍設錯只浪費幾分鐘，
而不是整天的錄製、訓練和評估（v1 就是這樣浪費掉的）：

```bash
scripts/exp/record.sh --task cutlery_arrangement --method sm --num 8 --no-upload --note "pilot"
scripts/exp/inspect.sh --task cutlery_arrangement --dataset datasets/<repo id>
```

8 筆不可能填滿格子，這一步看的是起始位置和光照「有沒有落在 spec 範圍內」。確認這點，
並在錄製 log 的 `[Data Usage] x/y success` 確認大部分嘗試都成功，再開始正式錄製。

### 檢查 dataset 的覆蓋範圍

`inspect.sh` 不需要訓練或評估，就能看出一個 dataset 涵蓋了哪些範圍：每個面向在 spec 範圍的每一格裡
有幾個 episode（物件起始位置、燈光強度和色溫、名稱或顏色的指令說法）、哪些格子是空的，並畫出圖。
它只下載表格（幾十 MB，不含影片），任何裝了 general 環境的電腦都能跑。

```bash
scripts/exp/inspect.sh --task cutlery_arrangement --data v1                     # 已發佈的版本
scripts/exp/inspect.sh --task cutlery_arrangement --repo phy-ai-11/<contribution>  # 某人上傳的錄製
scripts/exp/inspect.sh --task cutlery_arrangement --dataset datasets/<repo id>   # 本機的錄製
```

圖存在 `stores/inspect-<名稱>/figures/`，每個物件一張、燈光一張。每一格依 episode 數上色
（粉紅：低於 spec 的最低筆數，綠色：達到或超過）。

每次錄完、發佈新版本前檢查各個 contribution、用某個版本訓練之前，都先跑一次。在這裡發現缺口幾乎不花成本；
等到訓練和評估之後才發現，會浪費一整天（v1 每個物件 0/9 格、燈光 2/12 格，錄完當下就看得出來）。
spec 的範圍是團隊希望涵蓋的範圍（`SPEC_DIR`，參考評估檔再加一些餘裕）；每格的最低筆數只代表那裡「有資料」，
不代表資料「夠」。

鍵盤 teleop（需要 Isaac Sim 視窗，所以要在有桌面的電腦或 Brev 的 noVNC 桌面上跑）：

```bash
scripts/exp/record.sh --task cutlery_arrangement --method teleop --num 20 --note "桌邊的困難位置"
```

如果要改錄製設定（物件位置範圍、光照範圍、state machine 常數），順序是：修改 → **commit** → 錄製。
dataset card 會自動附上這個任務的錄製設定和課程原始 repo 的差異，不用靠人記得改了什麼。
card 也會顯示這次錄製的覆蓋圖（`coverage/*.png`，由 `inspect.sh` 產生）；用 state machine 錄製時，還會顯示嘗試了幾次、存下幾次。失敗的嘗試不會進 dataset，但每一次嘗試都記錄在 `meta/attempt_log.jsonl`。每次失敗的嘗試也會錄成影片（front | wrist），存在錄製那台機器的 `datasets/<repo id>.exp/failed_videos/episode_<n>_failed.mp4`，在 dataset 之外，不會上傳；`<n>` 對應 log 裡 `[Data Usage]` 的編號。不想錄影就在 `record.sh` 加 `--no-failed-videos`。

teleop 時，如果按下 **N** 的當下任務的成功條件不成立，終端機會顯示警告；這類 episode 在發佈時會被剔除。

## 6. 發佈新版本（維護者）

```bash
scripts/exp/publish.sh --task cutlery_arrangement --version v2 --base v1 \
    --add phy-ai-11/cutlery-arrangement-contrib-alice-sm-20261205-0310 \
          phy-ai-11/cutlery-arrangement-contrib-bob-teleop-20261205-1122
```

這一步會下載所有來源、確認欄位一致、剔除沒通過成功條件的 episode、合併、產生 dataset card 和
`meta/provenance.jsonl`，並把預覽圖存到 `outputs/publish/<task>/<version>/preview/`。這時**還不會上傳**。
請先看預覽圖、跑 `verify`（指令會印在畫面上）、分享給組員確認，然後再執行：

```bash
scripts/exp/publish.sh --task cutlery_arrangement --version v2 --push
```

第一個版本使用 `--base none`。

## 7. 訓練

```bash
scripts/exp/train.sh --task cutlery_arrangement --data v2 --policy act
scripts/exp/train.sh --task cutlery_arrangement --data v2 --policy diffusion --steps 100000
```

`--policy` 可選 `act`、`diffusion`、`smolvla`、`groot`、`xvla`，預設參數都能在 24 GB 的 GPU（L4、RTX 4090）上跑。
其他 `lerobot-train` 參數放在 `--` 後面。

**有新版本後要重新訓練還是 fine-tune？** 每個版本報告用的正式結果，一律用該版本**從頭訓練**。
這樣前後對比反映的是資料的差異，而不是多訓練了幾步。`--finetune-from <job>`（從舊的 run 出發，
用完整的新 dataset、較少的步數）只用來快速確認方向，在 W&B 上會標記為 `finetune`。
兩種方式 LeRobot 都會用新 dataset 重新計算 normalization 統計值。

run 名稱格式：`<task>_<policy>_<vN>_s<seed>[_ft-<vM>]_<UTC 時間>`。checkpoint 會連同
`exp_manifest.json`（dataset sha、git commit、完整指令）上傳到 `phy-ai-11/<run 名稱>`。

**訓練被中斷**（spot VM 被回收、Colab 斷線）：`scripts/exp/train.sh --resume <run 名稱>` 會在同一台機器上從最後一個
checkpoint 繼續，沿用同一個 W&B run 和 Hub repo。LeRobot 每 20000 步存一次 checkpoint；在可能被中斷的機器上，
啟動時加 `-- --save_freq=10000`。

## 8. 評估

```bash
scripts/exp/eval.sh --task cutlery_arrangement --run <run 名稱>
```

這一步會用課程的 eval 檔跑 rollout，再用 `store.py compare` 和「這個 run 訓練時用的那個 dataset 版本」比較涵蓋範圍，
使用的是 `SPEC_DIR`（`my_specs/<task>/`，有 commit 進 git）裡填好的 spec。
結果存在 `outputs/eval/<run>/...`，同時寫進 W&B run 的 summary：`eval/<label>/success_rate`，
以及每個 spec 在 dataset 涵蓋範圍內、外的成功率；coverage 圖也會以圖片形式附上。

每個 episode 另外會在 `rollout.jsonl` 記錄指標（從模擬器讀取，模型看不到）：到達階段（0 沒抬起任何物體、
1 抬起一個、2 放好一個、3 放好一個並抬起另一個、4 兩個都放好）、每個物體最後離目標方格的距離、失敗原因
（wrong_side 放錯邊、never_grasped 沒夾到、dropped 掉落、imprecise 不夠準、timeout 超時；門檻在
`packages/simulator/src/simulator/utils/eval_metrics.py`），以及成功花的時間。
`outputs/eval/<run>/<label>/report.txt` 把它們整理成三欄（覆蓋內、覆蓋外、壓力測試），並附上
`figures/stage_funnel.png` 和 `figures/end_positions.png`。每個 episode 都會錄影（`videos/`，每支約 2 MB），
W&B 只上傳每種失敗原因各一支，加上 1～2 支成功的。

```bash
# 每輪最好的 1～2 個候選模型：加跑壓力測試（30 個錄製範圍外的固定起點）
scripts/exp/eval.sh --task cutlery_arrangement --run <run 名稱> --stress
# 試跑評估程式：結果只留在本機，允許未 commit 的程式碼
scripts/exp/eval.sh --task cutlery_arrangement --run <run 名稱> --rounds 4 --no-wandb
```

壓力測試的起點在 `exp/stress/cutlery_arrangement.jsonl`（由 `scripts/exp/make_stress_starts.py` 產生）。
**壓力測試範圍永遠不錄資料進去**，否則就量不到模型的泛化能力。

### 泛化測試（比較不同模型）

80 個固定起點，每個起點只讓**一個**條件超出 v2 的錄製範圍：物體超出 0.5–4 cm（G1）或 4–8 cm（G2）
（刀 −x、叉 +x、叉 −y）、燈光超出範圍（G3），或刀叉左右對調（G4）。報告裡的每個模型都跑同一份清單：

```bash
# 新的 run：官方 eval + 泛化測試
scripts/exp/eval.sh --task cutlery_arrangement --run <run 名稱> --gen --num_envs 4
# 官方 eval 已經跑過的 run：只跑泛化測試（這台機器上要有那個 eval 資料夾）
scripts/exp/eval.sh --task cutlery_arrangement --run <run 名稱> --gen --reuse outputs/eval/<run>/<label>_<時間> --num_envs 4
```

起點在 `exp/generalization/cutlery_arrangement.jsonl`（由 `scripts/exp/make_generalization_starts.py` 產生，
組別定義在 `CUTLERY_GENERALIZATION`）；第 *k* 行就是第 *k* 個 episode，`beyond` 欄位是它的組別。
結果在 `outputs/eval/<run>/<label>_<時間>/gen/`（`rollout.jsonl`、每組一行的 `report.txt`、`videos/`），
以及 W&B 的 `eval_gen/<label>/` 區塊。**這些範圍永遠不錄資料進去。**

### 怎麼解讀評估結果

| 現象 | 可能原因 | 下一步 |
|---|---|---|
| 覆蓋外差、覆蓋內好 | 資料覆蓋不足 | 補錄缺的格子（不可錄進壓力測試範圍） |
| 覆蓋內也差，loss 還在降 | 訓練不足 | 練久一點 |
| 覆蓋內差，大多 `never_grasped` | 抓取示範太少，或位置不準 | 多錄抓取資料；檢查影像 |
| 覆蓋內差，大多 `dropped` | 夾爪動作沒學好 | 調 chunk size 或 temporal ensembling |
| 第一個放好、第二個失敗（階段 2～3） | 長任務誤差累積 | 遙控錄製修正動作的示範 |
| 大多 `imprecise`，差 2～3 cm | 不夠精準 | 目標附近多錄資料，或練久一點 |
| 覆蓋內差，動作猶豫或抖動 | 模型把不同做法平均掉 | 考慮換模型（例如 Diffusion Policy） |
| 壓力測試差、官方好 | 超出資料範圍的泛化弱 | 影像 augmentation 或換模型，不靠補資料 |

## 9. W&B

- Entity 是 `phy-ai-11`，每個任務一個 project（任務登記檔裡的 `WANDB_PROJECT`）。
- 在 run 列表中，用 tag `data:vN`、`policy:<p>`、`scratch`/`finetune`、`who:<名字>` 分組或篩選，
  並加上 `eval/.../success_rate` 欄位。
- run 的 config 裡有 `dataset.revision` 和一個 `exp` 區塊（dataset sha、git commit、完整指令）。
- checkpoint 存在 HF Hub，不存成 W&B artifact。

### W&B 上的評估結果（給組員和 agent 讀取）

每次評估都記在它的訓練 run 裡，每種評估一個區塊：`eval/<label>/`（官方）、`eval_stress/<label>/`、
`eval_gen/<label>/`（泛化測試），換 action horizon 的則是 `eval_hN/`、`eval_stress_hN/`、`eval_gen_hN/`。
每個區塊有 `metrics` 表（每組的成功數、95% 區間、階段、失敗原因）、`episodes` 表（每個 episode 一行）和影片。

- **瀏覽：** 每個 run 的已存 view「Evaluation」會顯示全部區塊。有新的評估後重建它：
  `uv run --no-project --with wandb-workspaces python scripts/exp/wandb_view.py --run-id <run id> --view-url <view 網址>`
  （其他 run 用 `--name "<新 view 名稱>"`）。不要用「載入再儲存」的方式改 view，那會把表格的排版重設。
- **抓數字：** summary 裡有 `<區塊>/<label>/success_rate` 和 `/runs`；每個 episode 的原始紀錄是 run 的檔案，
  例如 `<label>_<時間>/gen/rollout.jsonl` 和 `<label>_<時間>/gen/report.json`：

```python
import json, wandb
run = wandb.Api().run("phy-ai-11/cutlery-arrangement/<run id>")
print(run.summary["eval_gen/last_seed42_n50/success_rate"])
f = next(f for f in run.files() if f.name.endswith("gen/rollout.jsonl"))
f.download(root="wandb_files", replace=True)
episodes = [r for r in map(json.loads, open(f"wandb_files/{f.name}")) if r.get("type") == "episode"]
```

每個 episode 有 `status`、`factors`（起點位置、燈光）、`instruction` 和 `metrics`（階段、失敗原因、
每個物體的最終距離）。泛化測試中，第 *k* 個 episode 的組別是起點清單第 *k* 行的 `beyond` 欄位。

## 10. 新增任務（Advanced Level）

1. 依照 [Adding a New Task](adding_new_task.md) 寫好任務：使用自己的 USD 素材（不能重複使用 Entry Level 提供的
   USD 檔），並準備自己的 eval 檔，以及 `specs/<task>/` 底下的 spec。
2. 把 `exp/tasks/_template.env` 複製成 `exp/tasks/<task>.env` 並填好。
3. 執行 `scripts/exp/check_task.sh --task <task>`，必須印出 `TASK_READY`。
4. 沒有 state machine 的任務用 `--method teleop` 錄製。其他流程都不用改：
   成功紀錄用的是這個任務自己的 `success` 判斷。

## 11. 交報告前

- 把 dataset 和表現最好的 checkpoint 在 Hub 上改成**公開**（報告需要公開連結）；
  專案進行期間它們是私人的（`exp/config.env` 裡的 `HF_PRIVATE=1`）。
- 各錄製方法的 episode 數：最終版本 dataset card 裡的「Episodes per collection method」表格。
- dataset 和 checkpoint 的 commit hash：在 dataset card 和 `exp_manifest.json` 裡。

## 12. 編輯報告

報告是 `main` 分支上 `report/` 裡的 LaTeX。每個部分各有自己的檔案，大家很少會改到同一行：

| 部分 | 檔案 | 負責人 |
|---|---|---|
| Entry Level、ACT、整體架構 | `report/main.tex` | 一位維護者 |
| Diffusion Policy | `report/diffusion/*.tex`（見該資料夾的 `README.md`） | Diffusion 負責人 |
| Advanced Level 任務 | `report/advanced/*.tex`（見該資料夾的 `README.md`） | Advanced 負責人 |
| 圖 | `report/figures/`（Advanced 的圖加 `adv_` 前綴），統計圖由 `report/scripts/make_figures.py` 產生 | 加圖的人 |

1. 從 `main` 開分支：`git switch main && git pull && git switch -c report/<part>`。
2. 只改自己的檔案。`\todo{...}` 會顯示成紅字，請換成內容或刪掉。
   需要改 `main.tex` 時，請找維護者，或在 pull request 裡說明。
3. push 後開 pull request 到 `main`。只要 push 有動到 `report/`，GitHub Actions（「Report PDF」）
   就會編譯報告；PDF 在該次執行頁面的 Artifacts（`report-pdf`）下載。執行結果也會印出頁數和剩下的 TODO 數量。
   `main` 最新的 PDF 一律放在 release **report-latest**（repo 頁面 → Releases），檔名是 `11_cp_report.pdf`。
4. 想在本機編譯（非必要）：在 `report/` 執行 `latexmk -pdf main.tex`（TeX Live 或 MiKTeX）。
   `main.pdf` 和編譯產生的檔案不會 commit。

限制：英文，含參考文獻和附錄最多 **15 頁**；以 `<group-id>_cp_report.pdf` 上傳到 E3。
報告裡的數字要來自 `outputs/eval/.../report.md` 或 W&B 專案，不要從聊天紀錄手抄。
