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
| 錄製 | `scripts/exp/record.sh --task <t> --method sm\|teleop --num N` | 任何人 | simulator 環境（sm：Colab VM 或任何 GPU；teleop：能開 Isaac Sim 視窗的桌面環境） |
| 發佈新版本 | `scripts/exp/publish.sh --task <t> --version vN --base vM --add <repos>`，確認後加 `--push` | 只有 dataset 維護者 | general 環境 |
| 訓練 | `scripts/exp/train.sh --task <t> --data vN --policy <p>` | 任何人 | general 環境 |
| 評估 | `scripts/exp/eval.sh --task <t> --run <job>` | 任何人 | simulator + general 環境 |

## 2. 規範與執行方式

| 規範 | 原因 | 由誰把關 |
|---|---|---|
| 任何人都不能直接寫入已發佈的 dataset。每次錄製都存成新的貢獻資料集 `phy-ai-11/<task>-contrib-<who>-<method>-<time>`。 | 兩個人同時寫入同一份 dataset 可能把它弄壞，舊的實驗結果也會無法重現。 | `record.sh` 每次都建立新的 repo；HF org 權限設定為只有維護者能寫入正式 dataset。 |
| 正式版本用 tag `v1`、`v2`…，發佈後永遠不再修改。 | 每次訓練都對應到固定的資料。 | `publish.sh` 遇到已存在的 tag 會拒絕執行。 |
| 訓練只能指定 tag，不能用 `main`。 | 實驗跑到一半，資料不會被換掉。 | `train.sh --data` 只接受 `vN`。 |
| 程式碼沒有 commit 或沒有 push 時，不產生任何結果。 | 每份 dataset、checkpoint 和評估都會記錄它對應的 git commit；commit 必須在 GitHub 上，其他人才能重現。 | `record.sh`、`publish.sh`、`train.sh` 遇到已追蹤檔案有未 commit 的修改，或 commit 還不在 `origin` 上時，會拒絕執行。 |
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

3. 設定 git 名稱，會用在 repo 和 run 的名稱裡（`<who>`）：`git config user.name "<名字>"`。
4. 安裝環境（`make install-gen`、`make install-sim`）；在 Colab VM 上則執行：
   `scripts/colab/vm_run.sh -s <session> -e INSTALL_GEN=1 scripts/colab/setup_vm.sh`。

## 5. 錄製

State machine（headless，可以在 Colab VM 上跑）：

```bash
scripts/exp/record.sh --task cutlery_arrangement --method sm --num 200 --num_envs 4 \
    --note "v2：補桌面左側三分之一"
```

鍵盤 teleop（需要 Isaac Sim 視窗，所以要在有桌面的電腦或 Brev 的 noVNC 桌面上跑）：

```bash
scripts/exp/record.sh --task cutlery_arrangement --method teleop --num 20 --note "桌邊的困難位置"
```

如果要改錄製設定（物件位置範圍、光照範圍、state machine 常數），順序是：修改 → **commit** → 錄製。
dataset card 會自動附上這個任務的錄製設定和課程原始 repo 的差異，不用靠人記得改了什麼。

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

## 8. 評估

```bash
scripts/exp/eval.sh --task cutlery_arrangement --run <run 名稱>
```

這一步會用課程的 eval 檔跑 rollout，再用 `store.py compare` 和「這個 run 訓練時用的那個 dataset 版本」比較涵蓋範圍，
使用的是 `SPEC_DIR`（`my_specs/<task>/`，有 commit 進 git）裡填好的 spec。
結果存在 `outputs/eval/<run>/...`，同時寫進 W&B run 的 summary：`eval/<label>/success_rate`，
以及每個 spec 在 dataset 涵蓋範圍內、外的成功率；coverage 圖也會以圖片形式附上。

## 9. W&B

- Entity 是 `phy-ai-11`，每個任務一個 project（任務登記檔裡的 `WANDB_PROJECT`）。
- 在 run 列表中，用 tag `data:vN`、`policy:<p>`、`scratch`/`finetune`、`who:<名字>` 分組或篩選，
  並加上 `eval/.../success_rate` 欄位。
- run 的 config 裡有 `dataset.revision` 和一個 `exp` 區塊（dataset sha、git commit、完整指令）。
- checkpoint 存在 HF Hub，不存成 W&B artifact。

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
