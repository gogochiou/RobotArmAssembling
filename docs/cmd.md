# How to use the works

> 紀錄各階段的環境安裝、互動檢視、訓練、基準評測與測試指令（Windows PowerShell / `uv`）。

### 環境安裝

```powershell
# 1. 基礎環境（輕量 CPU：Phase 1–5 模擬、控制器、規則策略與測試）
uv sync

# 2. 安裝 Phase 6 RL 環境（自動從 pytorch-cu126 索引安裝 CUDA 版 PyTorch、Gymnasium、TensorBoard）
uv sync --extra rl

# 3. 確認 PyTorch CUDA / GPU 是否就緒
uv run python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

### Phase 1

完成扭力和位置控制，可以通過下面的指令來啟動，其中可以發現 : 
- Position Diff-IK 追蹤極銳利
- Torque Impedance 在高速移動時會略為順從讓位，這正是 Phase 2 接觸對接時避免卡死的關鍵特性

```powershell
# 1. 用力矩阻抗控制看 3D 追蹤
uv run python scripts/run_phase1_tracking.py --mode impedance --viewer

# 2. 用位置 Diff-IK 看同一條軌跡的 3D 追蹤
uv run python scripts/run_phase1_tracking.py --mode diff_ik --viewer

# 3. 繪製圖
uv run python scripts/run_phase1_tracking.py
## --mode {compare,impedance,diff_ik}
## --viewer
## --plot-out <路徑>
```

### Phase 2

```powershell
# 1. 預設（圓柱插銷 + 力矩阻抗）3D 互動檢視
uv run python scripts/run_phase2_sanity.py --viewer

# 2. 切換為位置控制（Diff-IK）檢視接觸力
uv run python scripts/run_phase2_sanity.py --controller diff_ik

# 3. 切換為 12x8 mm 矩形插銷
uv run python scripts/run_phase2_sanity.py --workpiece rect --viewer

# 4. 繪製圖
uv run python scripts/run_phase2_sanity.py
## --workpiece {rod,rect}
## --controller {impedance,diff_ik}
## --viewer
## --plot-out <路徑>
```

### Phase 3

```powershell
# 1. 力矩導引導納 + 位置控制 Diff-IK（最快，3D 觀看直接往偏心孔心直線收斂）
uv run python scripts/run_phase3_baselines.py --viewer --policy admittance --controller diff_ik

# 2. 力矩導引導納 + 力矩阻抗控制
uv run python scripts/run_phase3_baselines.py --viewer --policy admittance --controller impedance

# 3. 盲目阿基米德螺旋搜尋 + 力矩阻抗控制
uv run python scripts/run_phase3_baselines.py --viewer --policy spiral --controller impedance

# 4. 改用關節反推 wrench_jac 通道跑 10 回合對比
uv run python scripts/run_phase3_baselines.py --wrench jac --episodes 10

# 5. 繪製圖
uv run python scripts/run_phase3_baselines.py
## --policy {both,spiral,admittance}
## --controller {impedance,diff_ik,both}
## --episodes N
## --offset-mm <mm>
## --seed <整數>
## --wrench {ft,jac}
## --viewer
## --plot-out <路徑>
```

### Phase 4

```powershell
# 1. 完整 7 場景難度梯度評測（7 場景 × 4 組合 × 6 回合）
uv run python scripts/run_benchmark.py --episodes 6

# 2. 快速 4 場景評測
uv run python scripts/run_benchmark.py --scenarios quick --episodes 4

# 3. 只看某一個特定場景（例如無倒角，會自動畫該場景的 6D F/T 診斷圖）
uv run python scripts/run_benchmark.py --scenarios rod_no_chamfer --episodes 6 --out-dir outputs/bench_no_chamfer

# 4. 只看特定「場景 × 策略 × 控制器」的數據與 6D F/T 曲線
uv run python scripts/run_benchmark.py --scenarios rect_peg_aligned --policies admittance --controllers diff_ik --episodes 6 --out-dir outputs/bench_rect

```

完整參數清單
- `--scenarios` : 場景選擇，預設 `ladder`
  - 預設群組：`ladder`（Phase 4 全部 7 場景）、`quick`（`rod_standard,rod_tight_02mm,rod_no_chamfer,rod_noisy_ft`）、`6dof`（Phase 5 全部 6 個 6-DoF 場景）、`all`（全部 13 場景）
  - 可單選或逗號多選的 Phase 4（7 個垂直場景）：
    1. `rod_standard`（8 mm 圓柱、0.507 mm 間隙、有倒角、理想 F/T）
    2. `rod_tight_02mm`（8 mm 圓柱、0.20 mm 緊間隙）
    3. `rod_tight_01mm`（8 mm 圓柱、0.10 mm 超緊間隙）
    4. `rod_no_chamfer`（8 mm 圓柱、無倒角 0/0 mm）
    5. `rod_noisy_ft`（8 mm 圓柱、LPF + 雜訊 + 偏壓）
    6. `rod_jac_wrench`（8 mm 圓柱、改用關節反推 wrench_jac）
    7. `rect_peg_aligned`（12×8 mm 矩形插銷）
  - 可單選或逗號多選的 Phase 5（6 個 6-DoF 場景）：
    8. `horizontal_rod`（水平面朝 -X、`mouth=(0.55,0,0.55)`、8 mm 圓柱、±5 mm uv、開啟手臂碰撞）
    9. `tilted_30deg_rod`（傾斜 30°、`mouth=(0.50,0,0.30)`、8 mm 圓柱、±5 mm uv、±2 mm 軸向 w）
    10. `rod_tilt_3deg`（垂直 8 mm 圓柱、±4 mm uv、±3° roll/pitch 傾角）
    11. `rect_yaw_15deg`（垂直 12×8 mm 矩形插銷、±4 mm uv、±15° yaw）
    12. `horizontal_payload_err`（水平 8 mm 圓柱、±4 mm uv、±2° 傾角、法蘭本體偏壓 + ±50 g / 15 mm 負載誤差，自動啟用 3 姿態 `multi_pose_lsq`）
    13. `horizontal_rect_6dof`（水平 12×8 mm 矩形、±3.5 mm uv、±1.5 mm w、±2° 傾角、±10° yaw、含雜訊與本體偏壓）

- `--policies` ： `spiral`、`admittance`、`tilt_align`（逗號分隔，預設 `spiral,admittance`）

- `--controllers`：`impedance`、`impedance_se3`、`diff_ik`（逗號分隔，預設 `impedance,diff_ik`）

- `--episodes N`：每組跑幾回合隨機偏移（預設 `6`）

- `--seed <整數>`：隨機種子（預設 `42`）

- `--out-dir <路徑>`：輸出資料夾（預設 `outputs/benchmark`，自動產出 `summary.csv`、`episodes.csv`、`report.md`、`difficulty_ladder.png`、`ft_trace_<scenario>.png`）

### Phase 5

完成 SE(3) 任務座標系、張量旋轉阻抗＋平滑雙對角慣量阻尼＋Exact Active RCC（`impedance_se3`）、雙模式線上偏壓／負載辨識（`body_frame` / `multi_pose_lsq`）、6D Swing×Twist 導納（含 `τ_axial` Yaw 對齊）與 Baseline 3（`tilt_align`）。

#### 1. 互動式 6-DoF 對接展示（`scripts/run_phase5_6dof.py`）

```powershell
# 1. 3D 互動檢視：水平側插（6D 導納 + SE(3) 慣量阻抗 & Exact Active RCC）
uv run python scripts/run_phase5_6dof.py --pose horizontal --policy admittance --controller impedance_se3 --viewer

# 2. 3D 互動檢視：30° 傾斜孔座（含 ±2 mm 軸向高度誤差）
uv run python scripts/run_phase5_6dof.py --pose tilted30 --policy admittance --controller impedance_se3 --viewer

# 3. 3D 互動檢視：主動傾斜對齊 Baseline 3（垂直／水平／傾斜皆可切換）
uv run python scripts/run_phase5_6dof.py --pose vertical --policy tilt_align --controller impedance_se3 --viewer

# 4. 無視窗多回合測試並輸出任務系 6D F/T 診斷圖
uv run python scripts/run_phase5_6dof.py --pose horizontal --policy admittance --controller impedance_se3 --episodes 3 --plot-out outputs/phase5_horizontal_trace.png
## --pose {vertical,horizontal,tilted30}                 # 預設 horizontal
## --policy {spiral,admittance,tilt_align,rl_residual}   # 預設 admittance（rl_residual 為 Phase 6 部署策略）
## --rl-checkpoint <路徑>                                # --policy rl_residual 時載入的 Actor-Only .pt（預設 checkpoints/phase6/rod_vices10d.pt）
## --force-limit <N>                                     # --policy rl_residual 時的 FORGE 接觸力上限 [N]（預設 14.0）
## --controller {impedance,impedance_se3,diff_ik}        # 預設 impedance_se3（rl_residual 僅支援力矩阻抗控制，會拒絕 diff_ik）
## --episodes N                                          # 預設 3（--viewer 模式固定跑 1 回合）
## --seed <整數>                                         # 預設 42
## --max-duration <秒>                                   # 預設 55.0
## --viewer                                              # 開啟即時 MuJoCo 3D 檢視器
## --plot-out <路徑>                                     # 選填：輸出 6D F/T 曲線圖 PNG
```

#### 2. 6-DoF 多演算法基準評測（`scripts/run_benchmark.py`）

```powershell
# 1. 完整 Phase 5 6-DoF 基準評測（6 場景 × 3 策略 × 2 控制器 × 6 回合）
uv run python scripts/run_benchmark.py --scenarios 6dof --policies spiral,admittance,tilt_align --controllers impedance_se3,diff_ik --episodes 6 --out-dir outputs/benchmark_6dof

# 2. 單獨測水平 + 全 6-DoF 矩形綜合題（或水平負載誤差場景）
uv run python scripts/run_benchmark.py --scenarios horizontal_rect_6dof,horizontal_payload_err --policies admittance --controllers impedance_se3,diff_ik --episodes 6 --out-dir outputs/bench_6dof_hard

# 3. 消融對比：舊版 unit_mass 阻抗 (impedance) vs. SE(3) 慣量阻抗 + Active RCC (impedance_se3)
uv run python scripts/run_benchmark.py --scenarios horizontal_rod,rod_tilt_3deg --policies admittance --controllers impedance,impedance_se3 --episodes 6 --out-dir outputs/bench_ablation

# 4. 驗證 Baseline 3 (tilt_align) 於無倒角場景的改善
uv run python scripts/run_benchmark.py --scenarios rod_no_chamfer --policies spiral,admittance,tilt_align --controllers impedance_se3,diff_ik --episodes 6 --out-dir outputs/bench_no_chamfer_p5

# 5. 一次跑完 Phase 4 + Phase 5 全部 13 個場景
uv run python scripts/run_benchmark.py --scenarios all --policies spiral,admittance,tilt_align --controllers impedance_se3,diff_ik --episodes 6 --out-dir outputs/benchmark_all
```

### Phase 6

完成路線 A（嚴格無視覺、$\mathrm{SE}(3)$ 左不變殘差強化學習 + Passive VICES 10D 動態剛度調節 + FORGE 接觸力條件化）：以純 PyTorch Asymmetric PPO（雙獨立右對齊因果 1D-CNN、Truncated GAE Bootstrapping、Zero-Init Unbounded Gaussian）僅在垂直孔訓練，即可 Zero-Shot 遷移至水平／30° 傾斜孔座；部署端 `RLResidualPolicy` 整合 Phase 5 `body_frame` / `multi_pose_lsq` 偏壓補償、孔內 Safety Shield 與低力容忍不彈回 `SEATED` 鎖持，且在未安裝 `torch` 時可優雅降級不影響 Phase 1–5。

#### 1. 預訓練 Actor-Only 權重一覽（`checkpoints/phase6/`）

所有 `.pt` 僅包含輕量 Actor 權重與完整 `obs_cfg`/`action_cfg`（零 Critic 鍵，CPU 單步推論約 `0.21–0.27 ms`）：

| 權重路徑 | 動作空間 | 殘差基底 | 訓練課程與用途 |
| :--- | :--- | :--- | :--- |
| `checkpoints/phase6/rod_vices10d.pt` | `vices10d`（6D 位姿 + 4D 剛度） | `spiral_compliant` v2 | **主力圓柱專精**（純 Zero-Init，`rod_only`；5 姿態 Zero-Shot 70.0%，`tilted_30deg_rod` 100%） |
| `checkpoints/phase6/generalist_vices10d.pt` | `vices10d`（6D 位姿 + 4D 剛度） | `spiral_compliant` v2 | **主力泛化模型**（由 `rod_vices10d.pt` 遷移微調 `generalist`；5 姿態 ZS 70.0%，水平矩形 `horizontal_rect_6dof` 83%） |
| `checkpoints/phase6/rod_pose6d.pt` | `pose6d`（6D 位姿、固定剛度） | `spiral_compliant` v2 | Q3 消融對照組（固定剛度 vs. Passive VICES 10D） |
| `checkpoints/phase6/ablation_axial_rod_vices10d.pt` | `vices10d` | `compliant_axial` | 基底消融對照組（純盲推軸向基底 vs. `spiral_compliant`） |
| `checkpoints/phase6/ablation_axial_rod_pose6d.pt` | `pose6d` | `compliant_axial` | 基底消融對照組（6D + 純盲推軸向基底） |

#### 2. 互動式 3D 檢視 Zero-Shot RL 對接（`scripts/run_phase5_6dof.py`）

> 註：`run_phase5_6dof.py` 固定使用 8 mm 圓柱插銷；`--policy rl_residual` 僅支援力矩阻抗控制器（`impedance_se3` / `impedance`），搭配 `diff_ik` 會觸發安全護欄拋出 `ValueError`。若要評測水平／傾斜矩形孔與完整對比，請使用下方第 3 節 `scripts/run_phase6_eval.py`。

```powershell
# 1. 3D 互動檢視：RL-VICES10D Zero-Shot 水平側插（僅垂直訓練直接遷移水平）
uv run python scripts/run_phase5_6dof.py --pose horizontal --policy rl_residual --rl-checkpoint checkpoints/phase6/rod_vices10d.pt --controller impedance_se3 --viewer

# 2. 3D 互動檢視：RL-VICES10D Zero-Shot 30° 傾斜孔插拔（含 ±2 mm 軸向誤差）
uv run python scripts/run_phase5_6dof.py --pose tilted30 --policy rl_residual --rl-checkpoint checkpoints/phase6/rod_vices10d.pt --controller impedance_se3 --viewer

# 3. 3D 互動檢視：調整 FORGE 接觸力上限（例如 F_limit = 10 N）並檢視垂直孔
uv run python scripts/run_phase5_6dof.py --pose vertical --policy rl_residual --rl-checkpoint checkpoints/phase6/rod_vices10d.pt --force-limit 10.0 --viewer

# 4. 無視窗多回合測試並輸出任務系 6D F/T 診斷圖
uv run python scripts/run_phase5_6dof.py --pose horizontal --policy rl_residual --rl-checkpoint checkpoints/phase6/rod_vices10d.pt --episodes 3 --plot-out outputs/phase6_rl_horizontal.png
```

#### 3. 完整 Zero-Shot 跨姿態、消融與 FORGE 基準評測（`scripts/run_phase6_eval.py`）

評測 7 個場景（`rod_standard`、`rod_no_chamfer`、`horizontal_rod`、`tilted_30deg_rod`、`horizontal_payload_err`、`horizontal_rect_6dof`、`tilted_30deg_rect`）× 7 組策略（Phase 5 `Spiral`/`Admittance`/`TiltAlign` + Phase 6 `RL-VICES10D`/`RL-Pose6D`/`RL-Generalist`/`RL-Axial`）於 `impedance_se3` 上的表現，並執行 FORGE `F_limit ∈ {8, 12, 14, 18} N` 掃描。

輸出檔（預設位於 `outputs/benchmark_phase6/`）：`report.md`、`summary.json`、`summary.csv`、`episodes.csv`、`zero_shot_comparison.png`、`ft_trace_*.png`、`vices_stiffness_trace_*.png`、`forge_sweep.png`。

```powershell
# 1. 執行完整 Phase 6.3 Zero-Shot + 消融 + FORGE 掃描基準（約 25 分鐘）
uv run python scripts/run_phase6_eval.py

# 2. 快速驗證（每格 2 回合、略過 FORGE 掃描）
uv run python scripts/run_phase6_eval.py --num-episodes 2 --skip-forge --out-dir outputs/benchmark_phase6_quick

# 3. 自訂隨機種子與 FORGE 力上限
uv run python scripts/run_phase6_eval.py --num-episodes 6 --forge-episodes 4 --force-limit 14.0 --seed 42 --out-dir outputs/benchmark_phase6
## --out-dir <路徑>         # 輸出資料夾（預設 outputs/benchmark_phase6）
## --num-episodes N         # Suite 1 每格隨機回合數（預設 6）
## --forge-episodes N       # Suite 2 FORGE 掃描每格回合數（預設 4）
## --force-limit <N>        # Suite 1 RL 策略預設 F_limit [N]（預設 14.0）
## --max-duration <秒>      # 單局最大時長 [s]（預設 55.0）
## --seed <整數>            # 主隨機種子（預設 42）
## --skip-forge             # 略過 Suite 2 FORGE 掃描
```

#### 4. Asymmetric PPO GPU 訓練、續訓與單檔評測（`scripts/train_phase6_rl.py`）

```powershell
# 1. 快速冒煙測試（驗證環境、CUDA 與 PPO 更新流程，數十秒完成）
uv run python scripts/train_phase6_rl.py --action-mode vices10d --base-mode spiral_compliant --curriculum-profile rod_only --smoke --device cuda

# 2. 從頭 Zero-Init 訓練圓柱專精 10D Passive VICES（RTX 3060 Ti + 16 Workers）
uv run python scripts/train_phase6_rl.py --action-mode vices10d --base-mode spiral_compliant --curriculum-profile rod_only --num-envs 16 --total-steps 4096000 --max-episode-steps 800 --w-peak 2.0 --device cuda --save-dir outputs/phase6_train/v2_rod_vices10d --output-ckpt checkpoints/phase6/rod_vices10d.pt

# 3. 從頭 Zero-Init 訓練 6D 固定剛度消融對照組（pose6d）
uv run python scripts/train_phase6_rl.py --action-mode pose6d --base-mode spiral_compliant --curriculum-profile rod_only --num-envs 16 --total-steps 4096000 --max-episode-steps 800 --w-peak 2.0 --device cuda --save-dir outputs/phase6_train/v2_rod_pose6d --output-ckpt checkpoints/phase6/rod_pose6d.pt

# 4. 遷移訓練泛化模型（由圓柱權重初始化 Actor + 8 iters Critic Warm-Up）或直接續訓 Stage 3
uv run python scripts/train_phase6_rl.py --action-mode vices10d --base-mode spiral_compliant --curriculum-profile generalist --init-actor checkpoints/phase6/rod_vices10d.pt --critic-warmup-iters 8 --start-stage 2 --num-envs 16 --total-steps 4000000 --max-episode-steps 800 --w-peak 2.0 --device cuda --save-dir outputs/phase6_train/generalist_s2_s3 --output-ckpt checkpoints/phase6/generalist_vices10d.pt

# 5. 從完整訓練中斷檔續訓（保留優化器、Critic、步數與課程階段）
uv run python scripts/train_phase6_rl.py --action-mode vices10d --base-mode spiral_compliant --curriculum-profile generalist --resume outputs/phase6_train/generalist_s2_s3/resume_latest.pt --total-steps 6000000 --device cuda

# 6. 單獨評測某份 Actor-Only .pt 權重（輸出各幾何成功率、耗時與 p95 峰值力 JSON）
uv run python scripts/train_phase6_rl.py --eval-only checkpoints/phase6/rod_vices10d.pt --curriculum-profile rod_only --start-stage 2 --eval-episodes 8 --max-episode-steps 800

# 7. 開啟 TensorBoard 檢視訓練曲線與課程晉級紀錄
uv run tensorboard --logdir outputs/phase6_train
```

`scripts/train_phase6_rl.py` 常用參數清單：
- `--action-mode {pose6d,vices10d}`：動作空間，預設 `vices10d`
- `--base-mode {compliant_axial,zero,spiral_compliant}`：殘差基底（CLI 預設 `compliant_axial`，推薦實戰使用 `spiral_compliant`）
- `--curriculum-profile {rod_only,generalist}`：4 階段課程配置（預設 `generalist`）
- `--num-envs N` / `--num-steps N` / `--total-steps N`：平行 MuJoCo Worker 數（預設 `12`）、每次 rollout 步數（預設 `256`）、總訓練步數（預設 `2000000`）
- `--max-episode-steps N`：單局最大步數（50 Hz，預設 `300`；`spiral_compliant` 建議 `800`）
- `--start-stage {0,1,2,3}`：起始課程階段（訓練預設 `0`；`--eval-only` 省略時讀取權重內嵌階段，傳 `0` 可強制評測 Stage 0）
- `--lr` / `--min-lr` / `--ent-coef` / `--init-sigma` / `--max-sigma` / `--target-kl`：PPO 超參數（預設 `3e-4` / `3e-5` / `0.0015` / `0.22` / `0.60` / `0.03`）
- `--w-xy` / `--w-peak`：選填覆寫獎勵之橫向引導與 FORGE 500 Hz 超力罰權重（如 `--w-peak 2.0`）
- `--init-actor <ckpt.pt>` + `--critic-warmup-iters N`：以既有 Actor 權重初始化並先暖機 Critic 再聯合更新
- `--resume <resume_latest.pt>`：從完整訓練狀態續訓
- `--eval-only <ckpt.pt>` + `--eval-episodes N`：只做純 CPU 確定性評測（自動還原權重內嵌之 `obs_cfg` / `action_cfg`）
- `--bc-warmstart`（選用消融，預設關閉）：啟用專家行為複製預訓練 + Critic 暖機
- `--device {auto,cuda,cpu}`、`--seed`、`--save-dir`、`--output-ckpt`、`--smoke`

### 測試（Pytest）

```powershell
# 執行全套 Phase 1–6 回歸與單元測試（共 119 項）
uv run pytest -v

# 只跑 Phase 5 各小階段測試
uv run pytest tests/test_phase5_1_env.py -v        # 5.1：6-DoF 環境、IK 可達性與感測模型
uv run pytest tests/test_phase5_2_ctrl.py -v       # 5.2：SE(3) 阻抗、平滑雙對角阻尼與 Exact Active RCC
uv run pytest tests/test_phase5_3_policies.py -v   # 5.3：6D 策略、10 參數負載辨識與 TiltAndAlign

# 只跑 Phase 6 各小階段測試
uv run pytest tests/test_phase6_1_rl_env.py -v     # 6.1：Gym 環境、SE(3) 不變性、防弊獎勵、摩擦物理與提速
uv run pytest tests/test_phase6_2_trainer.py -v    # 6.2：因果 1D-CNN、梯度隔離、截斷 GAE、spiral v2 與 PPO
uv run pytest tests/test_phase6_3_deploy.py -v     # 6.3：RLResidualPolicy 部署、Safety Shield、無 torch 降級與整合
```
