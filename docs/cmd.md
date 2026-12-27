# How to use the works

> 紀錄一下各階段的呼叫指令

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
## --controller {impedance,diff_ik}、
## -viewer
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
## --pose {vertical,horizontal,tilted30}       # 預設 horizontal
## --policy {spiral,admittance,tilt_align}     # 預設 admittance
## --controller {impedance,impedance_se3,diff_ik}  # 預設 impedance_se3
## --episodes N                                # 預設 3（--viewer 模式固定跑 1 回合）
## --seed <整數>                               # 預設 42
## --max-duration <秒>                         # 預設 55.0
## --viewer                                    # 開啟即時 MuJoCo 3D 檢視器
## --plot-out <路徑>                           # 選填：輸出 6D F/T 曲線圖 PNG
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

### 測試（Pytest）

```powershell
# 執行全套 Phase 1–5 回歸與單元測試（共 84 項）
uv run pytest -v

# 只跑 Phase 5 各小階段測試
uv run pytest tests/test_phase5_1_env.py -v        # 5.1：6-DoF 環境、IK 可達性與感測模型
uv run pytest tests/test_phase5_2_ctrl.py -v       # 5.2：SE(3) 阻抗、平滑雙對角阻尼與 Exact Active RCC
uv run pytest tests/test_phase5_3_policies.py -v   # 5.3：6D 策略、10 參數負載辨識與 TiltAndAlign
```
