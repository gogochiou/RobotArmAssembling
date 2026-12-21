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
  - 預設群組：`ladder`（全部 7 場景）、`quick`（`rod_standard,rod_tight_02mm,rod_no_chamfer,rod_noisy_ft`）
  - 可單選或逗號多選的 7 個場景名稱：
    1. `rod_standard`（8 mm 圓柱、0.507 mm 間隙、有倒角、理想 F/T）
    2. `rod_tight_02mm`（8 mm 圓柱、0.20 mm 緊間隙）
    3. `rod_tight_01mm`（8 mm 圓柱、0.10 mm 超緊間隙）
    4. `rod_no_chamfer`（8 mm 圓柱、無倒角 0/0 mm）
    5. `rod_noisy_ft`（8 mm 圓柱、LPF + 雜訊 + 偏壓）
    6. `rod_jac_wrench`（8 mm 圓柱、改用關節反推 wrench_jac）
    7. `rect_peg_aligned`（12×8 mm 矩形插銷）

- `--policies` ： `spiral`、`admittance`（逗號分隔，預設 `spiral,admittance`）

- `--controllers`：`impedance`、`diff_ik`（逗號分隔，預設 `impedance,diff_ik`）
  
- `--episodes N`：每組跑幾回合隨機偏移（預設 `6`）

- `--seed <整數>`：隨機種子（預設 `42`）

- `--out-dir <路徑>`：輸出資料夾（預設 `outputs/benchmark`，自動產出 `summary.csv`、`episodes.csv`、`report.md`、`difficulty_ladder.png`、`ft_trace_<scenario>.png`）