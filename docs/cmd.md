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
```

### Phase 2

```powershell
# 1. 預設（圓柱插銷 + 力矩阻抗）3D 互動檢視
uv run python scripts/run_phase2_sanity.py --viewer

# 2. 切換為位置控制（Diff-IK）檢視接觸力
uv run python scripts/run_phase2_sanity.py --controller diff_ik

# 3. 切換為 12x8 mm 矩形插銷
uv run python scripts/run_phase2_sanity.py --workpiece rect --viewer
```