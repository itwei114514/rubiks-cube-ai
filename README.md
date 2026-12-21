# 三阶魔方复原 Agent —— 扩散距离 ResMLP + 束搜索 + 3D 网页

> 项目：`Rubik's Cube_agent`
> GitHub：https://github.com/itwei114514/rubiks-cube-ai
> 硬件：NVIDIA RTX 5060 Ti（8 GB，实际可用约 6.3 GB）
> 环境：Python 3.12.10 · torch 2.11.0+cu128 · CUDA 12.8 · sm_120 (Blackwell)

一个**零人工知识**的三阶魔方求解 Agent：
训练数据完全由“从复原态随机打乱”自动生成（无监督/自监督），
网络学习“状态 → 到复原态的扩散距离”，求解时用**束搜索**寻找复原路径，
并配套一个**实时 3D 网页**（可打乱、可 AI 复原演示、可自定义盘面）。
基础版还支持手机实时相机中的 3×3 取景网格、直接颜色统计识别、低一致性纠错、
整态合法性检查与 3D 复原演示。网页识图不调用深度学习模型。

---

## 1. 技术方案

| 组件 | 实现 |
|---|---|
| 状态表示 | 54 贴纸 × 6 颜色 **one-hot → 324 维** |
| 动作 | **QTM**，12 种（U,D,L,R,F,B × 顺/逆 90°） |
| 网络 | **ResMLP**：输入 324 → Linear(1024)+BN+ReLU → **4 个残差块**(1024↔768) → Linear(1) |
| 输出 | 1 维标量：预测扩散距离（到复原态的步数） |
| 损失 | SmoothL1 / Huber（预测距离 vs 随机游走深度），也可 MSE |
| 数据 | 在线生成随机游走，`K_max = 60`，记录所有前缀 `(state, depth)` |
| 训练 | FP16 AMP + **余弦 LR 调度**，Adam，batch=61440（num_walks=1024），支持断点续训 |
| 求解 | GPU 向量化束搜索（**全局去重**），`beam` 可选 1024/2048/4096/5120，`max_depth` 默认 100 |
| 模型 | **单 agent（1e10 训练）**，主权重 `ckpt/agent_1e10.pt` |

**核心思想**：扩散距离 = 随机游走到达该状态的步数 `k`，不需要人工标注、也不需要最优求解器；
它与真实最短距离强相关。网络学到这个“粗糙但有用”的距离打分，束搜索据此把每个状态逼近复原态。

---

## 2. 项目结构

```
Rubik's Cube_agent/
  README.md  config.py  requirements.txt  .gitignore  .gitattributes
  cube/        state.py(魔方状态/动作/校验)  scramble.py(在线随机游走/打乱)
  model/       resmlp.py(ResMLP)  train.py(FP16 训练+余弦LR+续训)
  solve/       beam.py(GPU 向量化束搜索+去重)  multiagent.py  agent.py(加载/求解)
  vision/      # 3×3 颜色统计、六面拼装、严格校验、命令行导入
  server.py    # 网页后端(FastAPI + 识别/校验/求解接口)
  train_main.py  evaluate.py  run_demo.py
  eval_1000.py  eval_stats.py  run_serial_beams.py  compare_models.py   # 评测脚本
  start_ui.bat # 一键开启网站
  ui/          index.html  app.js  style.css   # 实时 3D 网页
  ckpt/        agent_1e10.pt(主模型)  README.md  agent0_train.pt(续训)  not_primary/(旧权重)
```

---

## 3. 用法

### 训练
```powershell
# 用满 5h 预算(自适应步数, 吃远超 1e8 的样本)
python train_main.py --max_hours 5 --num_walks 1024 --num_agents 1

# 或按“总数据量”指定(例如 1e10 总量)
python train_main.py --total_data 10000000000 --num_walks 1024 --num_agents 1

# 断点续训(从上次保存的 agent0_train.pt 继续)
python train_main.py --total_data 10000000000 --num_walks 1024 --resume
```
主模型保存为 `ckpt/agent_1e10.pt`。

### 评测 / 演示
```powershell
python evaluate.py --num 50 --beam 4096
python run_demo.py --scramble "R U R' U'"
```

### 网页 UI(推荐)
```powershell
python server.py          # 或双击 start_ui.bat
# 浏览器打开 http://127.0.0.1:8000/
```

服务默认监听 `0.0.0.0:8000`，启动窗口会额外打印一个局域网地址。手机与电脑
连接同一 Wi-Fi 后，可打开局域网地址使用“相册 / 系统相机”；手机浏览器只允许
HTTPS 页面直接调用实时后置相机，因此完整体验应使用公网 HTTPS 隧道地址。
首次启动时如果 Windows 防火墙弹窗，请允许 Python 访问专用网络。

手机端建议流程：

1. 进入“拍照导入”，点击任意面打开后置相机，将九张贴纸放到实时 3×3 网格中。
2. 按每张卡片的方向提示分别拍 U、R、F、D、L、B 六面并检查九格颜色。
3. 点击“检查整颗魔方”，再点击“3D 预览”与实物核对。
4. 点击一次“AI 完整求解”生成并缓存解法。
5. 在统一演示面板中选择：
   - **直接演示**：调节 0.1–5.0 秒/步后一次播放完整复原；
   - **逐步示范**：每点击一次“执行下一步”只转动一步，直到完成。

不启动网页也可以直接导入六张照片：

```powershell
python vision\import_faces.py `
  --u u.jpg --r r.jpg --f f.jpg --d d.jpg --l l.jpg --b b.jpg `
  --output logs\import_result.json
```

视觉模块的拍摄协议、接口和实物朝向校准说明见 `vision/README.md`。

功能：
- **实时 3D 魔方**，拖动旋转视角；
- **🎲 随机打乱** / **手动转动**(12 个面转按钮，自己参与打乱)；
- **✨ 复原**：AI 用所选 beam 计算并自动 3D 演示；
- **打乱/复原速度分开**(0.1–5 s/步，100 ms 一档)；
- **三种独立模式**：🎲 模拟打乱 / 📷 手机拍照导入 / 🎨 手动画盘；
  - 拍照模式：实时 3×3 网格 → 九格颜色统计 → 逐格纠错 → 严格整态校验 → 3D 预览与求解；
  - 手动画盘：涂色对照手中魔方 → 严格合法性检查 → 3D 预览 → 求解；
  - 无法找到解/配色或块组合非法会给出具体错误。
- **beam** 可选 1024 / 2048 / 4096 / 5120；
- **出入口**：`start_ui.bat` 开启、网页内 **🛑 关闭网站** 按钮关闭。

---

## 4. 权重说明
| 文件 | 说明 |
|---|---|
| `ckpt/agent_1e10.pt` | **主模型(1e10 训练，单 agent)**，默认加载 |
| `ckpt/agent0_train.pt` | 训练/续训断点(含优化器/LR调度器/scaler/RNG)，非服务权重 |
| `ckpt/not_primary/` | 早期 1e8 基线权重，**非主模型** |
`ckpt/README.md` 有详细说明。

---

## 5. 实测结果(1e10 模型)

| 配置 | 解出率 | 平均步长 | 单次耗时 |
|---|---|---|---|
| @beam 256 · 40 深打乱 | 100% | 27.8 | 0.2s |
| @beam 4096 · 40 深打乱 | 100% | 23.3 | 2.34s |
| **@beam 5120 · 1000 深打乱** | **100%** | **23.03** | 2.86s |
| @beam 2048 · 100 深打乱 | 100% | 23.73(std 1.89) | 1.42s |

100 题 @beam2048 统计：中位 24.0，范围 **15–28** 步，P95=26，**最差 5% 平均 27.2 步**。
> QTM God's number = 26，任意合法魔方 ≤26 步可解；模型给出接近最优的解(平均 23 步)，远超“≤100 步”目标。

---

## 6. 环境
```
python 3.12.10
torch 2.11.0+cu128
cuda 12.8
device_capability (12, 0)  ->  sm_120 (Blackwell)
GPU NVIDIA GeForce RTX 5060 Ti
```
校验依赖：`kociemba`(仅用于魔方正确性验证，不影响训练/求解)。
`requirements.txt`：torch、numpy；验证额外需要 kociemba；网页需要 fastapi、uvicorn。

---

## 7. GitHub / 后续
- 仓库：https://github.com/itwei114514/rubiks-cube-ai
- 权重/数据/日志不入库(见 `.gitignore`)。
- 可扩展方向：更高阶魔方(4×4×4/5×5×5，同 pipeline 可复用)、更高维超立方体(难度/显存急剧上升)。
