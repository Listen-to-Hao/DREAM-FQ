# DREAM 服务侧语义地图与自然语言查询流程 README

本文档说明当前 DREAM 仓库中保留的服务侧流程、原 DREAM 代码功能、我们新增的工具脚本、输入输出路径，以及如何从自然语言指令得到目标物体坐标和可视化结果。

## 1. 当前目标

当前保留的功能目标是：

```text
已有 RGB 图像、深度图、相机内参、相机位姿
        |
        v
构建 DREAM semantic_map.pkl
        |
        v
输入英文自然语言指令
        |
        v
LLM 拆解目标物体、参照物、关系、DREAM 聚类参数
        |
        v
在 semantic_map.pkl 中检索目标/参照物候选簇
        |
        v
DREAM 返回候选簇坐标、bbox、分数和候选对距离
        |
        v
LLM 根据原始关系文本和候选坐标做最终选择
        |
        v
输出目标物体坐标、JSON、2D 标注、3D 可视化
```

当前不是硬件闭环流程，不启动 ROS2，不控制 AGV 或机械臂。坐标仍属于当前 COLMAP/DREAM 世界坐标系，不能直接当作机器人 `map/base_link` 坐标下发。

## 2. DREAM 原始代码功能概览

DREAM 原项目是一个移动操作框架，核心能力包括：

```text
LiDAR/IMU/视觉 SLAM
RGB-D 语义记忆构建
SparseVoxelMap 3D 语义地图
SigLIP 开放词汇语义特征
OWLv2/SAM2 单帧目标检测/分割
任务导向导航
抓取/放置接口
ZMQ 服务机与硬件侧通信
```

关键原始模块：

```text
src/dream/mapping/voxel/voxel.py
  SparseVoxelMap，DREAM 语义地图核心。

src/dream/perception/encoders/siglip_encoder.py
  SigLIP 图像/文本编码器。

src/dream/perception/detection/owl/owl_perception.py
  OWLv2 检测模块。

src/dream/agent/robot_agent.py
  在线机器人 agent，包含导航、目标定位、失败候选排除等逻辑。

src/dream/app/run_dream.py
  原项目服务侧运行入口。

src/dream/config/dream_config.yaml
  DREAM 配置文件。
```

当前我们没有修改 `src/dream` 下的原始核心结构。

## 3. 当前保留的新增工具脚本

当前 `tools/` 下只保留这 5 个与现流程相关的脚本：

```text
tools/convert_colmap_for_dream.py
tools/run_office_service_side_mapping.py
tools/parse_instruction_for_dream.py
tools/select_semantic_relation.py
tools/annotate_2d_semantic_candidates.py
```

### 3.1 convert_colmap_for_dream.py

作用：

```text
将 COLMAP sparse/0 输出转换成 DREAM 友好的格式。
```

输入：

```text
COLMAP sparse model: /home/fq/2d-gaussian-splatting/office_colmap_retry/sparse/0
RGB images:          /home/fq/2d-gaussian-splatting/office_colmap_retry/images
```

输出：

```text
/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/office_colmap_retry_converted
```

主要输出文件：

```text
frames.json
cameras.json
summary.json
rgb/
intrinsics/*.npy
camera_pose/*.npy
world_to_camera/*.npy
colmap_txt/
```

含义：

```text
intrinsics/*.npy      每帧 3x3 相机内参 K
camera_pose/*.npy     每帧 camera-to-world 位姿 T_wc
world_to_camera/*.npy 每帧 COLMAP world-to-camera 位姿 T_cw
frames.json           每帧 RGB、K、pose 的索引表
```

### 3.2 run_office_service_side_mapping.py

作用：

```text
读取转换后的 RGB/K/pose 和 Depth Pro 深度图，构建 DREAM SparseVoxelMap 语义地图。
```

输入：

```text
dataset-dir:
/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/office_colmap_retry_converted

depth-dir:
/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/office_colmap_retry_converted/depth_pro_results
```

当前全量输出：

```text
/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/office_colmap_retry_mapping_full
```

保留的核心文件：

```text
semantic_map.pkl
run_summary.json
frames_with_depth.json
semantic_memory_sample.ply
map_debug_514.png
```

最重要的是：

```text
semantic_map.pkl
```

它保存了当前场景的语义点云记忆：

```text
combined_xyz    语义点三维坐标
combined_feats  SigLIP 视觉特征
combined_rgb    语义点颜色
obs_id          每个点来源观测帧
camera_poses    每帧相机位姿
camera_K        每帧相机内参
rgb/depth       降采样后的 RGB-D 观测
```

当前全量地图信息可在这里查看：

```text
/home/fq/BJHYZJ_FQ/DREAM/debug/service_side/office_colmap_retry_mapping_full/run_summary.json
```

### 3.3 parse_instruction_for_dream.py

作用：

```text
英文自然语言指令拆解，以及可选接入当前语义地图执行。
```

它可以只做拆解：

```text
instruction
  -> target
  -> references
  -> relations
  -> DREAM 聚类参数建议
```

也可以加 `--execute-on-scene`，自动执行：

```text
指令拆解
  -> DREAM 候选簇召回
  -> LLM relation selector 根据候选坐标选择目标
  -> 2D 标注
  -> 3D 可视化
  -> 输出目标坐标
```

当前脚本默认支持 LLM API：

```text
LLM_BASE_URL 默认：https://api.deepseek.com/v1
LLM_MODEL 默认：deepseek-chat
```

API Key 读取优先级：

```text
1. 环境变量 LLM_API_KEY
2. 本地文件 .secrets/llm_api_key
3. 脚本内 HARDCODED_LLM_API_KEY
```

注意：如果后续公开代码，请清空脚本里的 `HARDCODED_LLM_API_KEY`。

### 3.4 select_semantic_relation.py

作用：

```text
基于 semantic_map.pkl 检索 target/reference 候选簇。
默认可用几何距离作为 fallback；推荐使用 --selector llm，
让大模型根据原始指令关系、候选簇坐标、bbox、语义分数和候选对距离做最终选择。
当前默认选择顺序是 --selection-order llm_free：
代码不预设 nearest/farthest/on/under 等关系规则，而是把所有候选簇和候选对证据交给第二次 LLM 自由判断。
```

当前选择方式：

```text
--selector llm       LLM 关系选择器，推荐
--selector geometry  最近距离 fallback
--selection-order llm_free          第二次 LLM 自由选择，默认
--selection-order reference_first   先定参照物，再选目标，调试/消融用
--selection-order pairwise           全局候选对联合排序，调试/消融用
```

输入：

```text
--map semantic_map.pkl
--instruction "find the red cup on the tallest table"
--target computer
--reference door
--relation "closest to" / "farthest from" / "on the tallest table" / 任意 LLM 解析出的自由关系文本
--distance-mode xy
--target-top-k ...
--reference-top-k ...
--target-eps ...
--reference-eps ...
--selector llm
--selection-order llm_free
```

输出：

```text
relation_selection_result.json
relation_selection_3d.html
index.html
```

### 3.5 annotate_2d_semantic_candidates.py

作用：

```text
将某个文本查询的语义候选簇投影回若干 RGB 图像，生成 2D 标注图。
```

输入：

```text
semantic_map.pkl
query，例如 computer / door / red cup
top_k_points
cluster_eps
min_cluster_points
max_clusters
```

输出：

```text
semantic_2d_annotations/<query>/index.html
semantic_2d_annotations/<query>/annotated_obs_*.png
semantic_2d_annotations/<query>/semantic_2d_annotation_result.json
```

这些图用于人工检查候选点是否真的落在目标物体附近。

## 4. 当前保留的数据目录

清理后，`debug/service_side` 下保留：

```text
debug/service_side/instruction_parsing
debug/service_side/office_colmap_retry_converted
debug/service_side/office_colmap_retry_mapping_full
```

### 4.1 instruction_parsing

当前只保留最近一组 LLM 指令拆解结果：

```text
debug/service_side/instruction_parsing/1782720846_find_the_red_cup_on_the_tallest_table.json
```

该文件内容是：

```text
instruction: find the red cup on the tallest table
target: red cup
reference: table, attribute=tallest
relation: on
target top_k_points: 3000
reference top_k_points: 1500
```

另保留说明文档：

```text
debug/service_side/instruction_parsing/自然语言指令拆解与DREAM聚类参数建议说明.md
```

### 4.2 office_colmap_retry_converted

这是当前 office 数据集的 COLMAP 转换结果，后续重建语义地图时需要保留。

重要文件：

```text
frames.json
cameras.json
summary.json
rgb/
intrinsics/
camera_pose/
world_to_camera/
depth_pro_results/
```

### 4.3 office_colmap_retry_mapping_full

这是当前全量 514 帧语义地图结果。

重要文件：

```text
semantic_map.pkl
run_summary.json
frames_with_depth.json
semantic_memory_sample.ply
map_debug_514.png
```

当前自然语言执行流程默认使用：

```text
debug/service_side/office_colmap_retry_mapping_full/semantic_map.pkl
```

## 5. 常用操作命令

### 5.1 只拆解英文自然语言指令

```bash
conda activate dream
cd /home/fq/BJHYZJ_FQ/DREAM

python tools/parse_instruction_for_dream.py \
  --instruction "find the red cup on the tallest table" \
  --parser llm \
  --output-dir debug/service_side/instruction_parsing
```

输出：

```text
debug/service_side/instruction_parsing/<timestamp>_find_the_red_cup_on_the_tallest_table.json
```

### 5.2 拆解并接入当前语义地图执行

```bash
conda activate dream
cd /home/fq/BJHYZJ_FQ/DREAM

python tools/parse_instruction_for_dream.py \
  --instruction "find the computer closest to the door" \
  --parser llm \
  --execute-on-scene \
  --map debug/service_side/office_colmap_retry_mapping_full/semantic_map.pkl \
  --scene-output-dir debug/service_side/office_colmap_retry_mapping_full/visualization/instruction_execution
```

输出目录：

```text
debug/service_side/office_colmap_retry_mapping_full/visualization/instruction_execution/<timestamp>_<instruction_slug>
```

主要输出：

```text
index.html
structured_parse.json
execution_summary.json
relation_selection/.../relation_selection_result.json
relation_selection/.../relation_selection_3d.html
semantic_2d_annotations/<target>/index.html
semantic_2d_annotations/<reference>/index.html
```

打开总览页：

```bash
xdg-open debug/service_side/office_colmap_retry_mapping_full/visualization/instruction_execution/<timestamp>_<instruction_slug>/index.html
```

### 5.3 不调用 LLM，只测试英文 heuristic

```bash
python tools/parse_instruction_for_dream.py \
  --instruction "find the computer closest to the door" \
  --parser heuristic \
  --execute-on-scene \
  --map debug/service_side/office_colmap_retry_mapping_full/semantic_map.pkl \
  --scene-output-dir debug/service_side/office_colmap_retry_mapping_full/visualization/instruction_execution_test
```

### 5.4 跳过 2D 标注，只生成关系选择和 3D 页面

```bash
python tools/parse_instruction_for_dream.py \
  --instruction "find the computer closest to the door" \
  --parser llm \
  --execute-on-scene \
  --skip-2d
```

## 6. 输入输出格式说明

### 6.1 指令拆解 JSON

示例结构：

```json
{
  "instruction": "find the red cup on the tallest table",
  "target": {
    "name": "red cup",
    "query": "red cup",
    "attributes": ["red"],
    "dream_clustering": {
      "top_k_points": 3000,
      "cluster_eps": 0.35,
      "min_cluster_points": 3,
      "max_clusters": 10
    }
  },
  "references": [
    {
      "id": "R1",
      "name": "tallest table",
      "query": "table",
      "attributes": ["tallest"],
      "dream_clustering": {
        "top_k_points": 1500,
        "cluster_eps": 0.8,
        "min_cluster_points": 10,
        "max_clusters": 5
      }
    }
  ],
  "relations": [
    {
      "subject": "target",
      "relation": "on",
      "object": "R1",
      "distance_mode": "xy"
    }
  ]
}
```

### 6.2 relation_selection_result.json

核心字段：

```text
selection.selected_target.center
selection.selected_target.best_point
selection.selected_reference.center
selection.selected_pair.distance
selection.all_pairs_sorted
selection.reference_cluster_ranking
selection.selection_order
selection.selection_method
selection.llm_decision
llm_evidence
```

含义：

```text
selected_target.center      被选中目标候选簇中心
selected_target.best_point  该候选簇内语义分数最高点
selected_reference.center   匹配到的参照物候选簇中心
selected_pair.distance      二者距离
all_pairs_sorted            当前送入/参与选择的 target-reference 候选对
reference_cluster_ranking   参照物候选按 score_max、num_points、score_mean 排序
selection_order             llm_free / reference_first / pairwise
selection_method            llm_relation_selector 或 geometry fallback
llm_decision                LLM 的选择理由、置信度、告警
llm_evidence                送给 LLM 的候选簇坐标、bbox、分数和候选对证据
```

## 7. 当前关系能力和限制

当前推荐链路不再把关系固定限制为几个硬编码分支。流程变为：

```text
DREAM/SigLIP + DBSCAN 负责召回候选物体簇
第一次 LLM 负责把自然语言拆成 target/reference/free-form relation
第二次 LLM 负责阅读关系文本、候选坐标、bbox、分数和距离证据并选择目标
```

因此 `closest to / farthest from / on / under / next to / tallest table / inside`
这类关系都由第二次 LLM 根据候选坐标证据理解，不由 Python 规则写死。

```text
left/right/front/back 仍然需要明确参考坐标系；
如果没有机器人朝向、房间坐标系或图像视角，大模型只能给出低置信度判断或告警。
```

如果 LLM 调用失败，脚本会退回到最近距离几何 fallback，并在结果里写入 `llm_error`。

## 8. 关于聚类参数

LLM 给出的参数只是常识先验，不是最终真值。

```text
top_k_points      语义点召回预算
cluster_eps       DBSCAN 空间半径
min_cluster_points 过滤小噪声簇
max_clusters      最多保留候选簇数量
min_score         最低语义相似度过滤
```

经验：

```text
小物体，例如 cup/bottle/pepper:
  top_k_points 较大，cluster_eps 较小

中等物体，例如 computer/chair/monitor:
  top_k_points 中等偏大，cluster_eps 中等

大型结构，例如 door/table/cabinet:
  top_k_points 中等，cluster_eps 较大，min_cluster_points 较大
```

如果候选太少：

```text
增大 top_k_points
降低 min_score
降低 min_cluster_points
```

如果误检太多：

```text
降低 top_k_points
提高 min_score
提高 min_cluster_points
结合 2D 标注人工验证
```

## 9. 已清理的旧内容

已删除早期实验性脚本和结果，包括：

```text
单独文本查询脚本
单独 3D 查询脚本
单独全局可视化脚本
旧 nl_relation_query_pipeline.py
早期 smoke/quick/prepare/OWL 测试结果
早期 text_queries、interactive_3d、relation_selection 测试结果
```

当前保留的都是现有流程直接需要的脚本和核心数据。

## 10. 注意事项

1. 当前返回坐标是 COLMAP/DREAM 世界坐标，不是机器人底盘坐标。
2. `semantic_map.pkl` 来自离线 RGB-D + COLMAP 位姿构图，不等同于真实在线机器人 SLAM 地图。
3. 当前候选簇是语义点聚类，不是严格实例分割。
4. 复杂关系仍需要更强的几何规则、视觉验证或实例级分割方法辅助。
5. 如果公开代码，请清空 `HARDCODED_LLM_API_KEY`，或改用环境变量/本地 `.secrets/llm_api_key`。
