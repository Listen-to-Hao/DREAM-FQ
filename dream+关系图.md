# DREAM + DOVSG 关系图融合技术方案

面向任务：宇树 G1 双足人形机器人家务整理。

目标：保留 DREAM 已经具备的无漂移 3D 语义体素地图能力，在其上增加 DOVSG 风格的可更新物体关系图，使系统不仅知道“物体在哪里”，还能知道“物体与物体之间是什么关系”，尤其支持 `on`、`belong`、`inside` 三类关系。

## 1. 当前能力判断

### DREAM 已具备的核心能力

DREAM 当前更适合承担“世界模型底座”的角色：

- 通过 RGB-D、相机位姿和语义编码器增量构建 `SparseVoxelMap`。
- 在 `semantic_memory` 中保存三维点、语义特征、颜色、权重等信息。
- 支持文本和三维语义地图的开放词汇匹配，例如 `find_alignment_over_model()`、`localize_text()`。
- `RobotAgent` 中已经有持续观测、建图、导航空间更新等逻辑。
- 当前代码中 `RobotAgent.scene_graph = None` 已经预留了场景图入口，但尚未真正实现。
- 离线和在线工具已经能输出 `semantic_map.pkl`，其中包含后续构建关系图所需的点云、语义特征、RGB、相机参数、深度图、位姿等数据。

### DREAM 当前缺口

DREAM 目前主要是 voxel-level / point-level 语义地图，缺少：

- 稳定的 instance-level object memory。
- 对象节点、父子结构和关系边。
- `on / belong / inside` 这类可解释拓扑关系。
- 面向大脑端或规划侧的“场景图查询接口”。
- 操作后局部更新关系图的机制。

### DOVSG 可迁移的关键能力

DOVSG 中最值得迁移到 DREAM 的不是完整建图栈，而是场景图层：

- `ObjectNode` / `SceneGraph` 的树状对象结构。
- `SceneGraphProcesser.build_scene_graph()` 中基于几何规则构建关系图的逻辑。
- `update_scene_graph()` 中基于新增/删除实例更新图结构的思路。
- `InstanceProcess` 中对象实例合并、去噪、索引对齐的设计思想。

DOVSG 原始流程包含 DROID-SLAM、ACE、ViewDataset、RAM、GroundingDINO、SAM2、CLIP 等模块。DREAM 已经有自己的位姿、体素地图和语义特征体系，因此不建议整体搬运 DOVSG pipeline，而应提取其“实例对象 + 关系图”部分，作为 DREAM 语义体素地图之上的 sidecar 模块。

## 2. 推荐总体架构

推荐架构是：DREAM 继续负责建图和语义定位，新增一个 `dream.scene_graph` 模块负责从 DREAM 的语义体素地图中抽取实例对象，并构建 DOVSG 风格关系图。

整体流程如下：

```text
大脑端
  |
  | BUILD_SCENE_GRAPH / UPDATE_SCENE_GRAPH / QUERY_GRAPH
  v
DREAM 任务入口
  |
  | 1. 探索与动态建图
  v
SparseVoxelMap / semantic_memory
  |
  | 2. 开放词汇实例抽取
  v
DreamSceneObject 列表
  |
  | 3. DOVSG 风格几何规则推理
  v
DreamSceneGraph
  |
  | 4. 保存、查询、可视化、规划侧调用
  v
scene_graph.json / scene_graph.pkl / graphviz / query API
```

这条路线的核心原则：

- 不替换 DREAM 的 voxel map。
- 不引入 DOVSG 的完整定位和建图链路。
- 优先复用 DREAM 已有的 `semantic_map.pkl` 与 `SparseVoxelMap`。
- 将 DOVSG 的 `on / belong / inside` 关系规则迁移成 DREAM 的后处理或在线 sidecar。
- 第一阶段先做离线 graph build，确认质量后再接入在线更新和大脑端命令。

## 3. 数据模型设计

### 3.1 DreamSceneObject

用于表示从 DREAM 体素地图中抽取出来的一个物体实例。

建议字段：

```python
DreamSceneObject:
    object_id: str
    class_name: str
    aliases: list[str]
    is_part: bool
    points: np.ndarray          # Nx3 world points
    point_indices: np.ndarray   # 对应 semantic_memory 中的点索引或压缩索引
    colors: np.ndarray | None
    feature_mean: np.ndarray | None
    text_score: float
    confidence: float
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    center: np.ndarray
    extent: np.ndarray
    source_obs_ids: list[int]
    state: str                  # active / stale / deleted
    version: int
    updated_at: float
```

说明：

- `class_name` 保留开放词汇类别名，例如 `table`、`cabinet`、`handle`、`plate`。
- `is_part=True` 用于 handle、knob、drawer handle 等部件级对象。
- `point_indices` 用于后续增量更新、对象去重、可视化和回查 DREAM 地图。

### 3.2 DreamSceneGraphNode

用于表示关系图中的节点。

```python
DreamSceneGraphNode:
    node_id: str
    object_id: str | None
    class_name: str
    parent_id: str | None
    parent_relation: str | None   # on / belong / inside
    children: list[str]
    is_part: bool
    center: list[float]
    bbox_min: list[float]
    bbox_max: list[float]
    nav_pose: list[float] | None
    confidence: float
    evidence: dict
```

根节点建议固定为：

```text
floor_0
```

这样与 DOVSG 当前 `SceneGraphProcesser` 的设计保持一致，也方便将“未找到支撑物的对象”挂到 floor 上。

### 3.3 DreamSceneGraph

```python
DreamSceneGraph:
    graph_id: str
    root_id: str
    nodes: dict[str, DreamSceneGraphNode]
    edges: list[RelationEdge]
    map_version: int
    obs_watermark: int
    created_at: float
    updated_at: float
```

`RelationEdge` 建议包含：

```python
RelationEdge:
    child_id: str
    parent_id: str
    relation: str       # on / belong / inside
    confidence: float
    evidence: dict
```

注意：DOVSG 原始图是树，每个节点只有一个父节点。家务场景中树结构足够用于规划主链路，但实际世界可能存在多关系，例如“cup on tray on table”或“object inside basket on shelf”。建议主图保持树结构，同时可以额外保存 `secondary_edges`，用于保留低置信候选关系，不直接影响规划。

## 4. 从 DREAM 体素地图抽取对象实例

这是融合方案里最关键的部分。DOVSG 有独立的 2D 检测、分割、实例合并流程，而 DREAM 当前主要保存 point-level 语义特征。因此建议分两步推进。

### 4.1 第一阶段：基于 DREAM 语义特征的离线实例抽取

输入：

- `semantic_map.pkl`
- 类别词表 `class_vocabulary`
- 部件词表 `part_level_classes`

处理步骤：

1. 读取 `semantic_map.pkl` 中的：
   - `combined_xyz`
   - `combined_feats`
   - `combined_rgb`
   - `obs_id`
2. 对每个目标类别生成文本特征。
3. 计算文本特征与每个体素语义特征的相似度。
4. 取 Top-K 或超过阈值的点。
5. 对候选点做 3D DBSCAN 聚类。
6. 每个聚类生成一个 `DreamSceneObject`。
7. 对空间高度重叠、类别相近、语义特征相近的对象做合并。
8. 对点数过少、体积异常、置信度低的对象过滤。

DREAM 现有 `tools/select_semantic_relation.py` 已经包含“文本查询 -> 相似度点 -> DBSCAN 聚类”的雏形，可以作为第一阶段实例抽取器的起点，但需要从“单次关系查询”泛化成“全类别对象发现”。

优点：

- 改动小。
- 可以直接在已有 `semantic_map.pkl` 上验证。
- 不依赖新模型。
- 适合先验证 on/belong/inside 规则是否能工作。

风险：

- 纯语义特征聚类可能把一个大物体拆成多个区域。
- 同类相邻物体可能被合并。
- 对小部件如 handle 的检测稳定性可能不足。

### 4.2 第二阶段：加入 2D mask 辅助的实例抽取

当第一阶段验证通过后，建议加入可选的 2D detection/segmentation 分支，提升对象边界质量。

可选方案：

- 复用 DREAM 中已有的 OWL / SigLIP 感知能力。
- 或参考 DOVSG，引入 GroundingDINO + SAM2 作为实例分割来源。

处理步骤：

1. 对每帧 RGB 图像运行开放词汇检测或分割。
2. 将 mask 内像素通过 depth、camera_K、camera_pose 投影到 DREAM world 坐标。
3. 绑定到 DREAM semantic_memory 的相邻 voxel / point。
4. 每个 2D mask 形成一个局部 object observation。
5. 使用 DOVSG `InstanceProcess` 类似的空间、视觉、文本相似度进行跨帧合并。
6. 输出更稳定的 `DreamSceneObject`。

建议相似度设计：

```text
object_similarity =
    spatial_weight * spatial_overlap
  + visual_weight  * visual_feature_similarity
  + text_weight    * text_feature_similarity
```

可参考 DOVSG 默认思路：

- `spatial_weight = 0.5`
- `visual_weight = 0.4`
- `text_weight = 0.1`
- `sim_threshold = 0.75`

实际阈值应在 DREAM/G1 场景数据上重新标定。

## 5. DOVSG 关系规则在 DREAM 中的适配

### 5.1 on 关系

语义：

```text
child on parent
```

典型例子：

- plate on table
- book on shelf
- cup on tray
- cabinet on floor

算法：

1. 对所有非部件对象计算：
   - `lower_z = min(points[:, 2])`
   - `upper_z = max(points[:, 2])`
   - XY 投影范围或 alpha shape
2. 按 `lower_z` 从低到高排序。
3. 如果对象底部高度接近地面，则挂到 `floor_0`：

```text
object --on--> floor_0
```

4. 否则，在更低的对象中寻找候选 parent：
   - parent 的 `upper_z` 低于 child 的 `lower_z`
   - child 与 parent 的 XY 投影有足够重叠
   - z 间距小于合理支撑阈值
5. 选择 z 距离最近且 XY 重叠最高的 parent。

DOVSG 原始实现使用 alpha shape intersection rate。DREAM 中建议：

- 首选 alpha shape / convex hull XY overlap。
- 点数太少时 fallback 到 AABB / OBB XY overlap。
- 为每条关系保存置信度和证据，例如：

```json
{
  "xy_overlap": 0.72,
  "z_gap": 0.04,
  "parent_upper_z": 0.76,
  "child_lower_z": 0.80
}
```

### 5.2 belong 关系

语义：

```text
part belong object
```

典型例子：

- handle belong cabinet
- knob belong drawer
- door handle belong fridge

算法：

1. 将 `handle`、`knob`、`drawer handle`、`door handle` 等类别标记为 `part_level_classes`。
2. 对每个 part object，寻找最近的非 part parent object。
3. 计算 part 点云到 parent 点云的最近距离比例。
4. 如果足够多的 part 点靠近某个 parent，则建立：

```text
part --belong--> parent
```

DOVSG 原始做法使用 FAISS 近邻搜索，阈值约为 `resolution * 10`。DREAM 中建议保留该思路，但增加以下约束：

- part 的 bbox 应贴近 parent bbox 表面。
- part 与 parent 的类别先验应合理，例如 handle 更可能属于 cabinet、drawer、door、fridge。
- 如果候选 parent 置信度接近，保留 secondary candidates 供调试。

### 5.3 inside 关系

语义：

```text
child inside parent
```

典型例子：

- cup inside cabinet
- spoon inside drawer
- bottle inside fridge

DOVSG 原始逻辑：

- 如果某个 parent 有部件级 child，例如 handle，则认为它可能是 container。
- 对 parent 点云构建 Delaunay hull。
- 如果另一个 child 的大部分点在 parent hull 内，则将其关系改为 `inside`。

DREAM 中建议增强为：

1. 先判定 parent 是否为 container candidate：
   - 类别属于 `cabinet`、`drawer`、`fridge`、`box`、`basket`、`container` 等。
   - 或 parent 存在 `handle/knob` 等 part child。
2. 对候选 child 计算 containment rate：
   - 优先使用 OBB / AABB containment。
   - parent 点云足够完整时再使用 Delaunay / convex hull。
3. 当 containment rate 超过阈值时，将原本的 `on` 关系改为：

```text
child --inside--> parent
```

建议不要完全依赖 Delaunay。家务场景中柜子、抽屉、桌面等点云经常是开放表面或不完整表面，Delaunay 可能不稳定。更稳妥的策略是：

- `Delaunay containment` 作为强证据。
- `OBB containment + 类别先验 + handle 存在` 作为常规证据。

## 6. 可更新关系图策略

关系图更新建议分三个层级。

### 6.1 完整建图后全量构建

在大脑端下发“完整建图”指令后：

1. G1 / 仿真机器人执行 DREAM 探索与建图。
2. 输出稳定的 `semantic_map.pkl`。
3. 运行 `SceneGraphBuilder` 全量抽取对象。
4. 构建完整 `DreamSceneGraph`。
5. 保存图结构和可视化结果。

这是最适合第一阶段实现的模式。

### 6.2 在线周期更新

在机器人继续运行时，每隔固定时间或固定观测帧数更新一次：

```text
每 N 帧 / 每 M 秒 / 每个探索段结束
  -> 提取新增或变化区域
  -> 更新 DreamSceneObject
  -> 局部重算关系
  -> 保存新图版本
```

关键点：

- 通过 map version 或 obs watermark 判断新增观测。
- 对新对象使用空间重叠、类别名、语义特征匹配到旧对象 ID。
- 只重算受影响对象及其邻域，避免每次全量重建。

### 6.3 操作后局部更新

家务整理任务中，物体会被移动。抓取可以暂时忽略，但未来放置任务一定需要关系图更新。

建议接口：

```text
before action:
    scan local region

after action:
    scan local region
    identify changed objects
    update object memory
    update affected relation subtree
```

例如：

```text
任务结果：place cup on table
更新后期望：
    cup --on--> table
```

如果视觉验证发现 cup 实际在 tray 上，则图应以视觉更新结果为准：

```text
cup --on--> tray
tray --on--> table
```

### 6.4 与 DREAM 位姿图修正的关系

DREAM 中 `RobotAgent.update_map_with_pose_graph()` 会在位姿图修正后重建 semantic memory。关系图必须感知这个事件：

- 小范围增量建图：局部更新 scene graph。
- 大范围 pose correction / loop closure：建议全量重建 scene graph。

因此 `DreamSceneGraph` 中应保存：

- `map_version`
- `pose_graph_version`
- `obs_watermark`

当这些版本变化超过阈值时触发重建。

## 7. 大脑端与规划侧接口设计

### 7.1 指令类型

建议先支持以下大脑端命令：

```text
BUILD_SCENE_GRAPH
UPDATE_SCENE_GRAPH
QUERY_OBJECT
QUERY_RELATION
EXPORT_SCENE_GRAPH
```

### 7.2 BUILD_SCENE_GRAPH

请求示例：

```json
{
  "command": "BUILD_SCENE_GRAPH",
  "mode": "full",
  "class_vocabulary": [
    "table",
    "cabinet",
    "drawer",
    "handle",
    "plate",
    "cup",
    "bottle",
    "book",
    "remote"
  ],
  "save_debug": true
}
```

返回示例：

```json
{
  "status": "ok",
  "map_path": "outputs/semantic_map.pkl",
  "scene_graph_path": "outputs/scene_graph.json",
  "object_count": 23,
  "relation_count": 22,
  "graph_version": 1
}
```

### 7.3 QUERY_OBJECT

请求示例：

```json
{
  "command": "QUERY_OBJECT",
  "class_name": "cup"
}
```

返回示例：

```json
{
  "status": "ok",
  "objects": [
    {
      "object_id": "cup_3",
      "class_name": "cup",
      "center": [1.23, -0.42, 0.81],
      "parent_id": "table_1",
      "relation": "on",
      "confidence": 0.84
    }
  ]
}
```

### 7.4 QUERY_RELATION

请求示例：

```json
{
  "command": "QUERY_RELATION",
  "parent": "table",
  "relation": "on"
}
```

返回示例：

```json
{
  "status": "ok",
  "relations": [
    {
      "child_id": "cup_3",
      "child_class": "cup",
      "relation": "on",
      "parent_id": "table_1",
      "parent_class": "table"
    },
    {
      "child_id": "book_2",
      "child_class": "book",
      "relation": "on",
      "parent_id": "table_1",
      "parent_class": "table"
    }
  ]
}
```

### 7.5 规划侧使用方式

规划侧可以把关系图作为语言任务的结构化上下文：

```text
任务：把桌子上的杯子放进柜子

关系图查询：
    find object cup where parent_relation == on and parent_class == table
    find object cabinet
    find handle belong cabinet

规划辅助：
    nav_to cup
    pick cup
    nav_to cabinet / handle
    open cabinet
    place cup inside cabinet
    update_scene_graph
```

当前抓取可以暂时忽略，但关系图应提前为未来抓取和放置提供目标对象、容器对象、支撑面对象和部件对象。

## 8. 建议新增模块与文件

建议在 DREAM 中新增：

```text
src/dream/scene_graph/
  __init__.py
  schema.py
  instance_extractor.py
  relation_rules.py
  graph_store.py
  visualization.py
  service.py
```

### schema.py

定义：

- `DreamSceneObject`
- `DreamSceneGraphNode`
- `RelationEdge`
- `DreamSceneGraph`

建议使用 dataclass，便于 pickle/json 双格式保存。

### instance_extractor.py

职责：

- 从 `SparseVoxelMap` 或 `semantic_map.pkl` 中读取点云和语义特征。
- 根据类别词表生成开放词汇对象候选。
- 聚类、过滤、合并对象。
- 输出 `list[DreamSceneObject]`。

第一阶段实现：

```text
semantic feature alignment + DBSCAN
```

第二阶段增强：

```text
2D mask projection + cross-frame instance merging
```

### relation_rules.py

职责：

- 实现 DOVSG 风格关系推理：
  - `infer_on_relations()`
  - `infer_belong_relations()`
  - `infer_inside_relations()`
  - `build_tree()`
  - `update_graph()`

应尽量保持规则清晰、可调参、可调试。

### graph_store.py

职责：

- 保存和读取：
  - `scene_objects.pkl`
  - `scene_objects.json`
  - `scene_graph.pkl`
  - `scene_graph.json`

### visualization.py

职责：

- 生成 Graphviz 可视化。
- 可选生成 HTML debug 页面。
- 节点颜色可以参考 DOVSG：
  - floor：灰色
  - part：橙色
  - inside：绿色边
  - leaf object：浅红色
  - normal object：浅蓝色

### service.py

职责：

- 对大脑端和规划侧提供统一接口。
- 封装 build、update、query、export。

## 9. 建议新增工具脚本

第一阶段建议先做离线工具：

```text
tools/build_scene_graph_from_semantic_map.py
```

功能：

```bash
python tools/build_scene_graph_from_semantic_map.py \
  --map outputs/semantic_map.pkl \
  --classes configs/scene_graph/household_classes.txt \
  --part-classes configs/scene_graph/part_classes.txt \
  --output outputs/scene_graph
```

输出：

```text
outputs/scene_graph/
  scene_objects.pkl
  scene_objects.json
  scene_graph.pkl
  scene_graph.json
  scene_graph.dot
  scene_graph.png
  debug_objects.ply
```

第二阶段加入在线工具：

```text
tools/live_scene_graph_from_dream.py
```

用于连接当前 live mapping 流程，在建图过程中周期性输出 scene graph。

第三阶段加入查询工具：

```text
tools/query_scene_graph.py
```

示例：

```bash
python tools/query_scene_graph.py \
  --graph outputs/scene_graph/scene_graph.json \
  --relation on \
  --parent table
```

## 10. 配置建议

建议新增配置目录：

```text
configs/scene_graph/
  household_classes.txt
  part_classes.txt
  relation_rules.yaml
```

### household_classes.txt

初始类别建议：

```text
table
desk
shelf
cabinet
drawer
fridge
box
basket
sofa
chair
bed
cup
mug
bottle
plate
bowl
book
remote
phone
keys
toy
trash bin
```

### part_classes.txt

```text
handle
knob
drawer handle
door handle
cabinet handle
fridge handle
```

### relation_rules.yaml

建议包含：

```yaml
floor_height: 0.0
stand_floor_threshold: 0.15
on:
  min_xy_overlap: 0.25
  max_z_gap: 0.20
  prefer_nearest_z: true
belong:
  max_part_parent_distance: 0.10
  min_close_point_ratio: 0.20
inside:
  containment_threshold: 0.70
  use_delaunay_when_possible: true
  container_classes:
    - cabinet
    - drawer
    - fridge
    - box
    - basket
    - container
object_extraction:
  topk_per_class: 5000
  min_similarity: 0.18
  dbscan_eps: 0.08
  dbscan_min_samples: 20
  min_points_per_object: 50
```

这些阈值只能作为初始值，后续必须根据 G1 实际传感器高度、DREAM 地图分辨率和家庭场景尺度重新标定。

## 11. 开发阶段划分

### 阶段 1：离线 MVP

目标：

- 从已有 DREAM `semantic_map.pkl` 直接生成关系图。
- 验证 `on / belong / inside` 三类关系是否可用。

开发内容：

- 新增 `src/dream/scene_graph/schema.py`
- 新增 `src/dream/scene_graph/instance_extractor.py`
- 新增 `src/dream/scene_graph/relation_rules.py`
- 新增 `src/dream/scene_graph/graph_store.py`
- 新增 `tools/build_scene_graph_from_semantic_map.py`

验收标准：

- 能输出 `scene_objects.json` 和 `scene_graph.json`。
- 能生成 graphviz 可视化。
- 至少能在样例场景中识别：
  - `object on table/floor`
  - `handle belong cabinet/drawer`
  - `object inside cabinet/drawer`，如果观测足够。

### 阶段 2：接入 DREAM 离线/在线建图流程

目标：

- 在 `run_office_service_side_mapping.py` 或 `live_simulated_dream_mapping.py` 完成建图后自动生成关系图。

开发内容：

- 为现有建图脚本增加 `--build-scene-graph` 参数。
- 建图完成后调用 `SceneGraphService.build_from_voxel_map()`。
- 保存关系图到与 `semantic_map.pkl` 同级目录。

验收标准：

- 一条命令完成 DREAM 建图和 scene graph 生成。
- 关系图可被规划侧读取。

### 阶段 3：在线更新与大脑端接口

目标：

- 大脑端可以下发建图、更新和查询命令。

开发内容：

- 实现 `SceneGraphService`。
- 在 `RobotAgent.scene_graph` 上挂载真实 `DreamSceneGraph`。
- 支持：
  - `BUILD_SCENE_GRAPH`
  - `UPDATE_SCENE_GRAPH`
  - `QUERY_OBJECT`
  - `QUERY_RELATION`

验收标准：

- 大脑端下发建图后，机器人完成 DREAM 建图并返回图路径。
- 大脑端可以查询“桌子上有什么”“柜子里有什么”“某个 handle 属于谁”。

### 阶段 4：操作后局部更新

目标：

- 为未来抓取和整理任务准备动态关系更新能力。

开发内容：

- 操作前后局部扫描。
- 对变化区域重新抽取对象。
- 稳定 object id。
- 局部重算受影响 subtree。

验收标准：

- 物体被移动后，关系图中的 parent relation 能随视觉结果更新。
- 删除、出现、移动对象不会导致整图 ID 大面积漂移。

### 阶段 5：G1 硬件适配与鲁棒性优化

目标：

- 在宇树 G1 上形成可长期运行的家务场景图能力。

开发内容：

- 标定 G1 RGB-D 相机外参和坐标系。
- 处理双足机器人视角高度变化和身体遮挡。
- 优化在线抽取频率和资源占用。
- 增加失败回退策略。

验收标准：

- G1 能完成一次房间级建图并输出可用关系图。
- 大脑端能基于关系图生成整理任务的结构化上下文。

## 12. 风险与应对

### 风险 1：DREAM 语义点云不是实例分割结果

表现：

- 同一物体被分裂成多个对象。
- 相邻同类物体被合并。

应对：

- 第一阶段使用 DBSCAN + bbox/语义特征合并。
- 第二阶段增加 2D mask projection。
- 保留 debug PLY 和每类聚类可视化。

### 风险 2：inside 关系容易误判

表现：

- 柜门未打开时，看不到柜内物体。
- 点云不完整导致 Delaunay hull 不稳定。

应对：

- 使用 container class prior。
- 使用 OBB containment fallback。
- 只有置信度足够时才覆盖 `on` 为 `inside`。
- 将低置信 inside 作为候选边，不直接进入主树。

### 风险 3：坐标系和地面高度不稳定

表现：

- floor 判断错误。
- on 关系高度阈值失效。

应对：

- 明确 DREAM/G1 世界坐标 z-up。
- 在建图前估计 floor height。
- 所有高度阈值相对 floor height 计算。

### 风险 4：开放词汇类别名不一致

表现：

- `mug` 和 `cup` 分成不同节点。
- `cabinet handle` 与 `handle` 重复。

应对：

- 增加 alias 词典。
- 对类别名做 canonicalization。
- 规划侧查询使用 canonical class。

### 风险 5：树结构表达能力有限

表现：

- 一个对象可能同时与多个对象存在关系。

应对：

- 主图保持单父节点树，方便 DOVSG 风格规划。
- 额外保存 secondary relation candidates。
- 查询接口默认返回主关系，也可请求候选关系。

### 风险 6：在线更新导致 ID 漂移

表现：

- 同一物体在不同版本中 ID 改变。

应对：

- 使用 class + bbox overlap + point overlap + feature similarity 匹配旧对象。
- 对短时消失对象标记 `stale`，不要立即删除。
- 操作后局部更新优先保留被操作对象 ID。

## 13. 测试与验收建议

### 单元测试

构造简单点云验证关系规则：

- cube on table。
- handle belong cabinet。
- object inside box。
- object on floor。
- 多个候选 parent 时选择最近支撑面。

### 离线集成测试

使用已有 DREAM `semantic_map.pkl`：

1. 指定 household class list。
2. 生成 objects 和 graph。
3. 人工检查 `scene_graph.png`。
4. 检查 JSON 中 parent relation 是否合理。

### 在线集成测试

在仿真或 G1 上：

1. 大脑端下发 `BUILD_SCENE_GRAPH`。
2. 机器人完成建图。
3. 自动生成 `scene_graph.json`。
4. 查询：
   - `table` 上有什么。
   - `cabinet` 里有什么。
   - `handle` 属于哪个对象。

### 操作后测试

未来加入操作后：

1. 初始图：`cup --on--> table`
2. 执行放置：把 cup 放入 cabinet。
3. 局部重扫描。
4. 更新后图：`cup --inside--> cabinet`

## 14. 推荐下一步

建议下一步先执行“阶段 1：离线 MVP”。

原因：

- 不影响当前 DREAM 建图和导航链路。
- 可以直接复用现有 `semantic_map.pkl` 做验证。
- 能快速判断 DOVSG 的几何关系规则在 DREAM voxel map 上是否可靠。
- 如果离线关系质量可接受，再接入 `RobotAgent.scene_graph` 和大脑端接口。

阶段 1 的最小完成目标：

```text
输入：
    DREAM semantic_map.pkl
    household_classes.txt
    part_classes.txt

输出：
    scene_objects.json
    scene_graph.json
    scene_graph.png

核心能力：
    object extraction from DREAM semantic features
    on / belong / inside relation inference
    graph query-ready JSON
```

这一路线能最大程度利用 DREAM 的强项，同时把 DOVSG 的关系图逻辑作为上层结构化语义模块接入，比较适合后续扩展到 G1 家务整理任务。
