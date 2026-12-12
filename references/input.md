# 输入与运行说明

## JSON 配置字段

Agent 观察原图后直接构造 JSON 对象传入 `--config-json`，不要求用户手写 JSON，也不另开命令写配置文件或临时脚本。

| 字段 | 要求 | 类型与说明 |
| :--- | :--- | :--- |
| `source` | **必填** | 原图在沙箱中的真实相对路径（如 `"xmas_task/in/source.jpg"`）；脚本自动按 EXIF 校正方向。 |
| `mask` | **单主体必填** | `subject_cutout` 导出的等尺寸、同位置抠图路径（灰度遮罩或透明 RGBA PNG）。与 `masks` 二选一。 |
| `masks` | 多层景深可选 | 1～4 个抠图路径数组，按从远到近排列；脚本自动做遮挡差集防重影。 |
| `doodle_style` | 推荐显式指定 | 手绘圣诞涂鸦模板（别名 `look`）：默认 **`"human_tree"`**（王牌「人形圣诞树」：头顶淡黄柔边五角星 + 上窄下宽 6 色毛绒环绕线 + 3 朵毛绒白雪花 + 4 颗彩球圆点）；可选 **`"rings"`**（自由彩色毛绒圈 3D 环绕）、**`"starry_notes"`**（柔光黄星 + 飘升发光音符，适合半身/特写）、**`"snowfall_confetti"`**（初雪彩点碎雪花，适合大特写自拍）或 `"auto"`。 |
| `headline` | 可选（有默认值） | 主手写圣诞短语（别名 `title` / `text`）：默认 **`"Merry\nChristmas"`**（双行纤细天蓝/冰蓝手写蜡笔字，逐笔书写动画出现）；也支持中文（如 `"圣诞快乐"`、`"冬日奇遇"`、`"初雪"`）或传 `""` 纯涂鸦无文字（≤ 42 字符）。 |
| `note` | 默认省略 | 可选第二处手写小字（别名 `subtext`，默认 `""` 留空以保持极简干净感；仅当用户明确要求两处文字如 `"Have fun, be silly\n&\nkeep warm"` 时填写）。 |
| `christmas_border` | 可选（默认开启） | 独立 `1.0x` 前置 3D 手绘圣诞画框：默认 **`"garland"`**（手绘雪白蜡笔四边线 + 顶部逐颗亮起的暖彩圣诞串灯 + 左上冬青红果、右上暖金双星、左下缕空小雪花、右下红白条纹拐杖糖）；传 `"off"` 或 `false` 可关闭内框。 |
| `extras` | 默认省略 | 可选圣诞手绘小配饰数组：目前支持 `["santa_hat"]`（手绘排线红白毛绒圣诞帽，仅在非 `"human_tree"` 模板且用户要求戴圣诞帽时开启）。 |
| `stage_theme` | 可选 | 3D 舞台底色（别名 `holiday_theme`）：默认 **`"pine-gold"`**（圣诞松林深绿暖金暗调舞台 + 香槟金磨砂 3D 卡片亮边）；可选 `"cozy-dark"`（冬夜静谧深蓝暗调）、`"velvet-burgundy"`（暖冬酒红暗调）、`"snow-silver"`（银白浅色舞台）。兼容 `"dark"` / `"apple-gray"`。 |
| `snow_intensity` | 可选 | 前后双景深层 3D 柔焦飘雪密度：默认 **`"low"`**（轻柔冬日空气雪点，突出手绘线环主体）；可选 `"medium"`、`"high"` 或 `"off"`。 |
| `motion_style` | 可选 | 3D 镜头模式（别名 `camera_style`）：默认 **`"cinematic"`**（35mm 广角 6 自由度动态推进切入 + 呼吸推镜 8 字环绕 + 左右双侧 `-24.5° / +17.5°` 立体展开巡礼）；可选 `"subtle"`（柔和悬浮视差，不展开玻璃边）。 |
| `depth_intensity` | 可选 | 3D 透视与视差幅度：`"low"`、`"medium"`（默认）、`"high"`。 |
| `canvas_mode` | 可选 | 默认 **`"vertical"`**（`1080×1920` 竖屏悬浮 3D 舞台卡片）；可选 `"fullbleed"`（`1080×1920` 满画幅无边框）或 `"widescreen"`（`1920×1080` 横屏）。 |
| `duration` / `fps` | 可选 | 时长默认 `10.0` 秒（`4.0`～`20.0`），帧率默认 `60`（`24`～`60`）。 |
| `seed` | 可选 | 手绘笔触抖动随机种子，默认 `1225`。 |
| `background` | 可选 | 默认省略（`{"mode": "auto"}`），单命令内置多尺度扩散与无缝 2D 边缘纹理延续修复 `L1`；可选 `"seedream"` 补全。 |

---

## 宿主工具与路径

| 步骤 | 宿主工具与调用准则 |
| :--- | :--- |
| **1. 主体抠图** | `subject_cutout`：选中目标人物（双人合照时一并选中两人）或萌宠，导出与原图等尺寸、同位置的透明 PNG 或灰度遮罩。 |
| **2. 投放素材** | `sandbox_upload_files`：将原图与抠图文件上传至 `/workspace`，使用返回确认的真实工作区相对路径。 |
| **3. 投放 Skill 包** | `sandbox_upload_skills`：将完整 `christmas-3d-poster` 包投放到沙箱，取得真实包路径。 |
| **4. 单命令合成** | `sandbox_exec_command`：`cwd` 设为 `"."`（即 `/workspace`），执行下方固定 `python3` 命令。 |
| **5. 私下看图质检** | `sandbox_download_files`：**仅传 `file_paths`**（填入 `qa.keyframes_relative_path`），**省略 `publish_file_paths`**，内部核验 6 帧关键画面。 |
| **6. 备选云渲染** | `render_hyperframes_video`：仅当 stdout 返回 `status: "needs_hyperframes_render"` 时按 `bundle.relative_path` 与 `render_params` 提交并等待 MP4 完成。 |
| **7. 发布成片卡片** | `sandbox_download_files`：将最终 MP4 的 `artifact.relative_path` **同时填入 `file_paths` 和 `publish_file_paths`**，等待异步终态成功；**禁止使用 `send_markdown_card` 发布视频成片**。 |

---

## 固定命令与调用示例

```bash
python3 'skills/christmas-3d-poster/scripts/render.py' \
  --out 'xmas_doodle_01' \
  --config-json '{"source":"xmas_doodle_01/in/photo.jpg","mask":"xmas_doodle_01/in/mask.png","doodle_style":"human_tree","christmas_border":"garland","headline":"Merry\nChristmas","stage_theme":"pine-gold","motion_style":"cinematic","snow_intensity":"low"}'
```

---

## 返回字段与错误恢复

- `status: "success"`：`artifact.relative_path` 为唯一交付 MP4（默认 `1080×1920 @ 60fps`）；`qa.keyframes_relative_path` 为 6 帧关键节点质检图（仅限内部看图质检，严禁发布）。
- `status: "failed"`：依据 `error.code`（`INVALID_CONFIG`、`COPY_TOO_LONG`、`FILE_NOT_FOUND`、`MASK_SIZE_MISMATCH`、`EMPTY_MASK`、`MISSING_GLYPHS` 等）最多进行 **1 次**有明确依据的修正后重跑同一固定命令；环境故障直接停止并简短说明。
