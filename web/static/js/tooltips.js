/**
 * 全局悬停提示：为控件绑定 data-tip，鼠标悬停显示浮动说明。
 */
(function () {
  const TIPS = {
    // —— 顶栏 ——
    ollamaStatus: "Ollama 视觉大模型连接状态，绿色表示可正常调用检测",

    // —— 工作流 ——
    btnOpenAnnotConfig: "打开配置弹窗：设置输入/输出目录、目标类别、导出格式、AI 模型与上传图片",
    btnPrevImage: "切换到队列中的上一张图（快捷键 ←）",
    btnNextImage: "切换到下一张图（快捷键 →）",
    btnDetectOne: "对当前选中图片调用 Ollama 视觉模型，自动生成检测框",
    btnEditorSave: "保存当前所有检测框，按配置导出 YOLO / JSON / 标注图 / VOC（快捷键 Ctrl+S）",

    // —— 全局微调 ——
    btnTweakReset: "将全局位移与缩放恢复为默认值，影响后续 AI 检测与批量标注",
    xOffset: "全局水平偏移（像素）：所有 AI 检测框整体左右平移",
    yOffset: "全局垂直偏移（像素）：所有 AI 检测框整体上下平移",
    boxScaleX: "全局宽度缩放系数：1 为原始，>1 变宽，<1 变窄",
    boxScaleY: "全局高度缩放系数：1 为原始，>1 变高，<1 变矮",
    tweakYDec: "全局：所有框向上移动 1 像素（长按连续调节）",
    tweakYInc: "全局：所有框向下移动 1 像素",
    tweakXDec: "全局：所有框向左移动 1 像素",
    tweakXInc: "全局：所有框向右移动 1 像素",
    tweakScaleYDec: "全局：所有框高度缩小 5%",
    tweakScaleYInc: "全局：所有框高度放大 5%",
    tweakScaleXDec: "全局：所有框宽度缩小 5%",
    tweakScaleXInc: "全局：所有框宽度放大 5%",

    // —— 当前图微调 ——
    btnLocalTweakReset: "清除仅对当前图片生效的位移/缩放，不影响全局设置",
    localXOffset: "当前图水平偏移（像素）：只调整本图 AI 检测框位置",
    localYOffset: "当前图垂直偏移（像素）：只调整本图 AI 检测框位置",
    localBoxScaleX: "当前图宽度缩放：仅作用于当前选中图片",
    localBoxScaleY: "当前图高度缩放：仅作用于当前选中图片",
    localTweakYDec: "当前图：框向上移动 1 像素",
    localTweakYInc: "当前图：框向下移动 1 像素",
    localTweakXDec: "当前图：框向左移动 1 像素",
    localTweakXInc: "当前图：框向右移动 1 像素",
    localTweakScaleYDec: "当前图：框高度缩小 5%",
    localTweakScaleYInc: "当前图：框高度放大 5%",
    localTweakScaleXDec: "当前图：框宽度缩小 5%",
    localTweakScaleXInc: "当前图：框宽度放大 5%",

    // —— 待标注 ——
    taskCreateSourceType: "数据源类型：视频文件、本地文件夹、服务器目录或导入图片",
    taskCreateVideoFile: "创建任务时预选视频，创建后可直接开始切帧",
    taskCreateVideoFolder: "创建任务时预选文件夹，将识别其中所有视频",
    taskCreateServerDir: "服务器上输入目录内的视频文件夹相对路径",
    taskCreateInferMode: "创建后默认的模型测试类型（图片或视频）",
    taskCreateAnnotSourceType: "标注数据来源：输入目录已有批次，或直接上传图片/Zip",
    taskCreateAnnotUploadImages: "创建任务时上传图片，将写入输入目录并进入待标注队列",
    taskCreateAnnotUploadZip: "或上传 Zip 压缩包（与图片上传二选一）",
    taskCreateTrainSourceType: "训练数据来源：本地 YOLO 导出，或直接上传 YOLO Zip",
    taskCreateTrainYoloZip: "标准 YOLO 目录结构的 Zip，训练时上传至远端 Dataset",
    taskCreateImportImages: "制作任务「导入图片」模式：创建时上传图片到批次目录",
    taskCreateImportZip: "或上传 Zip 压缩包导入图片",
    taskCreateAnnotPrefix: "仅标注该前缀下的图片，可从列表选择已有制作批次",
    taskCreateTrainDataset: "导入到远端训练服务器的 Dataset 名称",
    taskCreateInferModel: "远端 YOLO 权重文件路径（.pt）",
    taskCreateAutoStepProduce: "流水线是否包含视频切帧步骤",
    taskCreateAutoVideoFile: "自动化切帧步骤使用的测试视频",
    taskCreateAutoTestImage: "自动化测试步骤使用的图片",
    pendingBatchFilter: "按制作批次目录前缀筛选待标注图片（显示各批次数量）",
    btnJumpCurrent: "批量标注进行中时，滚动列表到当前正在处理的图片",
    taskSidebarSearch: "搜索当前模块的任务（名称、说明、ID）",
    taskSidebarStatusFilter: "按任务状态筛选：草稿、运行中、已完成等",
    btnTaskDuplicate: "复制选中任务的参数，创建新的草稿任务",
    btnPause: "暂停批量任务，可稍后继续",
    btnResume: "从暂停处继续批量标注",
    btnStop: "停止批量任务（需等待当前图片检测完成）",
    pendingSearch: "按文件名或路径过滤待标注列表",
    btnRefreshImages: "重新扫描输入目录，刷新待标注/已标注队列",
    btnClearPending: "永久删除全部待标注原图，不可恢复",
    statDone: "批量任务已处理的图片总数（含成功与跳过）",
    statSuccess: "批量检测成功并写入标注的图片数",
    statSkipped: "未检测到目标而跳过的图片数",

    // —— 编辑器 ——
    btnEditorAdd: "进入绘制模式：在画布上拖拽鼠标添加新检测框",
    btnEditorDel: "删除当前选中的检测框（快捷键 Delete / Backspace）",
    editorLabel: "新框默认类别；修改后也会更新当前选中框的类别",
    editorHint: "编辑器：拖拽框体移动，角点缩放；A 添加框，Del 删除，Ctrl+S 保存",
    progressText: "批量标注当前状态与进度说明",
    reviewModeBadge: "当前正在审查已标注图片，修改后需重新保存",
    editorBoxCount: "当前图片上的有效检测框数量",
    previewStage: "画布：拖拽框体移动，拖动角点缩放；快捷键 A 添加框，Del 删除",

    // —— 已标注 ——
    completedSearch: "按文件名或路径过滤已标注列表",
    btnClearCompleted: "删除全部标注产物（JSON/YOLO/标注图），原图回到待标注",
    exportFormat: "选择打包导出的格式：YOLO 可直接用于训练",
    btnExportCompleted: "将已标注图片的标注文件打包为 Zip 并下载",
    btnExportCurrent: "仅导出当前选中的一张已标注图",

    // —— 配置弹窗 ——
    inputDir: "待标注原图与数据制作批次所在目录（绝对路径）",
    outputDir: "标注结果输出目录：JSON、YOLO 数据集、标注图等（绝对路径）",
    categories: "检测目标类别，逗号分隔，会写入 AI 提示词与 YOLO classes",
    customPrompt: "附加到 AI 检测的自定义提示词，可描述场景或标注要求",
    fmtYolo: "导出 YOLO 格式：images/ + labels/ 目录，可用于模型训练",
    fmtAnnotated: "导出可视化标注图（原图 + 框 + 类别）",
    fmtJson: "导出 JSON 结果文件（编辑器加载标注时使用）",
    fmtVoc: "导出 Pascal VOC 格式（XML + JPEGImages）",
    yoloName: "YOLO 数据集文件夹名称，输出在 output/数据集名/ 下",
    yoloVal: "验证集比例 0~0.9，按文件名哈希稳定划分 train/val",
    apiEndpoint: "Ollama API 地址，例如 http://127.0.0.1:11434",
    apiModel: "视觉模型名称，例如 qwen3-vl:8b",
    uploadFiles: "选择本地图片上传到输入目录",
    btnUpload: "将所选图片保存到输入目录，随后出现在待标注列表",
    btnSaveConfig: "保存配置到服务器并应用到后续检测与导出",
    btnCancelAnnotConfig: "关闭配置弹窗，不保存修改",
    btnCloseAnnotConfig: "关闭配置弹窗",

    // —— 训练 Tab ——
    trainServer: "远程 wl-train-api 服务器地址",
    trainToken: "训练 API 的 X-API-Key 认证令牌",
    btnTrainPing: "测试训练服务器是否可达",
    btnTrainVerify: "验证 API Key 是否有效",
    datasetSelect: "选择已有 Dataset，用于导入数据或创建训练 Job",
    btnRefreshDs: "从训练服务器重新拉取 Dataset 列表",
    btnImportYolo: "将本地 YOLO 数据集 Zip 导入到所选 Dataset",
    newDsName: "新建 Dataset 的名称",
    newDsNames: "Dataset 类别列表，留空则使用当前标注配置的类别",
    btnCreateDs: "在训练服务器上创建新的 Dataset",
    jobId: "训练任务 ID，创建 Job 后自动填入",
    jobModel: "远端预训练模型路径（服务器上的 .pt 文件）",
    jobOut: "远端训练输出目录，权重与日志保存在此",
    jobEpochs: "训练轮数 Epochs",
    jobBatch: "每批样本数 Batch Size",
    jobImgsz: "训练输入图像尺寸（像素），常用 640",
    btnCreateJob: "根据当前 Dataset 和参数创建训练 Job",
    btnStartJob: "不重新导入 YOLO，直接用当前 Dataset 开始训练",
    btnStopJob: "停止正在运行的训练 Job",
    btnClearTrainLog: "清空右侧训练日志显示",

    videoSourceMode: "输入视频来源：单文件、本地文件夹或服务器目录",
    videoFile: "选择待切帧的本地视频文件",
    videoFolder: "选择本地文件夹，自动遍历其中所有视频",
    videoServerDir: "服务器上输入目录内的视频文件夹路径",
    videoServerRecursive: "扫描服务器目录时是否包含子文件夹",
    produceImportImages: "选择多张图片作为输入数据导入",
    produceImportZip: "选择 Zip 包作为输入数据导入",
    btnVideoExtract: "按右侧输出配置切帧，结果保存到输出批次目录",
    btnVideoExtractStop: "停止当前切帧任务",
    btnOpenProduceConfig: "打开配置（输入/输出目录等）",
    btnProduceExportCurrent: "下载当前预览的单张图片",
    btnGoAnnotFromTrain: "切换到标注页并筛选该制作批次的待标注图片",
    btnDeleteJob: "删除远端训练 Job",
    produceBatchForTrain: "选择数据制作页生成的批次，先去标注再导入 YOLO",
    btnProduceImportImages: "选择并导入图片到输出批次",
    btnProduceImportZip: "选择并导入 Zip 到输出批次",
    btnGoAnnot: "切换到数据标注页，并筛选当前批次的待标注图片",
    produceSubdir: "输出批次目录，切帧/导入的图片保存到输入目录下的此路径",
    videoMode: "输出切帧方式：按帧间隔或按时间间隔",
    videoInterval: "输出切帧：每隔 N 帧保存一张",
    videoSeconds: "输出切帧：每隔 N 秒保存一张",
    videoMaxFrames: "每个视频最多输出张数，0 表示不限",
    videoPrefix: "输出图片文件名前缀",
    produceSourceSearch: "搜索左侧数据源列表",
    produceSourceList: "待切帧视频、待导入图片等原始数据",
    btnProduceRefreshSources: "刷新左侧数据源列表",
    produceProcessedSearch: "搜索右侧已处理批次",
    produceProcessedList: "切帧或导入完成的批次；点击加载右侧缩略图，再点缩略图在中间预览",
    btnProduceRefreshBatches: "刷新右侧已处理列表",
    btnProduceExport: "将当前批次所有图片打包为 Zip 下载",
    btnProduceClearBatch: "永久删除当前选中批次及其全部图片",
    btnProduceClearAll: "永久删除全部已处理批次及其图片",
    btnProducePrevImage: "上一张；长按可连续切换",
    btnProduceNextImage: "下一张；长按可连续切换",
    btnProducePrevPage: "预览上一页缩略图",
    btnProduceNextPage: "预览下一页缩略图",

    // —— 模型测试 Tab ——
    inferModel: "远端服务器上的 .pt 权重路径，默认与训练页模型路径相同",
    inferConf: "检测置信度阈值，越低检出越多但误检可能增加",
    inferImgsz: "推理输入尺寸，需与训练时 imgsz 接近",
    inferImageFile: "选择一张本地图片进行推理测试",
    inferVideoFile: "选择视频后按帧间隔采样，逐帧推理并预览带框结果",
    inferVideoInterval: "视频测试每隔 N 帧采样一次",
    inferVideoMaxFrames: "视频测试最多推理的帧数",
    btnRunInferTest: "调用远端 wl-train-api 对所选文件跑 YOLO 检测",
    btnTrainQuickStart: "从本机输出目录导入 YOLO 到远端 Dataset，并自动创建 Job、开始训练",
    btnTrainConnect: "连接训练服务器并刷新 Dataset 列表",
  };

  const STEP_TIPS = {
    1: "① 选图：从左侧待标注或右侧已标注列表选择要处理的图片",
    2: "② AI 检测：调用视觉模型自动生成目标检测框",
    3: "③ 修框：在画布上拖拽、缩放或手动添加/删除框",
    4: "④ 保存：将标注写入输出目录，已标注图移入右侧列表",
  };

  const PRODUCE_STEP_TIPS = {
    1: "① 选数据源：选择视频/图片，点击左侧列表可预览",
    2: "② 切帧 / 导入：执行切帧或导入，输出到批次目录",
    3: "③ 预览：在中间查看大图，右侧浏览缩略图列表",
  };

  const TRAIN_STEP_TIPS = {
    1: "① 填写服务器地址并连接",
    2: "② 选择或自动创建 Dataset",
    3: "③ 导入 YOLO 并开始训练",
  };

  const TAB_TIPS = {
    produce: "数据制作：左输入、中预览大图、右输出配置与预览列表",
    annot: "数据标注：单张选图 → AI 检测 → 手动修框 → 保存",
    train: "模型训练：导出 YOLO 后一键导入并启动远端训练",
    test: "模型测试：用训练好的 YOLO 权重对图片或视频跑推理验证效果",
    auto: "自动化：勾选制作/标注/训练/测试步骤，一键串联执行",
    btnRunAutomation: "按勾选顺序启动自动化流水线（SSE 实时日志）",
    btnAutoStop: "停止自动化流水线与批量标注",
    autoStepProduce: "从视频切帧生成批次数据",
    autoStepAnnotate: "对批次内待标注图片批量 AI 检测并导出 YOLO",
    autoStepTrain: "导入 YOLO 到远端 Dataset 并启动训练 Job",
    autoStepTest: "流水线结束后用测试图跑远端推理验证",
  };

  const BLOCK_TIPS = {
    "panel-pending": "尚未标注的图片；可批量 AI 处理或单张精标",
    "panel-preview": "图像与检测框编辑器，支持拖拽修框",
    "panel-completed": "已完成标注的图片，可审查修框、导出或清空标注",
    "panel-produce-source": "待处理的原始视频与图片；上方为输入配置",
    "panel-produce-done": "切帧或导入完成的数据批次；上方为输出配置",
    "produce-input-config": "输入侧配置：视频来源、切帧与导入操作",
    "produce-output-config": "输出侧配置：保存目录与切帧参数",
    "pending-batch": "批量 AI 标注控制区，仅处理待标注队列",
  };

  const STAT_TIPS = {
    已处理: "批量任务已处理的图片总数",
    成功: "检测出目标并成功保存的图片数",
    跳过: "未检测到有效目标而跳过的图片数",
  };

  let bubble = null;
  let activeHost = null;
  let hideTimer = null;

  function ensureBubble() {
    if (bubble) return bubble;
    bubble = document.createElement("div");
    bubble.className = "tip-bubble";
    bubble.setAttribute("role", "tooltip");
    bubble.hidden = true;
    document.body.appendChild(bubble);
    return bubble;
  }

  function positionBubble(host) {
    if (!bubble || bubble.hidden) return;
    const rect = host.getBoundingClientRect();
    const pad = 8;
    const bw = bubble.offsetWidth;
    const bh = bubble.offsetHeight;

    let left = rect.left + rect.width / 2 - bw / 2;
    left = Math.max(pad, Math.min(left, window.innerWidth - bw - pad));

    let top = rect.bottom + pad;
    if (top + bh > window.innerHeight - pad) {
      top = rect.top - bh - pad;
    }
    if (top < pad) top = pad;

    bubble.style.left = `${left}px`;
    bubble.style.top = `${top}px`;
  }

  function showTip(host) {
    const text = host.dataset.tip;
    if (!text) return;
    clearTimeout(hideTimer);
    activeHost = host;
    const b = ensureBubble();
    b.textContent = text;
    b.hidden = false;
    requestAnimationFrame(() => positionBubble(host));
  }

  function hideTip() {
    hideTimer = setTimeout(() => {
      if (bubble) bubble.hidden = true;
      activeHost = null;
    }, 80);
  }

  function bindTip(id, text) {
    const el = document.getElementById(id);
    if (el && text) {
      el.dataset.tip = text;
      el.removeAttribute("title");
    }
  }

  function bindLabelTips() {
    document.querySelectorAll("label").forEach((label) => {
      if (label.dataset.tip) return;
      let field =
        label.querySelector("input, textarea, select") ||
        (label.htmlFor && document.getElementById(label.htmlFor));
      if (!field && label.nextElementSibling?.matches?.("input, textarea, select")) {
        field = label.nextElementSibling;
      }
      const tip = field?.dataset?.tip;
      if (tip) label.dataset.tip = tip;
    });

    document.querySelectorAll(".chip input[type=checkbox]").forEach((input) => {
      const chip = input.closest(".chip");
      if (chip && input.dataset.tip) chip.dataset.tip = input.dataset.tip;
    });
  }

  function bindBlockTips() {
    Object.entries(BLOCK_TIPS).forEach(([cls, tip]) => {
      document.querySelectorAll(`.${cls}`).forEach((el) => {
        if (!el.dataset.tip) el.dataset.tip = tip;
      });
    });

    document.querySelectorAll(".stat-key").forEach((el) => {
      const tip = STAT_TIPS[el.textContent.trim()];
      if (tip) el.dataset.tip = tip;
    });

    document.querySelectorAll(".workflow-steps .step").forEach((li) => {
      const isProduce = li.closest(".produce-steps");
      const isTrain = li.closest(".train-steps");
      const tip = isProduce
        ? PRODUCE_STEP_TIPS[li.dataset.step]
        : isTrain
          ? TRAIN_STEP_TIPS[li.dataset.step]
          : STEP_TIPS[li.dataset.step];
      if (tip) li.dataset.tip = tip;
    });

    document.querySelectorAll(".tab[data-tab]").forEach((btn) => {
      const tip = TAB_TIPS[btn.dataset.tab];
      if (tip) btn.dataset.tip = tip;
    });

    document.querySelectorAll(".card-head h2").forEach((h2) => {
      if (h2.dataset.tip) return;
      const tips = {
        数据源: "待切帧视频、待导入图片等原始输入",
        数据输出: "输出配置、已处理批次与缩略图预览列表",
        待标注: "尚未完成标注的图片列表",
        已标注: "已完成标注，可审查、导出或清除",
        快速训练: "选择 Dataset 与训练参数，一键导入 YOLO 并启动",
        测试配置: "填写远端模型路径，选择图片或视频进行推理测试",
        检测预览: "带检测框的推理结果预览；视频模式可切换各帧",
        流水线步骤: "勾选需要连续执行的环节，并填写对应参数",
        运行日志: "自动化流水线实时输出与最终测试预览",
        训练日志: "远端训练 Job 的实时日志输出",
        视频切帧: "将视频切分为单张 JPG，输出到输入目录供标注",
        切帧结果: "显示切帧数量、路径与文件列表",
        导入数据: "视频切帧、图片上传或 Zip 导入，统一进入批次目录",
        已有批次: "输入目录下已制作的数据批次，含切帧与导入结果",
        数据预览: "缩略图网格与大图预览，支持分页浏览",
      };
      const t = tips[h2.textContent.trim()];
      if (t) h2.dataset.tip = t;
    });

    document.querySelectorAll(".dpad-unit-label").forEach((el) => {
      const isLocal = el.closest(".tweak-block-local");
      const kind = el.textContent.trim();
      if (kind === "位移") {
        el.dataset.tip = isLocal
          ? "当前图检测框的位置微调"
          : "全局：影响所有图片 AI 检测框的整体位移";
      } else if (kind === "缩放") {
        el.dataset.tip = isLocal
          ? "当前图检测框的宽高缩放"
          : "全局：影响所有图片 AI 检测框的整体缩放";
      }
    });

    document.querySelectorAll(".editor-tweak-title").forEach((el) => {
      el.dataset.tip =
        el.textContent.trim() === "全局"
          ? "作用于所有图片的 AI 检测与批量标注"
          : "仅作用于当前选中图片，不影响其他图";
    });

    document.querySelectorAll(".log-details summary").forEach((el) => {
      el.dataset.tip = "展开查看批量 AI 标注的详细处理日志";
    });

    document.querySelectorAll(".config-section h3").forEach((h3) => {
      const tips = {
        "输入 / 输出目录": "设置图片输入输出路径、检测类别与 AI 提示词",
        "目录与类别": "设置图片输入输出路径、检测类别与 AI 提示词",
        导出设置: "选择保存标注时输出的文件格式与 YOLO 数据集参数",
        "AI 模型": "配置 Ollama 视觉大模型的连接地址与模型名",
        上传图片: "从本地上传图片到输入目录，加入待标注队列",
      };
      const t = tips[h3.textContent.trim()];
      if (t) h3.dataset.tip = t;
    });
  }

  function initTooltips() {
    Object.entries(TIPS).forEach(([id, text]) => bindTip(id, text));
    bindLabelTips();
    bindBlockTips();

    document.body.addEventListener(
      "mouseover",
      (e) => {
        const host = e.target.closest("[data-tip]");
        if (!host || host === activeHost) return;
        if (activeHost && activeHost !== host) showTip(host);
        else showTip(host);
      },
      true
    );

    document.body.addEventListener(
      "mouseout",
      (e) => {
        const host = e.target.closest("[data-tip]");
        if (!host) return;
        const related = e.relatedTarget?.closest?.("[data-tip]");
        if (related === host) return;
        hideTip();
      },
      true
    );

    window.addEventListener(
      "scroll",
      () => {
        if (activeHost) positionBubble(activeHost);
      },
      true
    );

    window.addEventListener("resize", () => {
      if (activeHost) positionBubble(activeHost);
    });
  }

  window.initTooltips = initTooltips;
})();
