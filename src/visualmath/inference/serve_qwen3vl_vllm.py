"""以进程内兼容修正启动vLLM 0.11.0，不改site-packages或模型权重。

上游依据：https://github.com/vllm-project/vllm/pull/27027/files
实际视觉模块名是visual.*；旧get_mm_mapping返回model.visual.*，
导致LoRA管理器没有排除视觉编码器。这两处前缀必须与实际模块名一致。

修正位于模块顶层，使multiprocessing spawn创建的引擎子进程也会执行。
直接运行api_server的入口在__main__条件中，子进程不会递归启动服务器。
"""

from importlib.metadata import version
import runpy

from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration


def language_only_mm_mapping(self):
    """声明真实的语言、投影和视觉模块前缀，让LoRA只包装语言层。"""
    return MultiModelKeys.from_string_field(
        language_model="language_model",
        connector="visual.merger",
        tower_model="visual.",
    )


def apply_compatibility_fix():
    """仅为已核对的0.11.0应用前缀修正；未知版本或结构直接停止。"""
    if version("vllm") != "0.11.0":
        raise RuntimeError("此兼容入口仅用于vLLM 0.11.0，其他版本需重新核验。")
    mapping = Qwen3VLForConditionalGeneration.get_mm_mapping(None)
    if mapping.tower_model == ["visual."] and mapping.connector == ["visual.merger"]:
        return
    if (mapping.language_model != ["language_model"]
            or mapping.tower_model != ["model.visual."]
            or mapping.connector != ["model.visual.merger"]):
        raise RuntimeError(f"未识别的Qwen3-VL模块映射，拒绝自动修改：{mapping}")
    Qwen3VLForConditionalGeneration.get_mm_mapping = language_only_mm_mapping
    print("[VisualMath compat] Qwen3-VL: 视觉层前缀修正为visual.*，仅语言层启用LoRA。", flush=True)


apply_compatibility_fix()

if __name__ == "__main__":
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")
