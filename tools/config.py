"""公共配置：显式指定仓库外的业务目录，不按系统用户名猜测。"""

import os
from pathlib import Path

DATA_ROOT    = Path(os.getenv('DATA_ROOT') or '~/.local/share/sport_ontology/muscle_wiki').expanduser()
TOOLS_DIR    = Path(__file__).resolve().parent
PROMPTS_DIR  = TOOLS_DIR / 'prompts'


def load_prompts(script: str, lang: str) -> dict:
    """加载 prompts/{script}_{lang}.json，结果缓存（同进程内幂等）。"""
    import json
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def _load(path: str) -> dict:
        return json.loads(Path(path).read_text('utf-8'))

    return _load(str(PROMPTS_DIR / f'{script}_{lang}.json'))


# ── 语言感知路径工具 ───────────────────────────────────────────────────────────

def augment_name(view: str, lang: str = 'cn') -> str:
    """每视频目录下的 augment 文件名，例如 augment_front_cn.json。"""
    return f'augment_{view}_{lang}.json'


class LangPaths:
    """集中管理 tools/ 目录下所有语言相关的全局文件路径。

    用法：
        p = LangPaths('cn')
        p.slot_vocab      # tools/slot_vocab_cn.json
        p.hard_all        # tools/hard_all_cn.jsonl
    """
    def __init__(self, lang: str = 'cn'):
        self.lang = lang
        d = TOOLS_DIR
        self.slot_vocab              = d / f'slot_vocab_{lang}.json'
        self.slot_ontology           = d / f'slot_ontology_{lang}.json'
        self.eval_results            = d / f'eval_results_{lang}.jsonl'
        self.eval_results_hard       = d / f'eval_results_hard_{lang}.jsonl'
        self.eval_results_cloze      = d / f'eval_results_cloze_{lang}.jsonl'
        self.eval_results_cloze_hard = d / f'eval_results_cloze_hard_{lang}.jsonl'
        self.cloze_table             = d / f'cloze_table_{lang}.jsonl'
        self.cloze_table_hard        = d / f'cloze_table_hard_{lang}.jsonl'
        self.eval_stats              = d / f'eval_stats_{lang}.json'
        self.hard_all                = d / f'hard_all_{lang}.jsonl'
        self.eval_accuracy           = d / f'eval_accuracy_{lang}.png'
        self.slot_overview_png       = d / f'slot_overview_{lang}.png'
        self.slot_vocab_png          = d / f'slot_vocab_{lang}.png'
