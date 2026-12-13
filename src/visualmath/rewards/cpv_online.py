"""训练中使用的八词循环扣分和隔离的视觉事实裁判。"""
import ast
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler, Request

from src.visualmath.rewards.loop_detection import flatten_ids, loop_metrics

ROOT = Path(__file__).resolve().parents[3]
JUDGE_URL = 'http://127.0.0.1:18093/v1/completions'
JUDGE_NAME = 'visualmath-judge-32b'
JUDGE_MODEL = ROOT / 'models/Qwen3-32B-AWQ'
AUTHOR_SOURCE = ROOT / 'reference/Perception-R1/verl/utils/reward_score/math_with_visual.py'
FACTS = ROOT / 'datasets/manifests/visualmath/visual_facts_full_20261207/train_visual_facts.jsonl'
OFFLINE_MANIFEST = ROOT / 'results/visualmath/grpo/cpv_80_20261206/judge_qwen3_32b_awq_20261207/binary_manifest.json'


def guarded_loop8(text, ids):
    """保留历史字符和真实 Token 检测，对重复八词窗口使用免罚区间。"""
    parts = loop_metrics(text, ids, word_ngram=8)
    word = max(0., (parts['p_word'] - .20) / .80) if len(flatten_ids(ids)) >= 128 else 0.
    return dict(parts, p_word_guarded=word, p_guarded=max(word, parts['p_char'], parts['p_token']))


def author_prompt():
    """读取离线审计同一个提示词，并用审计记录验证。"""
    tree = ast.parse(AUTHOR_SOURCE.read_text())
    prompt = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'system_prompt' for t in node.targets))
    if prompt != json.loads(OFFLINE_MANIFEST.read_text())['upstream_prompt']:
        raise ValueError('裁判提示词与离线审计不一致')
    return prompt


def read_facts():
    """读取完整训练题索引，空事实仍按同题组保留。"""
    content = FACTS.read_bytes()
    expected = json.loads(FACTS.with_name('coverage.json').read_text())
    digest = hashlib.sha256(content).hexdigest()
    rows = [json.loads(line) for line in content.splitlines()]
    facts = {r['sample_id']: [fact['text'] for fact in r['facts']] for r in rows}
    if (digest != expected['output_sha256'] or not len(rows) == len(facts) == 812
            or sum(map(bool, facts.values())) != 805 or any(r['split'] != 'train' for r in rows)):
        raise ValueError('视觉事实清单发生变化或不属于完整 Train')
    return facts, digest


class BinaryJudge:
    """在本机 vLLM 服务中复用同一题的公共前缀，按回答次序读取标签。"""

    def __init__(self):
        from transformers import AutoTokenizer

        self.system = author_prompt()
        offline = json.loads(OFFLINE_MANIFEST.read_text())
        model = json.loads((JUDGE_MODEL / 'download_manifest.json').read_text())
        if (model['revision'] != offline['model_revision'] or
                hashlib.sha256((JUDGE_MODEL / 'config.json').read_bytes()).hexdigest() != offline['model_config_sha256']):
            raise ValueError('本地裁判与离线审计模型版本不一致')
        self.tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL, local_files_only=True)
        self.opener = build_opener(ProxyHandler({}))

    def score(self, facts, completions):
        """只提交参考事实和回答，缺任何一个合法结果就拒绝整批。"""
        tags = ''.join(f'<info{i}>([01])</info{i}>' for i in range(1, len(facts) + 1))
        annotations = '\n'.join(f'<info{i}>{fact}</info{i}>' for i, fact in enumerate(facts, 1))
        prompts = [self.tokenizer.apply_chat_template([
            {'role': 'system', 'content': self.system},
            {'role': 'user', 'content': f'Visual Key Information: {annotations}\nResponse: {response}\n'}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for response in completions]
        record = dict(model=JUDGE_NAME, prompt=prompts, temperature=0, top_p=1, max_tokens=512,
                      structured_outputs={'regex': tags})
        request = Request(JUDGE_URL, json.dumps(record).encode(), {'Content-Type': 'application/json'})
        with self.opener.open(request, timeout=90) as response:
            choices = json.load(response)['choices']
        choices = sorted(choices, key=lambda choice: choice['index'])
        if [choice['index'] for choice in choices] != list(range(len(completions))):
            raise ValueError('裁判响应缺少或重复回答')
        parsed = []
        for choice in choices:
            match = re.fullmatch(tags, choice['text'])
            if not match:
                raise ValueError('裁判事实编号、项数或分值非法')
            bits = list(map(int, match.groups()))
            parsed.append(dict(bits=bits, raw=choice['text'], visual_reward=sum(bits) / len(facts)))
        return parsed


def score_group(judge, facts, completions):
    """无标签或裁判失败时按整组回退并保留诊断。"""
    if not facts:
        return [0.] * len(completions), dict(status='no_facts', seconds=0., attempts=0)
    start = perf_counter()
    errors = []
    for attempt in (1, 2):
        try:
            result = judge.score(facts, completions)
            return [item['visual_reward'] for item in result], dict(
                status='judge_ok', seconds=perf_counter()-start, attempts=attempt, results=result, errors=errors)
        except (URLError, OSError, KeyError, TypeError, ValueError) as error:
            errors.append(str(error))
    return [0.] * len(completions), dict(status='judge_error', seconds=perf_counter()-start, attempts=2, errors=errors)
