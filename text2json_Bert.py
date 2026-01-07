"""基于 BERT 的中文指令到无人机动作 JSON 转换。

该模块的目标与 `text2json_Qwen.py` 一致——把用户的自然语言指令解析成
符合约定结构的 JSON。不同之处在于，这里使用预训练 BERT 模型提供的
语义嵌入进行模板匹配与语义相似度判定，结合规则抽取距离、角度等参
数，构建稳定的动作序列。

输出 JSON 结构示例::

	{
		"actions": [
			{"type": "takeoff"},
			{"type": "move", "direction": "forward", "distance_cm": 80},
			{"type": "rotate", "direction": "cw", "degrees": 180},
			{"type": "land"}
		]
	}

主要步骤：
1. 通过正则/关键词快速捕获明显的动作描述；
2. 对于模糊或未命中的段落，借助 BERT 句向量与模板语句计算余弦相似度
   进行分类；
3. 使用规则与数字解析函数提取距离、角度、持续时间和速度等参数，并做
   合规范围裁剪；
4. 组合成动作列表并返回。
"""

from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# ------------------------- 模型与常量配置 -------------------------

MODEL_PATH = os.environ.get("TEXT2JSON_BERT_MODEL", "bert-base-chinese")

MOVE_DIRECTIONS = {"forward", "back", "left", "right", "up", "down"}
ROTATE_DIRECTIONS = {"cw", "ccw"}

MIN_DISTANCE_CM = 20
MAX_DISTANCE_CM = 500
MIN_DEGREES = 1
MAX_DEGREES = 360
MIN_HOVER_SECONDS = 0.5
MAX_HOVER_SECONDS = 15.0
MIN_SPEED_CMPS = 10
MAX_SPEED_CMPS = 100

DEFAULT_MOVE_DISTANCE = 60
DEFAULT_ROTATE_DEGREES = 90
DEFAULT_HOVER_SECONDS = 2.0
DEFAULT_SPEED_CMPS = 30

SIMILARITY_THRESHOLD = 0.55

CONNECTORS = [
	"然后",
	"之后",
	"接着",
	"接下来",
	"最后",
	"再",
	"并且",
	"同时",
	"随后",
]

TAKEOFF_KEYWORDS = ["起飞", "升空", "飞起来", "准备起飞"]
LAND_KEYWORDS = ["降落", "着陆", "落地", "回来", "返回降落"]
HOVER_KEYWORDS = ["悬停", "停在原地", "原地悬停", "停留", "保持不动"]
STOP_KEYWORDS = ["紧急停", "立刻停", "停止动作", "马上停", "停下"]
SPEED_KEYWORDS = ["速度", "加速", "减速", "提速", "调速"]

MOVE_SYNONYMS: Dict[str, Iterable[str]] = {
	"forward": ["向前", "往前", "前进", "朝前", "往前飞", "向前飞"],
	"back": ["向后", "往后", "后退", "倒退"],
	"left": ["向左", "往左", "左移", "偏左", "朝左"],
	"right": ["向右", "往右", "右移", "偏右", "朝右"],
	"up": ["上升", "升高", "往上", "向上", "飞高一点"],
	"down": ["下降", "降下", "往下", "向下", "降低高度"],
}

ROTATE_SYNONYMS: Dict[str, Iterable[str]] = {
	"cw": ["顺时针", "右转", "向右转", "右旋", "朝右旋转", "顺时针旋转"],
	"ccw": ["逆时针", "左转", "向左转", "左旋", "朝左旋转", "逆时针旋转"],
}

# BERT 模板语句，用于语义相似度分类
ACTION_TEMPLATES: Dict[str, List[str]] = {
	"takeoff": ["无人机起飞", "开始起飞", "准备升空"],
	"land": ["准备降落", "安全着陆", "落地收尾"],
	"hover": ["原地悬停", "保持位置不动", "悬停等待"],
	"stop": ["立即停止", "紧急停机", "马上停下"],
	"speed": ["把速度调到", "设定飞行速度", "调整速度"],
	"move_forward": ["向前飞行", "往前移动", "朝前推进"],
	"move_back": ["向后飞行", "往后撤退", "倒退回去"],
	"move_left": ["向左飞行", "往左移动", "朝左侧挪动"],
	"move_right": ["向右飞行", "往右移动", "朝右侧挪动"],
	"move_up": ["向上爬升", "往上飞", "提高高度"],
	"move_down": ["向下下降", "降低高度", "往下飞"],
	"rotate_cw": ["顺时针旋转", "向右转圈", "朝右转动"],
	"rotate_ccw": ["逆时针旋转", "向左转圈", "朝左转动"],
}


# ------------------------- BERT 编码工具 -------------------------

_TOKENIZER: Optional[AutoTokenizer] = None
_MODEL: Optional[AutoModel] = None
_DEVICE: Optional[torch.device] = None


def _ensure_model() -> Tuple[AutoTokenizer, AutoModel, torch.device]:
	"""懒加载 BERT 模型与分词器。"""

	global _TOKENIZER, _MODEL, _DEVICE
	if _TOKENIZER is None or _MODEL is None or _DEVICE is None:
		tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
		model = AutoModel.from_pretrained(MODEL_PATH)
		device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
		model.to(device)
		model.eval()
		_TOKENIZER = tokenizer
		_MODEL = model
		_DEVICE = device
	return _TOKENIZER, _MODEL, _DEVICE  # type: ignore[return-value]


@lru_cache(maxsize=256)
def _sentence_embedding(text: str) -> torch.Tensor:
	tokenizer, model, device = _ensure_model()
	encoded = tokenizer(
		text,
		return_tensors="pt",
		truncation=True,
		max_length=96,
	)
	encoded = {k: v.to(device) for k, v in encoded.items()}
	with torch.no_grad():
		# use explicit forward to avoid static type checker complaints about calling AutoModel
		outputs = model.forward(**encoded)
	last_hidden = outputs.last_hidden_state
	mask = encoded["attention_mask"].unsqueeze(-1)
	summed = (last_hidden * mask).sum(dim=1)
	counts = mask.sum(dim=1).clamp(min=1e-6)
	mean_pool = summed / counts
	normalized = F.normalize(mean_pool, p=2, dim=1)
	return normalized[0].cpu()


@lru_cache(maxsize=32)
def _template_embeddings() -> Dict[str, torch.Tensor]:
	embeddings: Dict[str, torch.Tensor] = {}
	for label, examples in ACTION_TEMPLATES.items():
		vectors = [
			_sentence_embedding(example)
			for example in examples
		]
		if not vectors:
			continue
		stacked = torch.stack(vectors, dim=0)
		mean_vec = F.normalize(stacked.mean(dim=0, keepdim=True), p=2, dim=1)[0]
		embeddings[label] = mean_vec
	return embeddings


def _cosine_similarity(vec_a: torch.Tensor, vec_b: torch.Tensor) -> float:
	return float(torch.dot(vec_a, vec_b))


# ------------------------- 文本分段与预处理 -------------------------


def _split_clauses(text: str) -> List[str]:
	"""根据标点和连接词将文本拆分成较短的子句。"""

	if not text:
		return []
	normalized = re.sub(r"[，,;；]\s*", "。", text)
	for connector in CONNECTORS:
		normalized = normalized.replace(connector, f"。{connector}")

	raw_parts = re.split(r"[。！？\n]", normalized)
	clauses: List[str] = []
	for part in raw_parts:
		part = part.strip()
		if not part:
			continue
		for connector in CONNECTORS:
			if part.startswith(connector):
				part = part[len(connector):].strip()
		if not part:
			continue
		clauses.append(part)

	# 若仍包含多个动词触发词，则进一步按动作提示分割
	cue_pattern = re.compile(
		r"(?=(起飞|降落|悬停|停止|速度|向前|往前|前进|向后|后退|向左|左转|向右|右转|上升|下降|顺时针|逆时针))"
	)
	final_clauses: List[str] = []
	for clause in clauses:
		indices = [m.start() for m in cue_pattern.finditer(clause) if m.start() != 0]
		if not indices:
			final_clauses.append(clause)
			continue
		start = 0
		for idx in indices:
			segment = clause[start:idx].strip()
			if segment:
				final_clauses.append(segment)
			start = idx
		tail = clause[start:].strip()
		if tail:
			final_clauses.append(tail)
	return final_clauses or clauses


# ------------------------- 数值解析工具 -------------------------

CHINESE_DIGITS = {
	"零": 0,
	"〇": 0,
	"一": 1,
	"二": 2,
	"两": 2,
	"三": 3,
	"四": 4,
	"五": 5,
	"六": 6,
	"七": 7,
	"八": 8,
	"九": 9,
}

CHINESE_UNITS = {
	"十": 10,
	"百": 100,
	"千": 1000,
	"万": 10_000,
	"亿": 100_000_000,
}


def _parse_chinese_integer(text: str) -> Optional[int]:
	if not text:
		return None
	total = 0
	section = 0
	number = 0
	text = text.replace("两", "二")

	for char in text:
		if char in CHINESE_DIGITS:
			number = CHINESE_DIGITS[char]
		elif char in CHINESE_UNITS:
			unit = CHINESE_UNITS[char]
			if unit >= 10_000:
				section = (section + number) * unit
				total += section
				section = 0
				number = 0
			else:
				if number == 0:
					number = 1
				section += number * unit
				number = 0
		elif char == "零":
			continue
		else:
			return None
	return total + section + number


def _parse_chinese_decimal(text: str) -> float:
	value = 0.0
	base = 0.1
	for char in text:
		digit = CHINESE_DIGITS.get(char)
		if digit is None:
			continue
		value += digit * base
		base /= 10
	return value


def _parse_number(token: str) -> Optional[float]:
	token = token.strip()
	if not token:
		return None

	if re.fullmatch(r"\d+(?:\.\d+)?", token):
		return float(token)

	if token.endswith("半") and token != "半":
		base = _parse_number(token[:-1])
		if base is None:
			return None
		return base + 0.5

	if token == "半":
		return 0.5

	if "点" in token:
		integer, decimal = token.split("点", 1)
		int_value = _parse_number(integer) or 0.0
		dec_value = _parse_chinese_decimal(decimal)
		return int_value + dec_value

	integer = _parse_chinese_integer(token)
	if integer is not None:
		return float(integer)

	# 尝试将中文数字与阿拉伯数字混合的情况中的阿拉伯部分取出
	digits = re.findall(r"\d+", token)
	if digits:
		return float(digits[0])

	return None


def _extract_distance(text: str, default: int = DEFAULT_MOVE_DISTANCE) -> int:
	pattern = re.compile(
		r"([零一二三四五六七八九十百千万两〇半\d\.]+)\s*(米|公尺|m|厘米|公分|cm)"
	)
	match = pattern.search(text)
	if match:
		value = _parse_number(match.group(1))
		unit = match.group(2)
		if value is not None:
			if unit in {"米", "公尺", "m"}:
				distance = value * 100.0
			else:
				distance = value
			distance_int = int(round(distance))
			return int(min(MAX_DISTANCE_CM, max(MIN_DISTANCE_CM, distance_int)))

	digits = re.search(r"(\d{2,3})(?!\d)", text)
	if digits:
		distance_int = int(digits.group(1))
		return int(min(MAX_DISTANCE_CM, max(MIN_DISTANCE_CM, distance_int)))

	return int(min(MAX_DISTANCE_CM, max(MIN_DISTANCE_CM, int(default))))


def _extract_degrees(text: str, default: int = DEFAULT_ROTATE_DEGREES) -> int:
	pattern = re.compile(
		r"([零一二三四五六七八九十百千万两〇半\d\.]+)\s*(度|°|圈)"
	)
	match = pattern.search(text)
	if match:
		value = _parse_number(match.group(1))
		unit = match.group(2)
		if value is not None:
			degrees = value * 360.0 if unit == "圈" else value
			degrees_int = int(round(degrees))
			return int(min(MAX_DEGREES, max(MIN_DEGREES, degrees_int)))

	digits = re.search(r"(\d{2,3})(?!\d)", text)
	if digits:
		degrees_int = int(digits.group(1))
		return int(min(MAX_DEGREES, max(MIN_DEGREES, degrees_int)))

	return int(min(MAX_DEGREES, max(MIN_DEGREES, int(default))))


def _extract_duration(text: str, default: float = DEFAULT_HOVER_SECONDS) -> float:
	pattern = re.compile(
		r"([零一二三四五六七八九十百千万两〇半\d\.]+)\s*(秒钟?|s|S|分钟?|分|min)"
	)
	match = pattern.search(text)
	if match:
		value = _parse_number(match.group(1))
		unit = match.group(2)
		if value is not None:
			seconds = value * 60.0 if unit in {"分钟", "分", "min"} else value
			seconds = max(MIN_HOVER_SECONDS, min(MAX_HOVER_SECONDS, seconds))
			return round(seconds, 2)

	return round(max(MIN_HOVER_SECONDS, min(MAX_HOVER_SECONDS, default)), 2)


def _extract_speed(text: str, default: int = DEFAULT_SPEED_CMPS) -> int:
	pattern = re.compile(
		r"([零一二三四五六七八九十百千万两〇半\d\.]+)\s*(厘米每秒|cm/s|CM/S|厘米/秒|米每秒|m/s|M/S|速度)"
	)
	match = pattern.search(text)
	if match:
		value = _parse_number(match.group(1))
		unit = match.group(2)
		if value is not None:
			if unit in {"米每秒", "m/s", "M/S"}:
				speed = value * 100.0
			else:
				speed = value
			speed_int = int(round(speed))
			return int(min(MAX_SPEED_CMPS, max(MIN_SPEED_CMPS, speed_int)))

	digits = re.search(r"(\d{2,3})(?!\d)", text)
	if digits:
		speed_int = int(digits.group(1))
		return int(min(MAX_SPEED_CMPS, max(MIN_SPEED_CMPS, speed_int)))

	return int(min(MAX_SPEED_CMPS, max(MIN_SPEED_CMPS, default)))


# ------------------------- 动作抽取核心逻辑 -------------------------


def _collect_keyword_actions(sentence: str) -> List[Tuple[int, Dict[str, object]]]:
	candidates: List[Tuple[int, Dict[str, object]]] = []

	def append_unique(index: int, action: Dict[str, object]) -> None:
		key = (action.get("type"), action.get("direction"))
		for existing_index, existing_action in candidates:
			existing_key = (existing_action.get("type"), existing_action.get("direction"))
			if existing_key == key and abs(existing_index - index) < 2:
				return
		candidates.append((index, action))

	for keyword in TAKEOFF_KEYWORDS:
		for match in re.finditer(keyword, sentence):
			append_unique(match.start(), {"type": "takeoff"})

	for keyword in LAND_KEYWORDS:
		for match in re.finditer(keyword, sentence):
			append_unique(match.start(), {"type": "land"})

	for keyword in STOP_KEYWORDS:
		for match in re.finditer(keyword, sentence):
			append_unique(match.start(), {"type": "stop"})

	for keyword in HOVER_KEYWORDS:
		for match in re.finditer(keyword, sentence):
			window = sentence[max(0, match.start() - 12): match.end() + 12]
			duration = _extract_duration(window)
			append_unique(match.start(), {"type": "hover", "duration_s": duration})

	for keyword in SPEED_KEYWORDS:
		for match in re.finditer(keyword, sentence):
			window = sentence[max(0, match.start() - 12): match.end() + 12]
			speed = _extract_speed(window)
			append_unique(match.start(), {"type": "speed", "speed_cmps": speed})

	for direction, words in MOVE_SYNONYMS.items():
		for word in words:
			for match in re.finditer(word, sentence):
				window = sentence[max(0, match.start() - 12): match.end() + 12]
				distance = _extract_distance(window)
				append_unique(
					match.start(),
					{
						"type": "move",
						"direction": direction,
						"distance_cm": distance,
					},
				)

	for direction, words in ROTATE_SYNONYMS.items():
		for word in words:
			for match in re.finditer(word, sentence):
				window = sentence[max(0, match.start() - 12): match.end() + 12]
				degrees = _extract_degrees(window)
				append_unique(
					match.start(),
					{
						"type": "rotate",
						"direction": direction,
						"degrees": degrees,
					},
				)

	return candidates


def _classify_with_bert(clause: str) -> Optional[Tuple[str, float]]:
	if not clause.strip():
		return None

	embedding = _sentence_embedding(clause)
	templates = _template_embeddings()

	best_label: Optional[str] = None
	best_score = -math.inf

	for label, ref in templates.items():
		score = _cosine_similarity(embedding, ref)
		if score > best_score:
			best_label = label
			best_score = score

	if best_label is None or best_score < SIMILARITY_THRESHOLD:
		return None

	return best_label, best_score


def _action_from_label(label: str, clause: str) -> Optional[Dict[str, object]]:
	if label == "takeoff":
		return {"type": "takeoff"}
	if label == "land":
		return {"type": "land"}
	if label == "hover":
		return {"type": "hover", "duration_s": _extract_duration(clause)}
	if label == "stop":
		return {"type": "stop"}
	if label == "speed":
		return {"type": "speed", "speed_cmps": _extract_speed(clause)}
	if label.startswith("move_"):
		direction = label.split("_", 1)[1]
		if direction not in MOVE_DIRECTIONS:
			return None
		return {
			"type": "move",
			"direction": direction,
			"distance_cm": _extract_distance(clause),
		}
	if label.startswith("rotate_"):
		direction = label.split("_", 1)[1]
		if direction not in ROTATE_DIRECTIONS:
			return None
		return {
			"type": "rotate",
			"direction": direction,
			"degrees": _extract_degrees(clause),
		}
	return None


def _collect_semantic_actions(sentence: str) -> List[Tuple[int, Dict[str, object]]]:
	clauses = _split_clauses(sentence)
	semantic_actions: List[Tuple[int, Dict[str, object]]] = []
	for clause in clauses:
		prediction = _classify_with_bert(clause)
		if not prediction:
			continue
		label, _score = prediction
		action = _action_from_label(label, clause)
		if not action:
			continue
		position = sentence.find(clause)
		if position == -1:
			position = len(sentence)
		semantic_actions.append((position, action))
	return semantic_actions


def _merge_actions(
	keyword_actions: List[Tuple[int, Dict[str, object]]],
	semantic_actions: List[Tuple[int, Dict[str, object]]],
) -> List[Dict[str, object]]:
	combined: List[Tuple[int, Dict[str, object]]] = keyword_actions[:]
	existing_keys = {
		(action.get("type"), action.get("direction"))
		for _idx, action in keyword_actions
	}

	for index, action in semantic_actions:
		key = (action.get("type"), action.get("direction"))
		if key in existing_keys:
			continue
		combined.append((index, action))
		existing_keys.add(key)

	combined.sort(key=lambda item: item[0])
	return [action for _, action in combined]


def text2json(sentence: str) -> Dict[str, List[Dict[str, object]]]:
	"""将中文句子解析为动作 JSON。"""

	if not sentence or not sentence.strip():
		raise ValueError("输入为空，无法解析动作")

	keyword_actions = _collect_keyword_actions(sentence)
	semantic_actions = _collect_semantic_actions(sentence) if not keyword_actions else []
	actions = _merge_actions(keyword_actions, semantic_actions)

	if not actions:
		raise ValueError("未能解析出有效的无人机动作")

	return {"actions": actions}


def _interactive_loop() -> None:
	import time
	print("BERT 模型设备:", _ensure_model()[2])
	while True:
		try:
			start_time = time.time()
			user = input("\n请输入指令（q 退出）：").strip()
			end_time = time.time()
			print("输入耗时:", end_time - start_time)
		except EOFError:
			break
		if user.lower() in {"q", "quit", "exit"}:
			break
		if not user:
			continue
		try:
			result = text2json(user)
			print(json.dumps(result, ensure_ascii=False))
		except Exception as exc:  # pylint: disable=broad-except
			print("解析失败:", exc)


if __name__ == "__main__":
	_interactive_loop()

