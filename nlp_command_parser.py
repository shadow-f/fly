"""Natural-language command parsing.

This module is intentionally independent from STT and the drone execution.
It converts Chinese text into the agreed JSON schema:

	{"actions": [{"type": "takeoff"}, ...]}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ParseResult:
	actions: List[Dict[str, object]]


def parse_text_to_actions(text: str) -> ParseResult:
	"""Parse Chinese instruction text into an action list."""

	text = (text or "").strip()
	if not text:
		raise ValueError("输入文本为空")

	# Keep import local so users who only want STT can still run.
	from text2json_Bert import text2json  # local project module

	payload = text2json(text)
	actions = payload.get("actions")
	if not isinstance(actions, list) or not actions:
		raise ValueError("解析结果不包含 actions")
	return ParseResult(actions=actions)
