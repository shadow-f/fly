"""Voice -> Text -> Command(JSON) -> Drone pipeline.

This module wires together independent modules:
- stt_vosk: speech to text
- nlp_command_parser: text to action JSON
- drone_tello_executor: execute actions

`main.py` is the CLI entry point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from nlp_command_parser import ParseResult, parse_text_to_actions
from stt_vosk import Transcription, listen_microphone, transcribe_file


@dataclass(frozen=True)
class PipelineResult:
	text: str
	actions: List[Dict[str, object]]


def text_to_actions(text: str) -> PipelineResult:
	parsed: ParseResult = parse_text_to_actions(text)
	return PipelineResult(text=text, actions=parsed.actions)


def voice_file_to_actions(audio_path: str, model_path: str) -> PipelineResult:
	trans: Transcription = transcribe_file(audio_path=audio_path, model_path=model_path)
	parsed: ParseResult = parse_text_to_actions(trans.text)
	return PipelineResult(text=trans.text, actions=parsed.actions)


def mic_loop(
	model_path: str,
	on_result,
	print_partial: bool = False,
	device_index: Optional[int] = None,
) -> None:
	"""Continuous microphone loop.

	on_result: callable(PipelineResult) -> None
	"""

	def _on_text(text: str) -> None:
		res = text_to_actions(text)
		on_result(res)

	listen_microphone(
		on_text=_on_text,
		model_path=model_path,
		print_partial=print_partial,
		device_index=device_index,
	)
