"""CLI entry for: Voice -> Text -> Command(JSON) -> Drone.

Examples:
	# 1) Microphone control (prints actions only)
	python main.py --source mic --dry-run

	# 2) Audio file to drone actions (prints + executes)
	python main.py --source file --audio .\\test.wav

	# 3) Direct text
	python main.py --source text --text "起飞然后向前飞一米再降落" --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys

from drone_tello_executor import ExecOptions, TelloActionExecutor
from pipeline_voice_text_command_drone import PipelineResult, mic_loop, text_to_actions, voice_file_to_actions


def _print_result(res: PipelineResult) -> None:
	print("\n识别文本:", res.text)
	print("动作 JSON:")
	print(json.dumps({"actions": res.actions}, ensure_ascii=False))


def parse_args(argv: list[str]) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="语音-文本-指令-无人机 (Vosk + BERT + djitellopy)")
	parser.add_argument(
		"--source",
		choices=["mic", "file", "text"],
		required=True,
		help="输入来源：mic(麦克风) / file(音频文件) / text(直接文本)",
	)
	parser.add_argument("--model-path", default="./vosk-model-cn-0.22", help="Vosk 中文模型目录")
	parser.add_argument("--audio", default="", help="source=file 时的音频文件路径")
	parser.add_argument("--text", default="", help="source=text 时的中文指令")
	parser.add_argument("--print-partial", action="store_true", help="mic 模式下打印中间识别结果")
	parser.add_argument("--device-index", type=int, default=None, help="可选：指定麦克风设备索引")
	parser.add_argument("--dry-run", action="store_true", help="只打印，不连接/不控制无人机")
	parser.add_argument("--delay", type=float, default=0.2, help="动作之间的延迟秒数")
	return parser.parse_args(argv)


def main(argv: list[str]) -> int:
	args = parse_args(argv)
	exec_options = ExecOptions(dry_run=args.dry_run, command_delay_s=float(args.delay))
	executor = TelloActionExecutor()

	if not exec_options.dry_run:
		executor.connect()
		battery = executor.battery()
		if battery is not None:
			print("Tello 电量:", battery)

	try:
		if args.source == "text":
			res = text_to_actions(args.text)
			_print_result(res)
			executor.execute(res.actions, exec_options)
			return 0

		if args.source == "file":
			if not args.audio:
				raise ValueError("source=file 需要提供 --audio")
			res = voice_file_to_actions(audio_path=args.audio, model_path=args.model_path)
			_print_result(res)
			executor.execute(res.actions, exec_options)
			return 0

		if args.source == "mic":
			print("开始麦克风监听。Ctrl+C 退出。")

			def _on_result(res: PipelineResult) -> None:
				_print_result(res)
				executor.execute(res.actions, exec_options)

			mic_loop(
				model_path=args.model_path,
				on_result=_on_result,
				print_partial=bool(args.print_partial),
				device_index=args.device_index,
			)
			return 0

		raise ValueError(f"未知 source: {args.source}")
	finally:
		executor.close()


if __name__ == "__main__":
	raise SystemExit(main(sys.argv[1:]))
