"""Drone execution layer for DJI Tello via djitellopy.

This module is intentionally independent from STT and NLP parsing.
It accepts an action list in the project schema and executes it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, Optional


@dataclass
class ExecOptions:
	dry_run: bool = False
	command_delay_s: float = 0.2


class TelloActionExecutor:
	def __init__(self) -> None:
		self._tello = None

	def connect(self) -> None:
		from djitellopy import Tello  # lazy import

		tello = Tello()
		tello.connect()
		self._tello = tello

	def battery(self) -> Optional[int]:
		if self._tello is None:
			return None
		try:
			return int(self._tello.get_battery())
		except Exception:
			return None

	def close(self) -> None:
		if self._tello is None:
			return
		try:
			self._tello.end()
		finally:
			self._tello = None

	def execute(self, actions: Iterable[Dict[str, object]], options: Optional[ExecOptions] = None) -> None:
		if options is None:
			options = ExecOptions()

		if self._tello is None and not options.dry_run:
			raise RuntimeError("Tello 未连接，请先 connect()")

		for action in actions:
			self._execute_one(action, options)
			if options.command_delay_s > 0:
				time.sleep(options.command_delay_s)

	def _execute_one(self, action: Dict[str, object], options: ExecOptions) -> None:
		act_type = (action.get("type") or "").strip()
		if not act_type:
			raise ValueError(f"动作缺少 type: {action}")

		if options.dry_run:
			print("[DRY-RUN]", action)
			return

		tello = self._tello
		assert tello is not None

		if act_type == "takeoff":
			tello.takeoff()
			return
		if act_type == "land":
			tello.land()
			return
		if act_type == "hover":
			duration = float(action.get("duration_s") or 0)
			time.sleep(max(0.0, duration))
			return
		if act_type == "stop":
			# Emergency stop (cuts motors). Use carefully.
			# tello.emergency()
			return
		if act_type == "speed":
			speed = int(action.get("speed_cmps") or 0)
			if speed <= 0:
				raise ValueError(f"非法 speed_cmps: {speed}")
			tello.set_speed(speed)
			return

		if act_type == "move":
			direction = (action.get("direction") or "").strip()
			distance = int(action.get("distance_cm") or 0)
			if distance <= 0:
				raise ValueError(f"非法 distance_cm: {distance}")
			move_map = {
				"forward": tello.move_forward,
				"back": tello.move_back,
				"left": tello.move_left,
				"right": tello.move_right,
				"up": tello.move_up,
				"down": tello.move_down,
			}
			fn = move_map.get(direction)
			if fn is None:
				raise ValueError(f"未知移动方向: {direction}")
			fn(distance)
			return

		if act_type == "rotate":
			direction = (action.get("direction") or "").strip()
			degrees = int(action.get("degrees") or 0)
			if degrees <= 0:
				raise ValueError(f"非法 degrees: {degrees}")
			if direction == "cw":
				tello.rotate_clockwise(degrees)
				return
			if direction == "ccw":
				tello.rotate_counter_clockwise(degrees)
				return
			raise ValueError(f"未知旋转方向: {direction}")

		raise ValueError(f"未知动作类型: {act_type}")
