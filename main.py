import threading
import socket
import sys
import os
import time
import json
from typing import Dict, List, Optional

import cv2

from audio2text import listen_microphone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TEXT2JSON_BERT_MODEL", os.path.join(BASE_DIR, "bert-base-chinese"))

from text2json_Bert import text2json

COMMANDS = {
    "起飞": "takeoff",
    "降落": "land",
    "前进": "forward 30",
    "后退": "back 30",
    "左转": "ccw 45",
    "右转": "cw 45",
    "上升": "up 30",
    "下降": "down 30",
    "停止": "stop",
}

host = ''
port = 9000
locaddr = (host, port)

# Create a UDP socket
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

tello_address = ('192.168.10.1', 8889)

sock.bind(locaddr)

_send_lock = threading.Lock()


DEFAULT_COMMAND_PAUSE = 2.0
TAKEOFF_LAND_PAUSE = 6.0
MOVE_TIME_PER_CM = 0.03
ROTATE_TIME_PER_DEGREE = 0.03


def _guarded_sleep(seconds: float) -> None:
    if seconds <= 0:
        return
    try:
        time.sleep(seconds)
    except Exception:
        pass


def _coerce_float(value: object) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _execute_actions(actions: List[Dict[str, object]]) -> None:
    for index, action in enumerate(actions, start=1):
        action_type = action.get("type")
        print(f"[voice] 准备执行第 {index} 个动作: {action}")
        if action_type == "takeoff":
            send_command("takeoff")
            _guarded_sleep(TAKEOFF_LAND_PAUSE)
        elif action_type == "land":
            send_command("land")
            _guarded_sleep(TAKEOFF_LAND_PAUSE)
        elif action_type == "move":
            direction = action.get("direction")
            distance_value = _coerce_float(action.get("distance_cm"))
            if not isinstance(direction, str) or direction not in {"forward", "back", "left", "right", "up", "down"}:
                print(f"[voice] 未知移动方向，跳过: {action}")
                continue
            if distance_value is None:
                print(f"[voice] 缺少移动距离，跳过: {action}")
                continue
            distance_int = int(distance_value)
            send_command(f"{direction} {distance_int}")
            _guarded_sleep(max(DEFAULT_COMMAND_PAUSE, abs(distance_int) * MOVE_TIME_PER_CM))
        elif action_type == "rotate":
            direction = action.get("direction")
            degrees_value = _coerce_float(action.get("degrees"))
            if direction not in {"cw", "ccw"}:
                print(f"[voice] 未知旋转方向，跳过: {action}")
                continue
            if degrees_value is None:
                print(f"[voice] 缺少旋转角度，跳过: {action}")
                continue
            degrees_int = int(degrees_value)
            send_command(f"{direction} {degrees_int}")
            _guarded_sleep(max(DEFAULT_COMMAND_PAUSE, abs(degrees_int) * ROTATE_TIME_PER_DEGREE))
        elif action_type == "hover":
            duration_value = _coerce_float(action.get("duration_s", DEFAULT_COMMAND_PAUSE))
            duration_f = duration_value if duration_value is not None else DEFAULT_COMMAND_PAUSE
            send_command("stop")
            _guarded_sleep(max(DEFAULT_COMMAND_PAUSE, duration_f))
        elif action_type == "speed":
            speed_value = _coerce_float(action.get("speed_cmps"))
            if speed_value is None:
                print(f"[voice] 缺少速度参数，跳过: {action}")
                continue
            speed_int = int(speed_value)
            send_command(f"speed {speed_int}")
            _guarded_sleep(DEFAULT_COMMAND_PAUSE)
        elif action_type == "stop":
            send_command("stop")
            _guarded_sleep(DEFAULT_COMMAND_PAUSE)
        else:
            print(f"[voice] 未知动作类型，跳过: {action}")
            continue
        print(f"[voice] 已完成第 {index} 个动作")


def recv():
    count = 0
    while True:
        try:
            data, server = sock.recvfrom(1518)
            print(data.decode(encoding="utf-8"))
        except Exception:
            print('\nExit . . .\n')
            break


def send_command(command):
    msg = command.encode(encoding="utf-8")
    with _send_lock:
        sock.sendto(msg, tello_address)


# recvThread create
# recvThread = threading.Thread(target=recv)
# recvThread.start()

def _match_and_send(text: str):
    """使用 BERT 解析语音文本，并转换为 Tello SDK 命令串行执行。"""
    cleaned = text.strip()
    if not cleaned:
        return

    normalized = cleaned.replace(" ", "")
    print(f"[voice] 识别文本: {cleaned}")

    actions: Optional[List[Dict[str, object]]] = None
    try:
        parsed = text2json(cleaned)
        candidate_actions = parsed.get("actions")
        if isinstance(candidate_actions, list):
            actions = [action for action in candidate_actions if isinstance(action, dict)]
    except Exception as exc:
        print(f"[voice] BERT 解析失败: {exc}")

    if actions:
        print(f"[voice] BERT 动作序列: {json.dumps(actions, ensure_ascii=False)}")
        _execute_actions(actions)
        return

    print("[voice] BERT 未给出有效动作，尝试关键词回退")
    for zh, sdk in COMMANDS.items():
        if zh in normalized:
            print(f"[voice] 关键词匹配 {zh} -> {sdk}")
            send_command(sdk)
            return
    print(f"[voice] 未匹配指令: {cleaned}")


def run_voice_and_vision(model_path: str = r"./vosk-model-small-cn-0.22"):
    # 1) 启动接收线程（打印 Tello 返回）
    recv_thread = threading.Thread(target=recv, daemon=True)
    recv_thread.start()

    # 2) 进入 SDK 模式（必须先发 command）
    send_command("command")

    # 3) 开启视频流（可选）
    send_command("streamon")

    stop_event = threading.Event()

    # 4) 语音识别线程：识别到文本 -> 映射成命令发送
    voice_thread = threading.Thread(
        target=listen_microphone,
        kwargs={
            "on_text": _match_and_send,
            "model_path": model_path,
            "stop_event": stop_event,
            "print_partial": False,
        },
        daemon=True,
    )
    voice_thread.start()

    # 5) 视觉：从 11111 拉取视频帧并显示（你后续的视觉算法就加在这里）
    cap = cv2.VideoCapture("udp://0.0.0.0:11111", cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("无法打开 Tello 视频流：请确认已连接 Tello Wi-Fi 且 streamon 生效。")
        print("你仍可继续使用语音控制；按 Ctrl+C 退出。")
        try:
            while True:
                pass
        except KeyboardInterrupt:
            stop_event.set()
            return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            # TODO: 视觉算法入口（示例：目标检测/手势识别/二维码/颜色追踪等）
            # 在这里根据识别结果触发 send_command(...)

            cv2.imshow("Tello Video (press q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    finally:
        stop_event.set()
        cap.release()
        cv2.destroyAllWindows()
        send_command("streamoff")


def exit_main():
    sock.close()
    sys.exit()


if __name__ == "__main__":
    try:
        run_voice_and_vision()
    except KeyboardInterrupt:
        pass
    finally:
        exit_main()
