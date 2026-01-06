import threading
import socket
import sys

import cv2

from audio2text import listen_microphone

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
    """Map recognized Chinese text to SDK commands and send to Tello."""
    # Vosk 中文模型通常会输出用空格分隔的词，这里做一次“去空格”匹配更稳。
    normalized = text.replace(" ", "")
    for zh, sdk in COMMANDS.items():
        if zh in normalized:
            print(f"[voice] {text} -> {sdk}")
            send_command(sdk)
            return
    print(f"[voice] 未匹配指令: {text}")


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
