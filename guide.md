1. download vosk-model-small-cn-0.22, vosk-model-cn-0.22 from https://alphacephei.com/vosk/models and unzip it to the current directory.
2. clone BERT-base-chinese and Qwen2.5:0.5B repositories from GitHub to the current directory.
    ```bash
    git lfs install
    git clone https://www.modelscope.cn/qwen/Qwen2.5-0.5B.git
    git clone https://www.modelscope.cn/google-bert/bert-base-chinese.git
    ```

- text test:
    python main.py --source text --text "起飞然后向前飞一米再降落" --dry-run
- audio test:
    python main.py --source file --audio .\test.wav --dry-run
- microphone test:
    python main.py --source mic --dry-run
- real fly test:
    python main.py --source mic