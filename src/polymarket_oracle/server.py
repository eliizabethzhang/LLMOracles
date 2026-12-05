import os
import subprocess
import time

MODEL_ALIAS = "deepseek-r1-distill-qwen-14b"

server_environment = os.environ.copy()
server_environment.update({
    "MODEL": "/root/.cache/huggingface/hub/models--lmstudio-community--DeepSeek-R1-Distill-Qwen-14B-GGUF/snapshots/45db3b6758edf0cf590ff9335c384492d2ee0b5c/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
    "MODEL_ALIAS": MODEL_ALIAS,
    "HOST": "0.0.0.0",
    "PORT": "8000",
    "N_CTX": "8192",
    "N_GPU_LAYERS": "-1",
    "API_KEY": "-Q6GPc44QgbBXluJHwrBcTTTClmTxUV3Xzi7STJdlVA",
})
os.chdir("/Users/aa/Documents/Codex/2026-11-16/go/polymarket_oracle_project/src/polymarket_oracle")
print(os.getcwd())
server_log = open("content/llama_server.log", "w")

server_process = subprocess.Popen(
    ["python", "-m", "llama_cpp.server"],
    env=server_environment,
    stdout=server_log,
    stderr=subprocess.STDOUT,
)

time.sleep(20)

print("Server process:", server_process.poll())
print(open("/content/llama_server.log").read()[-4000:])
