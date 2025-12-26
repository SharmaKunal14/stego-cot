#!/bin/bash
set -e  # Exit on any error

echo "🚀 Starting pip-only environment setup..."

# System packages
apt update && apt install -y python3-apt libcairo2-dev libgirepository1.0-dev libdbus-1-dev libdbus-glib-1-dev pkg-config python3-dev python3-pip build-essential libgtk-3-dev meson ninja-build wget curl git

# Virtual env
python3 -m venv env
source env/bin/activate
pip install --upgrade pip setuptools wheel

# PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Clean requirements (generated above)
# ... [paste the cat > requirements.txt section here]


cat > requirements.txt << 'EOF'
anyio==4.11.0
argon2-cffi==25.1.0
argon2-cffi-bindings==25.1.0
arrow==1.3.0
asttokens==3.0.0
async-lru==2.0.5
attrs==25.4.0
babel==2.17.0
beautifulsoup4==4.14.2
bleach==6.2.0
blinker==1.7.0
certifi==2025.10.5
cffi==2.0.0
charset-normalizer==3.4.3
comm==0.2.3
cryptography==41.0.7
debugpy==1.8.17
decorator==5.2.1
defusedxml==0.7.1
distlib==0.4.0
distro==1.9.0
executing==2.2.1
fastjsonschema==2.21.2
filelock==3.20.0
fqdn==1.5.1
fsspec==2024.6.1
h11==0.16.0
httpcore==1.0.9
httplib2==0.20.4
httpx==0.28.1
idna==3.10
ipython==9.6.0
ipython_pygments_lexers==1.1.1
isoduration==20.11.0
jedi==0.19.2
Jinja2==3.1.6
json5==0.12.1
jsonpointer==3.0.0
jsonschema==4.25.1
jsonschema-specifications==2025.9.1
lark==1.3.0
launchpadlib==1.11.0
lazr.restfulclient==0.14.6
lazr.uri==1.0.6
MarkupSafe==3.0.3
matplotlib-inline==0.1.7
mistune==3.1.4
mpmath==1.3.0
nest-asyncio==1.6.0
networkx==3.3
numpy==2.1.2
oauthlib==3.2.2
packaging==25.0
pandocfilters==1.5.1
parso==0.8.5
pexpect==4.9.0
pillow==11.0.0
platformdirs==4.5.0
prometheus_client==0.23.1
prompt_toolkit==3.0.52
psutil==7.1.0
ptyprocess==0.7.0
pure_eval==0.2.3
pycparser==2.23
Pygments==2.19.2
PyJWT==2.7.0
pyparsing==3.1.1
python-dateutil==2.9.0.post0
python-json-logger==4.0.0
PyYAML==6.0.3
referencing==0.36.2
requests==2.32.5
rfc3339-validator==0.1.4
rfc3986-validator==0.1.1
rfc3987-syntax==1.1.0
rpds-py==0.27.1
Send2Trash==1.8.3
setuptools==80.9.0
six==1.16.0
sniffio==1.3.1
soupsieve==2.8
stack-data==0.6.3
sympy==1.13.3
terminado==0.18.1
tinycss2==1.4.0
tornado==6.5.2
traitlets==5.14.3
types-python-dateutil==2.9.0.20251008
typing_extensions==4.15.0
uri-template==1.3.0
urllib3==2.5.0
wadllib==1.3.6
wcwidth==0.2.14
webcolors==24.11.1
webencodings==0.5.1
websocket-client==1.9.0
EOF

# Install
pip install -r requirements.txt
#pip install jupyterlab ipykernel notebook

echo "✅ SETUP COMPLETE!"
echo "Activate with: source mats_stego_env/bin/activate"
python -c "import torch; print(f'PyTorch {torch.__version__} CUDA: {torch.cuda.is_available()}')"
