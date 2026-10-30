# Setup local: Windows 11 Pro + WSL2 + Docker + Hugging Face

## 1. Validar WSL2 y GPU

En PowerShell como usuario normal:

```powershell
wsl --update
wsl --status
```

Entra a Ubuntu/WSL2:

```powershell
wsl
```

Dentro de WSL2:

```bash
nvidia-smi
```

No instales drivers NVIDIA Linux dentro de WSL2. El driver Windows expone CUDA dentro de WSL2.

## 2. Validar Docker Desktop con GPU

En Docker Desktop activa: `Settings > General > Use the WSL 2 based engine` y en `Settings > Resources > WSL Integration` habilita tu distro.

Dentro de WSL2:

```bash
docker version
docker compose version
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## 3. Herramientas base en WSL2

```bash
sudo apt update
sudo apt install -y git git-lfs make curl build-essential python3.11 python3.11-venv python3-pip

git lfs install
python3.11 --version
```

## 4. Hugging Face CLI

```bash
python3.11 -m pip install --user -U huggingface_hub
export PATH="$HOME/.local/bin:$PATH"
hf --help
hf auth login
```

Crea un token con permisos de escritura en Hugging Face y guárdalo como variable local cuando lo necesites:

```bash
export HF_TOKEN="hf_xxx"
```

## 5. GitHub CLI opcional

```bash
sudo apt install -y gh
gh auth login
```

## 6. Convención de rutas

Guarda cachés y repos dentro del filesystem de WSL2, no en `/mnt/c`, para evitar I/O lento:

```bash
mkdir -p ~/code
```

Los `.env.example` de cada proyecto apuntan `HF_HOME` a `./.cache/huggingface`, dentro del propio
proyecto e ignorado por git, así que los modelos se descargan junto al código sin configurar nada
más. Si prefieres una sola caché compartida entre proyectos, define en tu `.env`
`HF_HOME=$HOME/hf-cache` y, para el `docker-compose.yml` de project-1, `HF_CACHE_DIR=$HOME/hf-cache`:

```bash
mkdir -p ~/hf-cache
echo 'export HF_HOME=$HOME/hf-cache' >> ~/.bashrc
```
