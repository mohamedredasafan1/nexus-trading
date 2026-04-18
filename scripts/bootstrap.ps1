$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force -Path external | Out-Null
$repos = @(
  @{ n = "nautilus_trader"; u = "https://github.com/nautechsystems/nautilus_trader.git" },
  @{ n = "trading_agents"; u = "https://github.com/TauricResearch/TradingAgents.git" },
  @{ n = "vibe_trading"; u = "https://github.com/HKUDS/Vibe-Trading.git" },
  @{ n = "lightrag"; u = "https://github.com/HKUDS/LightRAG.git" },
  @{ n = "ai_trader"; u = "https://github.com/HKUDS/AI-Trader.git" },
  @{ n = "mem0"; u = "https://github.com/mem0ai/mem0.git" },
  @{ n = "deer_flow"; u = "https://github.com/bytedance/deer-flow.git" },
  @{ n = "openbb"; u = "https://github.com/OpenBB-finance/OpenBB.git" },
  @{ n = "qlib"; u = "https://github.com/microsoft/qlib.git" },
  @{ n = "vectorbt"; u = "https://github.com/polakowo/vectorbt.git" },
  @{ n = "hummingbot"; u = "https://github.com/hummingbot/hummingbot.git" },
  @{ n = "supermemory"; u = "https://github.com/supermemoryai/supermemory.git" }
)
foreach ($r in $repos) {
  $p = Join-Path $Root "external/$($r.n)"
  if (-not (Test-Path $p)) {
    git clone --depth 1 $r.u $p
  }
}
python -m venv .venv
.\.venv\Scripts\pip install -U pip
.\.venv\Scripts\pip install -e ".[api,dev,telegram]"
.\.venv\Scripts\pip install -e ".\external\mem0"
Write-Output "Bootstrap done. Run: nexus-skill-index ; .\.venv\Scripts\nexus-api"
