#!/bin/sh
# Hybrid (4090 primary, FALLBACK_MODEL as fallback) when GPU_API_BASE is set, else FALLBACK_MODEL only.
# FALLBACK_MODEL left empty: pick a default from whichever API key is set.
set -e
# NO_CLOUD_FALLBACK=1 (the public demo): only the 4090 answers, never a paid cloud model. If the
# GPU is down, the demo says so instead of quietly running up an API bill.
if [ "$NO_CLOUD_FALLBACK" = "1" ]; then
  if [ -z "$GPU_API_BASE" ]; then
    echo "litellm: NO_CLOUD_FALLBACK=1 needs GPU_API_BASE (no cloud model allowed)" >&2
    exit 1
  fi
  python3 - <<'PY'
import yaml
cfg = yaml.safe_load(open("/config/litellm.yaml"))
cfg["model_list"] = [m for m in cfg["model_list"] if m["model_name"] != "minifin-fallback"]
cfg.get("router_settings", {}).pop("fallbacks", None)
yaml.safe_dump(cfg, open("/tmp/litellm.gpu-only.yaml", "w"), sort_keys=False)
PY
  echo "litellm: GPU only, no cloud fallback"
  exec litellm --config /tmp/litellm.gpu-only.yaml --port 4000
fi
if [ -z "$FALLBACK_MODEL" ]; then
  if [ -n "$OPENROUTER_API_KEY" ]; then
    FALLBACK_MODEL=openrouter/qwen/qwen3-vl-8b-instruct
  elif [ -n "$ANTHROPIC_API_KEY" ]; then
    FALLBACK_MODEL=anthropic/claude-haiku-5-5
  else
    echo "litellm: set FALLBACK_MODEL, OPENROUTER_API_KEY or ANTHROPIC_API_KEY in .env" >&2
    exit 1
  fi
  export FALLBACK_MODEL
fi
if [ -n "$GPU_API_BASE" ]; then
  cfg=/config/litellm.yaml
else
  cfg=/config/litellm.cloud-only.yaml
fi
echo "litellm: using $cfg, fallback $FALLBACK_MODEL"
exec litellm --config "$cfg" --port 4000
