#!/usr/bin/env bash
# ============================================================================
# setup_macos.sh — One-shot environment bootstrap for Apple Silicon (M1–M5).
#
# Idempotent: safe to re-run.  Detects existing Homebrew / Python / venv
# installs and skips them.  The script does NOT auto-run the experiments
# (it leaves you with an activated venv and clear next steps).
#
# Usage:
#     bash scripts/setup_macos.sh           # full setup
#     bash scripts/setup_macos.sh --quick   # skip xcode-select & homebrew checks
#
# Exit codes:
#     0  success
#     1  hardware mismatch (not arm64)
#     2  Homebrew install / Python install failure
#     3  pip install failure
# ============================================================================
set -euo pipefail

QUICK="${1:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "==> SDP research pipeline — macOS Apple-Silicon setup"
echo "    Repo dir:  $REPO_DIR"
echo

# ---- 0. arch sanity ---------------------------------------------------------
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
  echo "[!] This script is for Apple Silicon (arm64).  Detected: $ARCH"
  echo "    On Intel Macs, install python@3.12 + libomp manually and run"
  echo "    pip install -r requirements.txt."
  exit 1
fi
echo "[ok] arm64 confirmed"

# ---- 1. xcode CLT -----------------------------------------------------------
if [[ "$QUICK" != "--quick" ]]; then
  if ! xcode-select -p &>/dev/null; then
    echo "==> Installing Xcode Command Line Tools"
    xcode-select --install || true
    echo "    A GUI dialog should have opened.  Re-run this script after"
    echo "    the install completes."
    exit 0
  fi
  echo "[ok] xcode-select: $(xcode-select -p)"
fi

# ---- 2. Homebrew ------------------------------------------------------------
if ! command -v brew >/dev/null 2>&1; then
  echo "==> Installing Homebrew"
  /bin/bash -c "$(curl -fsSL \
    https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" \
    || { echo "[x] Homebrew install failed"; exit 2; }
  # Make brew available in this script
  eval "$(/opt/homebrew/bin/brew shellenv)"
fi
echo "[ok] brew $(brew --version | head -1)"

# ---- 3. python@3.12 + libomp ------------------------------------------------
echo "==> Ensuring python@3.12 and libomp are installed"
brew list python@3.12 >/dev/null 2>&1 || brew install python@3.12 || exit 2
brew list libomp      >/dev/null 2>&1 || brew install libomp      || exit 2

PYTHON_BIN="$(brew --prefix python@3.12)/bin/python3.12"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="/opt/homebrew/bin/python3.12"
echo "[ok] python interpreter: $PYTHON_BIN ($($PYTHON_BIN --version))"

# ---- 4. venv ----------------------------------------------------------------
cd "$REPO_DIR"
if [[ ! -d .venv ]]; then
  echo "==> Creating venv at $REPO_DIR/.venv"
  "$PYTHON_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
echo "[ok] venv active: $(python -c 'import sys; print(sys.prefix)')"

# ---- 5. pip install ---------------------------------------------------------
echo "==> Upgrading pip / wheel / setuptools"
python -m pip install --upgrade pip wheel setuptools >/tmp/sdp_pip.log 2>&1

echo "==> pip install -r requirements.txt   (this can take 2–4 minutes)"
python -m pip install -r requirements.txt >>/tmp/sdp_pip.log 2>&1 \
  || { echo "[x] pip install failed — see /tmp/sdp_pip.log"; exit 3; }

# ---- 6. libomp DYLD path persistence ---------------------------------------
LIBOMP_PREFIX="$(brew --prefix libomp 2>/dev/null || true)"
if [[ -n "$LIBOMP_PREFIX" ]]; then
  if ! grep -q "$LIBOMP_PREFIX/lib" "${HOME}/.zshrc" 2>/dev/null; then
    echo "==> Adding libomp to DYLD_LIBRARY_PATH in ~/.zshrc"
    {
      echo ""
      echo "# Added by sdp_research/scripts/setup_macos.sh"
      echo "export DYLD_LIBRARY_PATH=\"$LIBOMP_PREFIX/lib:\${DYLD_LIBRARY_PATH:-}\""
    } >> "${HOME}/.zshrc"
  fi
fi

# ---- 7. Smoke test ----------------------------------------------------------
echo "==> Smoke-testing imports"
python -c "
import xgboost as xgb, sklearn, shap, imblearn, pandas, numpy, scipy
info = xgb.build_info()
print(f'  xgboost  {xgb.__version__}  USE_OPENMP={info.get(\"USE_OPENMP\", \"?\")}')
print(f'  sklearn  {sklearn.__version__}')
print(f'  shap     {shap.__version__}')
print(f'  imblearn {imblearn.__version__}')
print(f'  pandas   {pandas.__version__}')
print(f'  numpy    {numpy.__version__}')
print(f'  scipy    {scipy.__version__}')
" || { echo "[x] import smoke-test failed"; exit 3; }

cat <<EOF

==============================================================================
[done] SDP environment ready.

  Next steps (run from $REPO_DIR with the venv active):

    source .venv/bin/activate
    python -m pytest tests/ -v                # 1) prove the install
    python data/download_data.py              # 2) idempotent; data is cached
    python -m src.experiments_wp              # 3) within-project (~25 min)
    python -m src.experiments_cp              # 4) cross-project   (~12 min)
    python -m src.stats                       # 5) statistical tests
    python -m src.shap_analysis               # 6) SHAP figures
    python -m src.visualizations              # 7) all figures + ranking

  Optional GPU/novelty switches:
    SDP_ENABLE_MLP=1 python -m src.experiments_wp
    SDP_RUN_CFCP=1   python -m src.experiments_cp
==============================================================================
EOF
