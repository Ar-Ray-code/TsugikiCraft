#!/usr/bin/env bash
# Run a TsugikiCraft build (and optionally a render) on another machine over SSH, e.g. a
# workstation with more CPU cores and a CUDA/OptiX GPU, and copy the outputs back.
#
#   tools/remote_build.sh USER@HOST examples/003/recipe.yaml [--render] [--remote-dir DIR]
#
# Requirements on the remote host: ssh access, tar, uv (in PATH or ~/.local/bin) and Blender
# (for --render, and to generate the XT60 assets if they are missing).
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,9p' "$0"; exit 2; }
host=$1; recipe=$2; shift 2
render=0; rdir='~/work/TsugikiCraft'
while [ $# -gt 0 ]; do
  case $1 in
    --render) render=1 ;;
    --remote-dir) rdir=$2; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
root=$(cd "$(dirname "$0")/.." && pwd)
outdir=$(dirname "$recipe")/output

echo "==> sync sources to $host:$rdir"
tar -C "$root" --exclude=.venv --exclude=.git --exclude='*/output' --exclude=__pycache__ --exclude='assets/*.glb' -czf - . \
  | ssh "$host" "mkdir -p $rdir && tar -C $rdir -xzf -"

cmd="cd $rdir && export PATH=\$HOME/.local/bin:\$PATH && uv sync -q"
cmd+=" && { [ -f assets/xt60_male.glb ] || blender --background --python src/assets_gen/generate_xt60.py >/dev/null; }"
cmd+=" && uv run python -m src.cli build --config $recipe"
[ $render = 1 ] && cmd+=" && uv run python -m src.cli render --config $recipe"
echo "==> run on $host"
ssh "$host" "$cmd"

echo "==> fetch $outdir"
mkdir -p "$root/$outdir"
ssh "$host" "tar -C $rdir/$outdir -cf - ." | tar -C "$root/$outdir" -xf -
ls -l "$root/$outdir"
