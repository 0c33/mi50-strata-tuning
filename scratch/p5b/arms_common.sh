# sourced by arms1.sh / arms2.sh: one arm = one server (its own env), 61k prompt read once, 4 decode requests
set -u
OUT=${OUT:-/scratch/p5b}
CFG=/strata/lab-configs/flashnext-lab.json
arm() {
  name=$1; shift
  echo "== arm $name extra: $*"
  python3 lab/strata/bench.py --build image --config "$CFG" --cases long --long-tokens 61000 \
      --max-tokens 1024 --repeat-long 4 --env STRATA_VERIFY_PROFILE=1 \
      "$@" --label "p5b-$name"
  rc=$?
  echo "== arm $name rc=$rc"
  return $rc
}
