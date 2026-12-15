#!/bin/sh
# The four required runs. Needs a configured model (see README). Usage: ./make_results.sh
set -e
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
SESSION=results/session.json
rm -f "$SESSION"

"$PY" run.py --scene datasets/case_a.json --session "$SESSION" --out results/result_A.json \
    --request "Find three routes and recommend the shortest."
"$PY" run.py --scene datasets/case_a.json --session "$SESSION" --out results/result_B.json \
    --request "Use case B obstacles and limit altitude to 4 m."
"$PY" run.py --scene datasets/case_a.json --session "$SESSION" --out results/result_B_clearance.json \
    --request "Now find the route with the greatest clearance among the feasible routes."
"$PY" run.py --scene datasets/case_c.json --out results/result_C.json \
    --request "Find three routes and recommend the shortest."
