#!/usr/bin/env bash
# Serial mutation campaign over cv-event-detector.
# Serial by necessity: the harness mutates files in place in one checkout.
set -u
SP=/tmp/claude-0/-home-user/cb931c2d-039e-5825-96eb-99d348cec5a6/scratchpad
REPO=/home/user/cv-event-detector
PY="$REPO/.venv/bin/python"
FAST="tests/test_zones.py tests/test_event_engine.py tests/test_tracker.py tests/test_prompts.py tests/test_config.py tests/test_store.py tests/test_clip.py tests/test_detect.py tests/test_hardening.py"

cd "$REPO" || exit 1
mkdir -p "$SP/mut"

run() {  # run <slug> <module> <paired tests> <verify tests>
  local slug=$1 module=$2 paired=$3 verify=$4
  echo "################ $module ################"
  "$PY" "$SP/mutate.py" --module "$module" --tests "$paired" \
    --verify-tests "$verify" --timeout 180 --json-out "$SP/mut/$slug.json"
  echo
}

run engine   cved/events/engine.py      "tests/test_event_engine.py" "$FAST"
run tracker  cved/track/tracker.py      "tests/test_tracker.py"      "$FAST"
run prompts  cved/detect/prompts.py     "tests/test_prompts.py"      "$FAST"
run config   cved/config.py             "tests/test_config.py"       "$FAST"
run store    cved/store/sqlite_store.py "tests/test_store.py"        "$FAST"
run clip     cved/events/clip.py        "tests/test_clip.py"         "$FAST"
run yolox    cved/detect/yolox.py       "tests/test_detect.py"       "$FAST"
run retention cved/store/retention.py   "tests/test_hardening.py::TestRetentionActuallyRuns" "tests/test_hardening.py"
run schema   cved/review/schema.py      "tests/test_review.py::TestSchemaExtraction tests/test_review.py::TestVerdictValidation" "tests/test_review.py"
run breaker  cved/review/breaker.py     "tests/test_review.py::TestCircuitBreaker" "tests/test_review.py"
run client   cved/review/client.py      "tests/test_review.py::TestClientTransport tests/test_review.py::TestStructuredOutputNegotiation" "tests/test_review.py"
run reviewer cved/review/reviewer.py    "tests/test_review.py::TestReviewerOutcomes tests/test_review.py::TestReviewerRetries tests/test_review.py::TestReviewerResilience" "tests/test_review.py"

echo "################ CAMPAIGN COMPLETE ################"
cd "$REPO" && git status --porcelain
