#!/usr/bin/env bash
# Launch an audio run: the codec, the audio language model over its tokens, or the speech
# recogniser (docs/23).
#
# It publishes exactly the contract phase2.sh and experiment.sh publish -- launch.pid /
# launch.meta while pre-flighting, train.pid / run.meta / sessions.log once training, one log
# per session with a stable symlink -- so scripts/stop.sh, scripts/sessions.py and the portal
# drive it without knowing the model is not a transformer over text.
#
#   scripts/audio.sh codec-synth      # the codec on synthetic babble (minutes, no download)
#   scripts/audio.sh codec-lj         # the codec on LJSpeech (docs/21)
#   scripts/audio.sh codec-many       # LJ + LibriSpeech 460 h, warm-started from codec-lj
#   scripts/audio.sh codec-many-content  # the same, with codebook 0 taught by asr-libri460
#   scripts/audio.sh speaker-libri    # a speaker embedding: does a voice still sound like itself?
#   scripts/audio.sh audiolm-synth    # the audio LM over a trained codec's tokens
#   scripts/audio.sh asr-synth        # the Conformer-CTC recogniser on synthetic speech
#   scripts/audio.sh asr-libri100     # ...on LibriSpeech train-clean-100 (docs/23)
#   scripts/audio.sh imgtok-shapes    # the picture tokenizer (docs/26): not audio, same contract
#   scripts/audio.sh imggen-shapes    # G1, caption -> picture codes (docs/26), same contract
#   scripts/audio.sh flow-shapes      # G2, flow matching in pixels (docs/26), same contract
#
# Env knobs (same names and meanings as phase2.sh):
#   STOP_AFTER=500      train 500 steps this launch, then save and exit
#   STOP_IN=30m         same, bounded by wall clock: 30m / 90s / 2h / 1h30m, or a bare
#                       number read as minutes. Counted from the first training step.
#   SKIP_SMOKE=1        skip the smoke test (only honoured when resuming)
#   SKIP_TESTS=1        skip the test suite too (likewise: only when resuming)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
RUN=${1:-${RUN:-}}
STOP_AFTER=${STOP_AFTER:-}
STOP_IN=${STOP_IN:-}
SKIP_SMOKE=${SKIP_SMOKE:-0}
SKIP_TESTS=${SKIP_TESTS:-0}

if [ -z "$RUN" ]; then
    echo "usage: scripts/audio.sh <run>    (a configs/<run>.yaml for the audio phase)" >&2
    echo "       e.g. scripts/audio.sh codec-synth" >&2
    exit 2
fi
# The name reaches a path and a command line, so it is whitelisted rather than escaped.
if ! [[ $RUN =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    echo "bad run name: '$RUN'" >&2
    exit 2
fi

CFG=configs/$RUN.yaml
[ -f "$CFG" ] || { echo "no such config: $CFG" >&2; exit 2; }

# Which trainer? The config says so, by which top-level section it has. This is the same
# distinction aksharallm/portal/runs.py draws to decide what is a language-model run.
if grep -qE '^codec:' "$CFG"; then
    TRAINER=aksharallm.audio.train_codec
    KIND=codec
elif grep -qE '^audiolm:' "$CFG"; then
    TRAINER=aksharallm.audio.train_lm
    KIND=audiolm
elif grep -qE '^asr:' "$CFG"; then
    TRAINER=aksharallm.asr.train
    KIND=asr
elif grep -qE '^speaker:' "$CFG"; then
    TRAINER=aksharallm.audio.train_speaker
    KIND=speaker
elif grep -qE '^picture:' "$CFG"; then
    # The picture tokenizer (docs/26): not audio, but the same kind of run -- a codec over a
    # packed corpus -- so it shares this launcher rather than growing a fourth copy of it.
    TRAINER=aksharallm.pictures.train
    KIND=picture
elif grep -qE '^picgen:' "$CFG"; then
    # G1 (docs/26): a transformer from a caption to the tokenizer's codes.
    TRAINER=aksharallm.pictures.train_gen
    KIND=picgen
elif grep -qE '^autoencoder:' "$CFG"; then
    # G3b (docs/26): the continuous picture autoencoder; reads a picture corpus.
    TRAINER=aksharallm.pictures.train_ae
    KIND=picture
elif grep -qE '^clip:' "$CFG"; then
    # G4b (docs/26): our own contrastive picture-caption model; reads several picture corpora.
    TRAINER=aksharallm.pictures.train_clip
    KIND=clip
elif grep -qE '^flow:' "$CFG"; then
    # G2 (docs/26): flow matching in pixels. Reads a picture corpus like the tokenizer does.
    TRAINER=aksharallm.pictures.train_flow
    KIND=flow
else
    echo "$CFG has no 'codec:', 'audiolm:', 'asr:', 'speaker:', 'picture:', 'picgen:', 'flow:' or 'autoencoder:' section (or 'clip:') -- not an audio run." >&2
    echo "For a language model over text, use scripts/phase2.sh or scripts/experiment.sh." >&2
    exit 2
fi

# Same duration grammar as phase2.sh and scripts/stop.sh --in.
if [ -n "$STOP_IN" ]; then
    d=${STOP_IN,,}
    if [[ $d =~ ^[0-9]+$ ]]; then
        STOP_IN_S=$((d * 60))
    elif [[ $d =~ ^(([0-9]+)h)?(([0-9]+)m)?(([0-9]+)s)?$ ]] && [ -n "$d" ]; then
        STOP_IN_S=$(( ${BASH_REMATCH[2]:-0} * 3600 + ${BASH_REMATCH[4]:-0} * 60 + ${BASH_REMATCH[6]:-0} ))
    else
        echo "cannot read STOP_IN='$STOP_IN' as a duration -- try 30m, 90s, 2h or 1h30m" >&2
        exit 2
    fi
    [ "${STOP_IN_S:-0}" -ge 1 ] || { echo "STOP_IN must be at least one second" >&2; exit 2; }
fi

OUT_DIR=$($PY - "$CFG" <<'EOF'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])) or {}
print((cfg.get("train") or {}).get("out_dir", ""))
EOF
)
[ -n "$OUT_DIR" ] || { echo "$CFG has no train.out_dir" >&2; exit 2; }

RUN_DIR=$OUT_DIR
PID_FILE=$RUN_DIR/train.pid
LOG_DIR=logs/$RUN
LOG=$LOG_DIR/train_$(date '+%Y%m%d-%H%M%S').log
LOG_LINK=train_${RUN}.log
mkdir -p "$RUN_DIR" "$LOG_DIR"

LAUNCH_PID_FILE=$RUN_DIR/launch.pid
LAUNCH_META=$RUN_DIR/launch.meta
STARTED=$(date '+%Y-%m-%d %H:%M:%S')

launch_stage() {
    cat > "$LAUNCH_META" <<META
pid     $$
stage   $1
started $STARTED
config  $CFG
log     ${LAUNCH_LOG:-(terminal)}
META
}
trap 'rm -f "$LAUNCH_PID_FILE"' EXIT
trap 'echo "[abort] launch cancelled during $(sed -n "s/^stage *//p" "$LAUNCH_META" 2>/dev/null)"; exit 130' TERM INT

echo "=== pre-flight ($RUN, $KIND) ==="

if [ -f "$LAUNCH_PID_FILE" ]; then
    OTHER=$(tr -dc '0-9' < "$LAUNCH_PID_FILE")
    if [ -n "$OTHER" ] && [ "$OTHER" != "$$" ] && kill -0 "$OTHER" 2>/dev/null; then
        echo "    ERROR: another launch of '$RUN' is already in pre-flight (pid $OTHER)." >&2
        trap - EXIT
        exit 1
    fi
fi
echo "$$" > "$LAUNCH_PID_FILE"
launch_stage preflight

if [ -f "$PID_FILE" ] && kill -0 "$(tr -dc '0-9' < "$PID_FILE")" 2>/dev/null; then
    echo "    ERROR: run '$RUN' is already training as pid $(cat "$PID_FILE")." >&2
    echo "           stop it:   scripts/stop.sh $RUN" >&2
    exit 1
fi
rm -f "$PID_FILE"

# One GPU. A Phase-2 session is the expensive thing on this machine and an audio run must
# never be what killed it -- so this refuses rather than sharing.
for other in checkpoints/*/train.pid; do
    [ -f "$other" ] || continue
    opid=$(tr -dc '0-9' < "$other" 2>/dev/null || true)
    orun=$(basename "$(dirname "$other")")
    if [ -n "$opid" ] && [ "$orun" != "$(basename "$RUN_DIR")" ] && kill -0 "$opid" 2>/dev/null; then
        echo "    ERROR: '$orun' is training as pid $opid and this would share the card." >&2
        echo "           stop it first:  scripts/stop.sh $orun" >&2
        exit 1
    fi
done

# The suite is the launch gate: a six-day run should not start on code that fails its own
# tests, and it has caught real breakage. `preflight_tests.py` runs exactly that suite and
# prints ONE LINE PER FILE — `pytest -q` prints 1,250 bare dots over 90 silent seconds,
# which reads as a hang, and the reasonable response to a hang is to cancel the launch.
if [ "$SKIP_TESTS" = "1" ] && [ -s "$RUN_DIR/ckpt_last.pt" ]; then
    echo "    SKIP_TESTS=1 and $RUN_DIR/ckpt_last.pt exists -- skipping the suite"
    echo "    (only defensible when RESUMING a config that has already trained for real)"
else
    [ "$SKIP_TESTS" = "1" ] && echo "    SKIP_TESTS=1 ignored: nothing to resume, so this is a first launch."
    echo "=== tests ($(ls tests/test_*.py | wc -l) files) ==="
    $PY scripts/preflight_tests.py tests/ || { echo "tests failed -- fix before spending GPU hours" >&2; exit 1; }
fi

# ---- data -------------------------------------------------------------------------------
echo
echo "=== 1/3  data ==="
launch_stage data
# Every corpus the run reads: data.corpus, or each of data.sources (the many-voices codec).
CORPORA=$($PY - "$CFG" <<'EOF'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])) or {}
d = cfg.get("data") or {}
if "speaker" in cfg:        # a speaker model reads its training corpora and one unseen corpus
    corpora = list(d.get("train") or []) + [d.get("eval", "data/asr/dev-clean")]
elif "clip" in cfg:         # G4b reads every picture corpus it names
    corpora = list(d.get("corpora") or [])
else:
    corpora = [s["corpus"] for s in d.get("sources") or []] or [d.get("corpus", "")]
for c in corpora:
    print(c)
EOF
)
CORPUS=$(echo "$CORPORA" | head -1)
# A picture corpus is images.bin + manifest.json (vision/image.py), and the held-out
# combination is scored on every sample, so both are made here if missing (seconds).
picture_corpus() {
    local c=$1
    if [ "$c" = "data/vision/bounce48k" ] || [ "$c" = "data/vision/collide48k" ] \
            || [ "$c" = "data/vision/collide-angle48k" ] \
            || grep -qsE '"motion": "(bounce|collide|collide-angle)"' "$c/manifest.json"; then
        # G5b/G5c: bouncing (and colliding) shapes, judged against the simulator on a fixed test set
        local world=bounce
        { [ "$c" = "data/vision/collide48k" ] || grep -qs '"motion": "collide"' "$c/manifest.json"; } && world=collide
        { [ "$c" = "data/vision/collide-angle48k" ] || grep -qs '"motion": "collide-angle"' "$c/manifest.json"; } && world=collide-angle
        if [ ! -s "$c/manifest.json" ]; then
            echo "    $c is missing. Writing 48,000 $world-clip descriptions..."
            $PY -m aksharallm.pictures bounces --world $world --out "$c" || exit 1
        fi
        local got; got=$($PY -m aksharallm.pictures bounce-read --world $world) || exit 1
        echo "$got" | sed 's/^/    /' | grep -E "test clips|seen"
        echo "$got" | grep -qE "^  seen +[0-9]+ +100.0%" \
            || { echo "    the judge is not exact on the true clips -- every score would be wrong" >&2; exit 1; }
        return 0
    fi
    if [ "$c" = "data/vision/videos48k" ] || grep -qs '"kind": "videos"' "$c/manifest.json"; then
        # G5: a video corpus is descriptions + seeds (pixels rendered on demand)
        if [ ! -s "$c/manifest.json" ]; then
            echo "    $c is missing. Writing 48,000 clip descriptions (seconds)..."
            $PY -m aksharallm.pictures videos --out "$c" || exit 1
        fi
        local got; got=$($PY -m aksharallm.pictures video-read --corpus "$c" --n 500) || exit 1
        echo "$got" | sed 's/^/    /' | grep -E "clips|all"
        echo "$got" | grep -q "all     100.00%" \
            || { echo "    the reader is not exact on the clips -- every score would be wrong" >&2; exit 1; }
        return 0
    fi
    if [ ! -s "$c/images.bin" ]; then
        if [ "$c" = "data/vision/shapes" ]; then
            echo "    $c is missing. Rendering the shapes corpus (~10 s)..."
            $PY -m aksharallm.vision corpus
        elif [ "$c" = "data/vision/shapes64k" ]; then
            echo "    $c is missing. Rendering 64,000 shapes pictures (~15 s)..."
            $PY -m aksharallm.vision corpus --out "$c" --images 64000 && rm -rf "$c-holdout"
        elif [ "$c" = "data/vision/scenes64k" ]; then
            echo "    $c is missing. Rendering 64,000 scenes (size and place, ~20 s)..."
            $PY -m aksharallm.pictures scenes --out "$c"
        elif [ "$c" = "data/vision/coco64" ] || [ "$c" = "data/vision/coco128" ]; then
            local px=${c#data/vision/coco}
            if [ -s data/coco/raw/train2017.zip ] && [ -s data/coco/raw/annotations_trainval2017.zip ]; then
                echo "    $c is missing. Packing COCO 2017 at ${px}x${px} (~3-6 min)..."
                $PY -m aksharallm.pictures coco --out "$c" --size "$px" || exit 1
            else
                echo "    ERROR: $c is missing and so is COCO in data/coco/raw/ (docs/26 § G4c: download it first)" >&2
                exit 1
            fi
        else
            echo "    ERROR: $c/images.bin does not exist." >&2
            exit 1
        fi
    fi
    sz=$(stat -c%s "$c/images.bin")
    local side; side=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['size'])" "$c/manifest.json" 2>/dev/null || echo 64)
    echo "    $c/images.bin: $((sz / 1000000)) MB = $((sz / (side * side * 3))) pictures at ${side}x${side}"
    if grep -q '"kind": "coco"' "$c/manifest.json"; then
        # photos: no reader. Check the captions instead: every photo must have some.
        $PY - "$c" <<'PYEOF' || exit 1
import json, sys
m = json.load(open(sys.argv[1] + "/manifest.json"))
bad = sum(1 for f in m["facts"] if not f.get("captions"))
print(f"    {len(m['facts']):,} photos, {sum(len(f['captions']) for f in m['facts']):,} captions, {bad} without one")
sys.exit(1 if bad else 0)
PYEOF
        return 0
    fi
    $PY -m aksharallm.pictures read --corpus "$c" --n 500 \
        || { echo "    the reader is not exact on the corpus -- every score would be wrong" >&2; exit 1; }
}
if [ "$KIND" = clip ]; then
    for c in $CORPORA; do picture_corpus "$c"; done
    read -r TXT TXTTOK < <($PY - "$CFG" <<'EOF'
import sys, yaml
c = (yaml.safe_load(open(sys.argv[1])) or {}).get("clip") or {}
print(c.get("text", "checkpoints/tiny/ckpt_best.pt"), c.get("text_tokenizer", "data/tinystories/tokenizer.json"))
EOF
)
    [ -s "$TXT" ] && [ -s "$TXTTOK" ] \
        || { echo "    ERROR: the frozen text model ($TXT) or its tokenizer ($TXTTOK) is missing" >&2; exit 1; }
    echo "    frozen text model: $TXT"
    CORPORA=""
fi
if [ "$KIND" = picture ] || [ "$KIND" = flow ]; then
    picture_corpus "$CORPUS"
    if [ "$KIND" = flow ]; then
        # G3 (flow.space: latent) trains on the tokenizer's latents: encode them if missing.
        read -r SPACE LAT TOK < <($PY - "$CFG" <<'EOF'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])) or {}
f, d = c.get("flow") or {}, c.get("data") or {}
print(f.get("space", "pixels"), d.get("latents", "-"), f.get("tokenizer", "-"))
EOF
)
        if [ "$SPACE" = latent ]; then
            [ -s "$TOK" ] || { echo "    ERROR: the tokenizer $TOK does not exist" >&2; exit 1; }
            if [ ! -s "$LAT/latents.npy" ]; then
                if grep -qs '"kind": "videos"' "$CORPUS/manifest.json"; then
                    echo "    $LAT is missing. Encoding every clip's frames with $TOK (CPU, ~20 min)..."
                    CUDA_VISIBLE_DEVICES= $PY -m aksharallm.pictures video-latents "$TOK" --corpus "$CORPUS" --out "$LAT" --device cpu || exit 1
                else
                    echo "    $LAT is missing. Encoding the corpus to latents with $TOK (CPU, ~5 min)..."
                    CUDA_VISIBLE_DEVICES= $PY -m aksharallm.pictures latents "$TOK" --corpus "$CORPUS" --out "$LAT" || exit 1
                fi
            fi
            echo "    latents: $LAT ($(du -h "$LAT/latents.npy" | cut -f1))"
        fi
    fi
    CORPORA=""
fi
if [ "$KIND" = picgen ]; then
    # G1 trains on the tokenizer's codes, not on pictures: check the tokenizer exists and
    # encode the corpus with it if the codes are missing (seconds on the CPU).
    read -r TOK CODES < <($PY - "$CFG" <<'EOF'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])) or {}
print((c.get("picgen") or {}).get("tokenizer", ""), (c.get("data") or {}).get("codes", ""))
EOF
)
    if [ ! -s "$TOK" ]; then
        echo "    ERROR: the tokenizer $TOK does not exist. Train it first: scripts/audio.sh imgtok-shapes" >&2
        exit 1
    fi
    if [ ! -s "$CODES/codes.npy" ]; then
        BOOKS=$($PY -c "import yaml,sys; print((yaml.safe_load(open(sys.argv[1]))['picgen'] or {}).get('books', 2))" "$CFG")
        echo "    $CODES is missing. Encoding the corpus with $TOK ($BOOKS codebooks)..."
        CUDA_VISIBLE_DEVICES= $PY -m aksharallm.pictures codes "$TOK" --books "$BOOKS" --out "$CODES" || exit 1
    fi
    echo "    codes: $CODES ($($PY -c "import json,sys; m=json.load(open(sys.argv[1])); print(f\"{m['n']:,} pictures x {m['books']} codebooks, from {m['tokenizer']} step {m['tokenizer_step']}\")" "$CODES/meta.json"))"
    CORPORA=""
fi
for C in $CORPORA; do
    [ -s "$C/audio.bin" ] && continue
    if [ "$C" = "data/audio/synth" ]; then
        echo "    $C is missing. Building the synthetic corpus (~30 s)..."
        $PY -m aksharallm.audio corpus --out "$C" --clips 400
    else
        echo "    ERROR: $C/audio.bin does not exist." >&2
        echo "           build it:  $PY -m aksharallm.audio pack <wav-dir> --out $C" >&2
        echo "           or fetch:  $PY -m aksharallm.audio fetch ljspeech" >&2
        exit 1
    fi
done
INIT=$($PY - "$CFG" <<'EOF'
import sys, yaml
print(((yaml.safe_load(open(sys.argv[1])) or {}).get("train") or {}).get("init") or "")
EOF
)
if [ -n "$INIT" ] && [ ! -s "$INIT" ] && [ ! -s "$RUN_DIR/ckpt_last.pt" ]; then
    echo "    ERROR: train.init $INIT does not exist (and there is no ckpt_last.pt to resume)." >&2
    exit 1
fi
if [ "$KIND" = asr ]; then
    # A recogniser reads data.train (a list) and data.val, not data.corpus.
    $PY scripts/asr_data_check.py "$CFG" || exit 1
fi
for C in $CORPORA; do
    sz=$(stat -c%s "$C/audio.bin")
    echo "    $C/audio.bin: $((sz / 1000000)) MB = $((sz / 2 / 16000 / 60)) minutes at 16 kHz"
done
[ -n "$INIT" ] && echo "    warm start from $INIT"

# ---- smoke ------------------------------------------------------------------------------
echo
echo "=== 2/3  smoke test (30 steps) ==="
launch_stage smoke
if [ "$SKIP_SMOKE" = "1" ] && [ -s "$RUN_DIR/ckpt_last.pt" ]; then
    echo "    SKIP_SMOKE=1 and $RUN_DIR/ckpt_last.pt exists -- skipping (resume of a proven config)"
else
    [ "$SKIP_SMOKE" = "1" ] && echo "    SKIP_SMOKE=1 ignored: nothing to resume, so this is a first launch."
    echo "    check: the loss falls, and 'book' is NOT stuck near 1 -- codebook collapse is"
    echo "           invisible in the loss curve and fatal to everything downstream."
    SMOKE_EXTRA=(-o train.sample_every=0)
    [ "$KIND" = asr ] && SMOKE_EXTRA=()   # a recogniser writes no audio samples
    [ "$KIND" = picture ] && SMOKE_EXTRA=(-o train.sample_every=0 -o train.sample_images=0)
    [ "$KIND" = picgen ] && SMOKE_EXTRA=(-o train.sample_every=0 -o train.sample_k=0)
    [ "$KIND" = flow ] && SMOKE_EXTRA=(-o train.sample_every=0 -o train.sample_k=0)
    [ "$KIND" = clip ] && SMOKE_EXTRA=(-o train.eval_pictures=64)
    $PY -m $TRAINER "$CFG" \
        -o train.max_steps=30 -o train.out_dir=/tmp/aksharallm_audio_smoke \
        -o train.resume=null -o train.eval_every=0 "${SMOKE_EXTRA[@]}" \
        -o train.ckpt_every=0 -o train.log_every=10
fi

# ---- launch -----------------------------------------------------------------------------
echo
echo "=== 3/3  launching ==="
launch_stage launching
rm -f "$RUN_DIR/STOP"

EXTRA=()
[ -n "$STOP_AFTER" ] && EXTRA+=(-o "train.stop_after=$STOP_AFTER")
[ -n "$STOP_IN" ] && EXTRA+=(-o "train.stop_after_s=$STOP_IN_S")

# Unbuffered: redirected to a file, Python holds stdout in a 8 KB buffer, so the log -- and
# `tail -f`, and the startup check below, which greps it for the first step -- stayed EMPTY
# for minutes while the trainer was training. Found on the first LibriSpeech launch.
PYTHONUNBUFFERED=1 nohup $PY -m $TRAINER "$CFG" "${EXTRA[@]}" > "$LOG" 2>&1 &
PID=$!
ln -sfn "$LOG" "$LOG_LINK"

echo "$PID" > "$PID_FILE"
cat > "$RUN_DIR/run.meta" <<META
pid     $PID
started $(date '+%Y-%m-%d %H:%M:%S')
config  $CFG
log     $LOG
cmd     $PY -m $TRAINER $CFG ${EXTRA[*]-}
META
echo "$(date '+%Y-%m-%d %H:%M:%S')  pid $PID  $LOG" >> "$RUN_DIR/sessions.log"

# Watch the trainer until it has logged a training step, not for a fixed few seconds. A
# `sleep 5` here let a recogniser that crashed on RESUME -- ~30 s in, after loading 28k
# utterances -- print the success block below twice in one night, leaving a pid file naming a
# dead process and a dashboard still showing the previous run (gotcha 22, again: stage.sh had
# already been fixed for exactly this). CRASH_WINDOW caps the wait.
CRASH_WINDOW=${CRASH_WINDOW:-180}
started=0
for _ in $(seq "$CRASH_WINDOW"); do
    sleep 1
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "    ERROR: the trainer died during startup. Last lines of $LOG:" >&2
        tail -20 "$LOG" >&2
        rm -f "$PID_FILE"
        exit 1
    fi
    if grep -qE '^step +[0-9]+ ' "$LOG" 2>/dev/null; then
        started=1
        break
    fi
done
[ "$started" = 1 ] && echo "    first step logged -- the trainer is past startup" \
    || echo "    still starting after ${CRASH_WINDOW}s (no step logged yet) -- watch the log"

echo "    pid $PID  ->  $PID_FILE  (config: $CFG)"
[ -n "$STOP_AFTER" ] && echo "    will stop itself after $STOP_AFTER steps"
[ -n "$STOP_IN" ] && echo "    will stop itself after ${STOP_IN_S}s of training"
echo "    log $LOG  ($LOG_LINK -> it)"
echo
echo "    watch:   tail -f $LOG_LINK"
echo "             scripts/portal.sh              (browser: the Audio tab)"
echo "    listen:  $RUN_DIR/samples/              (original.wav against stepNNNNNN.wav)"
echo "    stop:    scripts/stop.sh $(basename "$RUN_DIR")"
if [ "$KIND" = codec ]; then
    echo "    measure: $PY -m aksharallm.audio report $RUN_DIR/ckpt_best.pt"
elif [ "$KIND" = speaker ]; then
    echo "    measure: $PY -m aksharallm.audio speaker-eval $RUN_DIR/ckpt_best.pt"
elif [ "$KIND" = asr ]; then
    echo "    measure: $PY -m aksharallm.asr eval $(basename "$RUN_DIR") --corpus data/asr/test-clean"
elif [ "$KIND" = picture ]; then
    echo "    measure: $PY -m aksharallm.pictures report $(basename "$RUN_DIR")"
elif [ "$KIND" = clip ]; then
    echo "    measure: $PY -m aksharallm.pictures clip-report $(basename "$RUN_DIR")"
elif [ "$KIND" = flow ] && grep -qsE '"motion": "(bounce|collide|collide-angle)"' "$CORPUS/manifest.json"; then
    echo "    measure: $PY -m aksharallm.pictures bounce-report $(basename "$RUN_DIR")"
elif [ "$KIND" = flow ] && grep -qs '"kind": "videos"' "$CORPUS/manifest.json"; then
    echo "    measure: $PY -m aksharallm.pictures video-report $(basename "$RUN_DIR") --guidance 1"
    echo "    draw:    $PY -m aksharallm.pictures video-draw $(basename "$RUN_DIR") \"two red circles moving left\""
elif [ "$KIND" = picgen ] || [ "$KIND" = flow ]; then
    echo "    measure: $PY -m aksharallm.pictures gen-report $(basename "$RUN_DIR") --guidance 3"
    echo "    draw:    $PY -m aksharallm.pictures draw $(basename "$RUN_DIR") \"two red circles\""
fi
