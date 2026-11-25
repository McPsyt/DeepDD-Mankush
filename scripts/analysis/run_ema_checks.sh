#!/usr/bin/env bash
set -u
EMA=${1:-data/ema_export.csv}
DAILY=${2:-data/v2/daily.csv}
OUT=results/ema_checks
mkdir -p "$OUT"
LOG="$OUT/log.txt"
: > "$LOG"

S1="Assessing Mood Questionnaire"
S2="Questionnaire d'Évaluation de l'Humeur"
OUTCOMES=(
  --outcome "mood=How would you rate your mood right now?|Comment évaluez-vous votre humeur en ce moment?"
  --outcome "worry=How worried or tense do you feel right now?|Dans quelle mesure vous sentez-vous inquiet ou tendu en ce moment?"
  --outcome "arousal=How aroused/excited/alert do you feel right now?|A quel point vous sentez-vous excité/alerte en ce moment?"
  --outcome "pleasure=Did you find pleasure in any of your activities today|Avez-vous éprouvé du plaisir dans l'une de vos activités aujourd'hui"
  --outcome "motivation=Did you feel motivated today?|Avez-vous ressenti de la motivation aujourd'hui ?"
)
COMMON=(--ema "$EMA" --survey "$S1" --survey "$S2" --daily "$DAILY" --match contains --weekday)
SLEEP="Total_Sleep_Time,Total_Wake_Time,Total_Elapsed_Bed_Time,Sleep_Efficiency,Sleep_Onset_Time,Rise_Time"
ACT="Steps,Light,Moderate,Sedentary"

run () {
  echo "" | tee -a "$LOG"
  echo "######## $1" | tee -a "$LOG"
  shift
  python scripts/analysis/ema_associations.py "$@" 2>&1 | tee -a "$LOG"
}

run "1. ALL FIVE EMA ITEMS, same day and 1-3 days before (weekday-adjusted)" \
    "${COMMON[@]}" "${OUTCOMES[@]}" --out "$OUT/all_items"

run "2. REVERSE DIRECTION: does the EMA answer predict activity/sleep on the following 1-3 days?" \
    "${COMMON[@]}" "${OUTCOMES[@]}" --lags=-3,-2,-1 --out "$OUT/reverse"

run "3. EVENING EMA -> THAT NIGHT'S SLEEP (lag -1 = the night after the answer; lag 0 = the night before)" \
    "${COMMON[@]}" "${OUTCOMES[@]}" --features "$SLEEP" --lags=-1,0 --out "$OUT/sleep_night_after"

run "4. ASYMMETRY: above-usual vs below-usual activity on the day before (lag 1)" \
    "${COMMON[@]}" "${OUTCOMES[@]}" --features "$ACT" --asymmetry --lags 1 --out "$OUT/asymmetry"

echo "" | tee -a "$LOG"
echo "Done. Full log: $LOG ; tables in $OUT/*/" | tee -a "$LOG"
