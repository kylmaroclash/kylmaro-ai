#!/bin/bash
# usage: post_run.sh <run name>   (inside WSL) - waits for the run to stop, then exams its final model on both
# seeds and up to 3 checkpoints spread over the run on seed 77; writes exams/<run>_*.json and exams/<run>_report.txt
P=/kylmaro-ai/training; RUN=$P/runs/$1
while [ ! -f $RUN/STOPPED.txt ]; do sleep 60; done
sleep 90                                     # let the actors exit and the final model be written
FINAL=$(ls $RUN/models/*_final.pt 2>/dev/null | tail -1); [ -z "$FINAL" ] && FINAL=$(ls $RUN/models/*.pt | tail -1)
ex() { bash $P/run_exam.sh $P/config_main.json $1 $P/exams/$2.json --seed $3 --workers 8 --battles 16 > $P/exams/$2.log 2>&1; }
ex $FINAL $1_final_s77 77
ex $FINAL $1_final_s78 78
M=($(ls $RUN/models/planc_crforge_u*[0-9].pt)); n=${#M[@]}
for f in $(( n / 4 )) $(( n / 2 )) $(( 3 * n / 4 )); do
  [ $n -ge 4 ] && ex ${M[$f]} $1_$(basename ${M[$f]} .pt)_s77 77
done
cd $P
{ echo "run $1 stopped: $(cat $RUN/STOPPED.txt)"; echo "final model: $FINAL"
  for s in 77 78; do echo "--- seed $s: final vs original"; /opt/evolj-venv/bin/python -I compare_exams.py exams/baseline_orig_s$s.json exams/$1_final_s$s.json; done
  for f in exams/$1_planc_crforge_u*_s77.json; do [ -f $f ] && { echo "--- checkpoint $f"; /opt/evolj-venv/bin/python -I compare_exams.py exams/baseline_orig_s77.json $f; }; done
} > exams/$1_report.txt 2>&1
echo done > exams/$1_post_done
