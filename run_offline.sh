#!/bin/bash
# Everything that is left for the GPU, one job after the other, without internet. Safe to stop (Ctrl+C) and to start again:
# finished jobs are skipped, a half finished job continues.
#   ./run_offline.sh start     (the terminal may be closed afterwards)
#   ./run_offline.sh status
#   ./run_offline.sh stop
cd "$(dirname "$0")" || exit 1
mkdir -p runs/done logs
case "$1" in
    start) setsid nohup "$PWD/run_offline.sh" run > logs/offline.log 2>&1 < /dev/null &
           sleep 4; cat logs/offline.log; echo "Started. Progress: ./run_offline.sh status"; exit 0 ;;
    stop) pkill -f "run_offline.sh run"; pkill -f "scripts/again.sh"; pkill -f "python scripts/gpu_watch.py"; sleep 5
          pgrep -f "python scripts/(step7_run|step8_|step3_|step9_)" > /dev/null && echo "still stopping, look again in 10 s" || echo "Stopped. Finished work is saved."; exit 0 ;;
    status) tail -20 offline_status.txt; pgrep -f "run_offline.sh run" > /dev/null && echo "RUNNING" || echo "NOT RUNNING"
            [ -e results/step7_final7.csv ] && echo "map: $(($(wc -l < results/step7_final7.csv) - 1)) of 1800 tests"
            nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader; exit 0 ;;
    run) ;;
    *) echo "use: ./run_offline.sh start | status | stop"; exit 1 ;;
esac
if [ -z "$AWAKE" ]; then AWAKE=1 exec systemd-inhibit --what=idle:sleep --who=think-before-act --why="GPU jobs" "$PWD/run_offline.sh" run; fi  # keeps the laptop awake
exec 9> runs/offline.lock
flock -n 9 || { echo "It is already running. Progress: cat offline_status.txt"; exit 1; }
if pgrep -f "python scripts/(step7_run|step8_|step3_)" > /dev/null; then echo "Another GPU job of this project is running, wait for it."; exit 1; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
say() { echo "$(date '+%F %H:%M')  $*" | tee -a offline_status.txt; }
job() {  # job NAME script.py args...
    [ -e "runs/done/$1" ] && { say "$1: was finished before"; return 0; }
    say "$1: start"
    if scripts/again.sh "$@"; then touch "runs/done/$1"; say "$1: finished"; else say "$1: FAILED, see logs/$1.log"; return 1; fi
}
# step 7, the map (core), then its picture
job step7map scripts/step7_run.py final7 && job step7report scripts/step7_report.py results/step7_final7.csv
# step 3, both models on the laptop instead of Kaggle
job step3act scripts/step3_train.py act && job step3act_test scripts/step3_eval.py act runs/step3_act/checkpoints/last/pretrained_model
job step3smolvla scripts/step3_train.py smolvla && job step3smolvla_test scripts/step3_eval.py smolvla runs/step3_smolvla/checkpoints/last/pretrained_model
# step 9, the film (start number 0 of the tuning set, fixed before seeing it)
job step9gif scripts/step9_gif.py libero_object 4 0
# step 8, learning (optional part)
job step8rl scripts/step8_rl.py 3
job step8loraD scripts/step8_lora.py D
job step8loraA scripts/step8_lora.py A
[ -e runs/done/step8rl ] && [ -e runs/done/step8loraD ] && [ -e runs/done/step8loraA ] && job step8final scripts/step8_final.py
say "END. Failed jobs, if any: $(grep -c FAILED offline_status.txt)"
