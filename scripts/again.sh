#!/bin/bash
# Runs a resumable job; starts it again (at most 5 times) if PyTorch aborts by itself.  scripts/again.sh NAME script.py args...
# A stop by our GPU memory guard or a normal Python error is NOT repeated. Ends with the exit code of the job.
. ./env.sh
name=$1; shift
for i in 1 2 3 4 5 6; do
    t=logs/${name}_$(date +%m%d_%H%M%S).json
    $PY scripts/gpu_watch.py $t $PY "$@" >> logs/$name.log 2>&1; code=$?
    [ $code = 0 ] && exit 0
    grep -q '"exit_code": -6' $t || exit $code
    echo "aborted, start again ($i)" >> logs/$name.log
done
exit $code
