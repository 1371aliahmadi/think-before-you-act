#!/bin/bash
# Runs a resumable job; starts it again (at most 5 times) if PyTorch aborts by itself.  scripts/again.sh NAME script.py args...
# A stop by our GPU memory guard or a normal Python error is NOT repeated.
. ./env.sh
name=$1; shift
for i in 1 2 3 4 5 6; do
    $PY scripts/gpu_watch.py logs/${name}_$i.json $PY "$@" >> logs/$name.log 2>&1 && break
    grep -q '"exit_code": -6' logs/${name}_$i.json || break
    echo "aborted, start again ($i)" >> logs/$name.log
done
