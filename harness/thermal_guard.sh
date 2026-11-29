#!/bin/bash
# thermal_guard.sh PID [HOT] [COOL]: pause a process tree (SIGSTOP) while the CPU package is >= HOT C, resume
# (SIGCONT) once it is <= COOL C. Exits when PID exits. 2026-11-29: llama.cpp prefill with 4 CPU threads drove this
# laptop's i7-12650H to 98 C even with fans at max (it hard-powered-off under load before), so every heavy local job
# (model server, builds) runs under this guard.
P=$1; HOT=${2:-93}; COOL=${3:-80}; paused=0
tree() { local p=$1; echo $p; for c in $(pgrep -P $p); do tree $c; done; }
temp() { sensors 2>/dev/null | awk '/Package id 0/{gsub(/[+°C]/,"",$4); print int($4); exit}'; }
while kill -0 $P 2>/dev/null; do
  t=$(temp); [ -z "$t" ] && { sleep 5; continue; }
  if [ $paused = 0 ] && [ $t -ge $HOT ]; then
    for q in $(tree $P); do kill -STOP $q 2>/dev/null; done; paused=1; echo "$(date +%T) thermal_guard: ${t}C >= ${HOT}C -> paused $P"
  elif [ $paused = 1 ] && [ $t -le $COOL ]; then
    for q in $(tree $P); do kill -CONT $q 2>/dev/null; done; paused=0; echo "$(date +%T) thermal_guard: ${t}C <= ${COOL}C -> resumed $P"
  fi
  sleep 2
done
