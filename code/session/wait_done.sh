#!/usr/bin/env bash
# Wait (up to 20 min) for final_session.sh to finish, then print its summary.
cd ~/trng_final
for i in $(seq 1 120); do
  [ -e logs/final_session.done ] && break
  sleep 10
done
cat logs/summary.txt 2>/dev/null || tail -20 logs_final_session.out
