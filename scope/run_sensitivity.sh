#!/bin/sh
# Sensitivity of the request-level study: SLO threshold (1 s, 5 s) and replica granularity (5, 20 nominal replicas).
# Decode weight R (2, 10) needs new work series and forecasts: SCOPE_RDEC=<R> python run_sim_fc.py ... then run_policies2.py with a tag.
cd "$(dirname "$0")"
TR=${1:-Z_code,Z_conv,G_all,L_mm}
SCOPE_TQ=1 python3 -I run_policies2.py $TR _tq1
SCOPE_TQ=5 python3 -I run_policies2.py $TR _tq5
SCOPE_LNOM=5 python3 -I run_policies2.py $TR _l5
SCOPE_LNOM=20 python3 -I run_policies2.py $TR _l20
for t in _tq1 _tq5 _l5 _l20; do python3 -I summ_policies2.py $t > ../results/summary2$t.txt; done
